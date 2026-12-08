"""Run a model's code in a child process that never sees held-out responses.

The invariant: **no process that executes model code ever holds a held-out
response.** The harness process loads no model code. For each evaluation it
starts a child (``run_job``) and sends it a ``FitJob``: the model file, the
plug-in names, the visible rows with their responses, and the held-out
*contexts* (no responses). The child validates the model, fits it on the
visible rows (or takes given parameters), predicts each held-out context, and
sends back plain JSON: parameters, in-sample log-likelihood, convergence and
predictions. The parent scores those predictions against the held-out
responses with the family's ``log_prob``.

The child is started by a fork server, which is itself a fresh interpreter, so
it inherits none of the parent's memory. Its result is read as JSON, never
unpickled: the model controls the child and could otherwise send objects that
run code in the parent. Outcomes:

- ``ok``: params, ``train_loglik``, ``converged``, ``note``, ``predictions``
  (one list per requested split), ``wall_time_s``;
- ``model_failure``: ``reason``, ``detail``, ``error_type``. An error while
  predicting held-out trials gets a generic ``reason``, because the exception
  text can describe held-out rows; ``detail`` keeps the full text for the
  harness only;
- ``error``: harness code failed in the child (``detail`` is the traceback).

A child that dies without a result raises ``InfrastructureError``. A result
that is not valid JSON of the expected shape is the model's failure, since
only model code could have tampered with it.

The step-2 sandbox adds filesystem and network isolation around this child.
"""

from __future__ import annotations

import json
import multiprocessing
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from auto_psych_harness.attribution import model_failure_reason
from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import InfrastructureError

PRELOAD = ["auto_psych_harness.worker", "numpy", "pandas", "scipy.optimize"]
_CONTEXT = multiprocessing.get_context("forkserver")
_CONTEXT.set_forkserver_preload(PRELOAD)

HELD_OUT_FAILURE = "the model failed while predicting held-out trials ({})"
INVALID_RESULT = "the model's worker returned an invalid result"


@dataclass(frozen=True)
class FitJob:
    model_path: str
    contract: str
    family: str
    fitter: str
    fitter_options: dict
    seed: int
    train: ModelData                          # the visible rows, with responses
    predict: dict[str, tuple[Any, int]]       # split -> (context, number of trials); no responses
    params: dict[str, float] | None = None    # given: skip fitting and predict at these


def _failure(reason: str, detail: str, error_type: str | None) -> dict:
    return {"status": "model_failure", "reason": reason, "detail": detail, "error_type": error_type}


def execute(job: FitJob) -> dict:
    """Do the job (in the child). See the module docstring for the result."""
    from auto_psych_harness.contracts import get_contract
    from auto_psych_harness.families import get_family
    from auto_psych_harness.fitting import Fit, get_fitter

    start = time.perf_counter()
    path = Path(job.model_path)
    split = None
    try:
        contract, family = get_contract(job.contract), get_family(job.family)
        fitter = get_fitter(job.fitter, **job.fitter_options)
        model = contract.validate(path, job.train, family)
        if job.params is None:
            fit = fitter.fit(model, job.train, seed=job.seed)
        else:
            fit = Fit(dict(job.params), float("nan"), True, "")
        predictions = {}
        for split, (context, n) in job.predict.items():
            predictions[split] = fitter.predict(model, fit.params, context, n)
    except BaseException as exc:  # noqa: BLE001  (model code may raise anything, SystemExit included)
        if isinstance(exc, KeyboardInterrupt):
            raise
        reason = model_failure_reason(exc, path)
        if reason is None:
            return {"status": "error", "detail": traceback.format_exc()}
        if split is not None:
            return _failure(HELD_OUT_FAILURE.format(type(exc).__name__), f"{split}: {reason}", type(exc).__name__)
        return _failure(reason, reason, type(exc).__name__)
    return {
        "status": "ok",
        "params": fit.params,
        "train_loglik": fit.train_loglik,
        "converged": fit.converged,
        "note": fit.note,
        "predictions": predictions,
        "wall_time_s": time.perf_counter() - start,
    }


def _plain(value: Any) -> Any:
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"cannot send {type(value).__name__} from the worker")


def _child_main(job: FitJob, conn) -> None:
    try:
        payload = json.dumps(execute(job), default=_plain)
    except BaseException:  # noqa: BLE001
        payload = json.dumps({"status": "error", "detail": traceback.format_exc()})
    conn.send_bytes(payload.encode("utf-8"))
    conn.close()


def _well_formed(result: Any, job: FitJob) -> bool:
    if not isinstance(result, dict):
        return False
    status = result.get("status")
    if status == "error":
        return isinstance(result.get("detail"), str)
    if status == "model_failure":
        return isinstance(result.get("reason"), str) and isinstance(result.get("detail"), str)
    if status != "ok":
        return False
    params, predictions = result.get("params"), result.get("predictions")
    return (
        isinstance(params, dict)
        and all(isinstance(k, str) and isinstance(v, (int, float)) for k, v in params.items())
        and isinstance(result.get("train_loglik"), (int, float))
        and isinstance(result.get("converged"), bool)
        and isinstance(result.get("note"), str)
        and isinstance(result.get("wall_time_s"), (int, float))
        and isinstance(predictions, dict)
        and set(predictions) == set(job.predict)
    )


def run_job(job: FitJob) -> dict:
    """Run ``job`` in a fresh child process and return its JSON result."""
    receiver, sender = _CONTEXT.Pipe(duplex=False)
    process = _CONTEXT.Process(target=_child_main, args=(job, sender), daemon=True)
    process.start()
    sender.close()
    try:
        payload = receiver.recv_bytes()
    except EOFError:
        process.join()
        raise InfrastructureError(
            f"the model worker for {Path(job.model_path).name} died without a result "
            f"(exit code {process.exitcode})") from None
    finally:
        receiver.close()
    process.join()
    try:
        result = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        return _failure(INVALID_RESULT, "the result was not JSON", None)
    if not _well_formed(result, job):
        return _failure(INVALID_RESULT, f"unexpected result shape: {str(result)[:200]}", None)
    return result
