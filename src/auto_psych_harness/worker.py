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
it inherits none of the parent's memory.

**Attribution follows a handshake.** Before any model code is imported, the
child starts its own process group, starts a thread that kills it if the
harness dies, builds the contract, family and fitter, and sends ``ready``.
Model code cannot forge that message, because it has not been loaded yet.

- A worker that fails to start or to hand-shake is ``InfrastructureError``.
- After the handshake, anything that goes wrong is the model's failure:
  dying (an exit, a signal, running out of memory), not delivering its whole
  result within ``timeout_s`` (the deadline bounds the read itself, so a
  reply that stalls midway is cut off), announcing a result larger than
  ``MAX_REPLY_BYTES``, sending a result that is not JSON of the expected shape (or nests so deeply
  that parsing it overflows), or reporting ``error``, which the model could
  forge. The candidate is rejected with a generic reason and an
  ``error_type`` naming the kind of failure. If a harness bug makes every
  model fail this way, the seeds all fail alike, and the loop's seed rule
  turns that into an infrastructure error.

The result is read as JSON, never unpickled: the model controls the child and
could otherwise send objects that run code in the parent. Its exact shape is
checked: parameters and wall time must be finite floats, the in-sample
log-likelihood a float, and each split's predictions one float per trial;
anything else is the model's failure. A successful result has ``status: ok``
and ``params``, ``train_loglik``, ``converged``, ``note``, ``predictions`` (a
float array per requested split) and ``wall_time_s``. A model failure has ``reason`` (which may reach agents and never describes held-out
rows), ``detail`` (harness only) and ``error_type``.

On timeout, or whenever ``run_job`` returns or raises, the child's whole
process group is killed, so subprocesses the model started die too.

The step-2 sandbox adds filesystem and network isolation around this child.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import select
import shutil
import signal
import struct
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, replace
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
HANDSHAKE_TIMEOUT_S = 120.0
MAX_REPLY_BYTES = 256 * 2**20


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


def _plugins(job: FitJob) -> tuple:
    from auto_psych_harness.contracts import get_contract
    from auto_psych_harness.families import get_family
    from auto_psych_harness.fitting import get_fitter

    return get_contract(job.contract), get_family(job.family), get_fitter(job.fitter, **job.fitter_options)


def execute(job: FitJob, contract: Any, family: Any, fitter: Any) -> dict:
    """Load and run the model (in the child, after the handshake)."""
    from auto_psych_harness.fitting import Fit

    start = time.perf_counter()
    path = Path(job.model_path)
    split = None
    try:
        model = contract.validate(path, job.train, family)
        if job.params is None:
            fit = fitter.fit(model, job.train, seed=job.seed)
        else:
            fit = Fit(dict(job.params), float("nan"), True, "")
        predictions = {}
        for split, (context, n) in job.predict.items():
            predictions[split] = fitter.predict(model, fit.params, context, n)
    except BaseException as exc:  # noqa: BLE001  (model code may raise anything)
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


def _die_with_harness(alive) -> None:
    """Block until the harness's end of the liveness pipe closes (the harness
    returned or was killed), then kill this worker's whole process group."""
    try:
        alive.recv_bytes()
    except (EOFError, OSError):
        pass
    os.killpg(0, signal.SIGKILL)


def _child_main(job: FitJob, conn, alive) -> None:
    try:
        os.setsid()
        os.chdir(Path(job.model_path).parent)
        threading.Thread(target=_die_with_harness, args=(alive,), daemon=True).start()
        plugins = _plugins(job)
    except BaseException:  # noqa: BLE001
        conn.send_bytes(json.dumps({"handshake": "failed", "detail": traceback.format_exc()}).encode())
        return
    conn.send_bytes(json.dumps({"handshake": "ready"}).encode())
    # Model code runs from here on.
    try:
        payload = json.dumps(execute(job, *plugins), default=_plain)
    except BaseException:  # noqa: BLE001
        payload = json.dumps({"status": "error", "detail": traceback.format_exc()})
    conn.send_bytes(payload.encode("utf-8"))
    conn.close()


def _real(value: Any, finite: bool = True) -> bool:
    """A JSON number that is a float (not a bool, not too big for one), and finite if asked."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        value = float(value)
    except OverflowError:
        return False
    return math.isfinite(value) or not finite


def _well_formed(result: Any, job: FitJob) -> bool:
    """The exact shape of a result: parameters and wall time are finite
    floats, the in-sample log-likelihood is a float (it may be ``-inf``), and
    each split's predictions are a list of one float per trial."""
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
        and all(isinstance(k, str) and _real(v) for k, v in params.items())
        and _real(result.get("train_loglik"), finite=False)
        and isinstance(result.get("converged"), bool)
        and isinstance(result.get("note"), str)
        and _real(result.get("wall_time_s"))
        and isinstance(predictions, dict)
        and set(predictions) == set(job.predict)
        and all(isinstance(predictions[s], list) and len(predictions[s]) == n
                and all(_real(v, finite=False) for v in predictions[s])
                for s, (_, n) in job.predict.items())
    )


def _kill_group(process) -> None:
    """Kill the child's process group (it called setsid, so the group id is its pid)."""
    if process.pid is None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


class _Stalled(Exception):
    """The deadline passed before a whole message arrived."""


class _TooLarge(Exception):
    """A message announced a size over the cap."""


def _read_exact(fd: int, n: int, deadline: float | None) -> bytes:
    """Exactly ``n`` bytes from ``fd``, waiting no later than ``deadline``
    (``time.monotonic()``; ``None`` waits forever). ``EOFError`` if the
    writer closes first, ``_Stalled`` if the deadline passes."""
    chunks, got = [], 0
    while got < n:
        wait = None if deadline is None else max(0.0, deadline - time.monotonic())
        ready, _, _ = select.select([fd], [], [], wait)
        if not ready:
            raise _Stalled(f"{got} of {n} bytes before the deadline")
        chunk = os.read(fd, min(n - got, 2**20))
        if not chunk:
            raise EOFError(f"{got} of {n} bytes before the pipe closed")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _recv(conn, deadline: float | None, cap: int = MAX_REPLY_BYTES) -> bytes:
    """One message sent with ``Connection.send_bytes`` (a 4-byte big-endian
    length, then the bytes), read from the raw pipe so that the deadline
    bounds the whole read, and refused if it announces more than ``cap``
    bytes."""
    (size,) = struct.unpack("!i", _read_exact(conn.fileno(), 4, deadline))
    if not 0 <= size <= cap:
        raise _TooLarge(f"a message of {size} bytes announced (the cap is {cap})")
    return _read_exact(conn.fileno(), size, deadline)


def _decode(payload: bytes, job: FitJob) -> dict:
    """A post-handshake result; anything malformed is the model's failure."""
    try:
        result = json.loads(payload)
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        return _failure(INVALID_RESULT, f"the result could not be parsed: {type(exc).__name__}", "InvalidResult")
    if not _well_formed(result, job):
        return _failure(INVALID_RESULT, f"unexpected result shape: {str(result)[:200]}", "InvalidResult")
    if result["status"] == "error":
        return _failure("the model's worker reported an error", result["detail"], "WorkerError")
    if result["status"] == "ok":
        result["params"] = {k: float(v) for k, v in result["params"].items()}
        result["train_loglik"] = float(result["train_loglik"])
        result["wall_time_s"] = float(result["wall_time_s"])
        result["predictions"] = {s: np.asarray(v, dtype=float) for s, v in result["predictions"].items()}
    return result


def run_job(job: FitJob, timeout_s: float | None = None) -> dict:
    """Run ``job`` in a fresh child process and return its result (see the
    module docstring). ``timeout_s`` limits the time after the handshake;
    ``None`` means no limit. Raises ``InfrastructureError`` only if the
    worker fails before model code is loaded.

    The child never learns where the model file lives: its source is copied
    into a fresh temporary directory, which becomes the child's working
    directory and is removed afterwards."""
    name = Path(job.model_path).name
    workdir = Path(tempfile.mkdtemp(prefix="aph-worker-"))
    shutil.copyfile(job.model_path, workdir / name)  # bytes: the file may not be text
    child_job = replace(job, model_path=str(workdir / name))
    receiver, sender = _CONTEXT.Pipe(duplex=False)
    alive_receiver, alive_sender = _CONTEXT.Pipe(duplex=False)
    process = _CONTEXT.Process(target=_child_main, args=(child_job, sender, alive_receiver), daemon=True)
    try:
        try:
            process.start()
        except Exception as exc:
            raise InfrastructureError(f"could not start a model worker for {name}: {exc}") from exc
        sender.close()
        alive_receiver.close()
        try:
            hello = json.loads(_recv(receiver, time.monotonic() + HANDSHAKE_TIMEOUT_S, cap=2**20))
        except (EOFError, ValueError, _Stalled, _TooLarge):
            hello = None
        if not isinstance(hello, dict) or hello.get("handshake") != "ready":
            detail = hello.get("detail") if isinstance(hello, dict) else "no handshake"
            raise InfrastructureError(f"the model worker for {name} failed before loading the model: {detail}")
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        try:
            payload = _recv(receiver, deadline)
        except _Stalled as exc:
            return _failure(f"the model exceeded its time limit of {timeout_s:g} s",
                            f"no complete result after {timeout_s:g} s: {exc}", "Timeout")
        except _TooLarge as exc:
            return _failure(INVALID_RESULT, str(exc), "InvalidResult")
        except EOFError:
            process.join(5)
            return _failure("the model's worker process died", f"exit code {process.exitcode}", "WorkerDied")
        return _decode(payload, job)
    finally:
        _kill_group(process)
        alive_sender.close()
        receiver.close()
        process.join(5)
        shutil.rmtree(workdir, ignore_errors=True)
