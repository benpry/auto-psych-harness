"""Run a model's code in a child process that never sees held-out responses.

The invariant: **when model code predicts a held-out trial, it has seen only
the visible data and the contexts of held-out trials at the same or an
earlier step** (which the task built from responses of earlier steps of
their own groups); never the response of that trial or of a later one. The
harness process loads no model code. For each evaluation it starts a child
(``run_job``): a fresh interpreter spawned by the harness itself, which
inherits none of the harness's memory and shares no process (no fork
server) with other jobs. Starting it and its handshake must finish within
``START_TIMEOUT_S``, or the harness raises ``InfrastructureError``. The
child works in two phases.

- **Phase 1 (visible).** The child gets only the visible rows, with their
  responses. It validates the model, fits it (or takes given parameters) and
  predicts the visible rows. It replies in JSON: parameters, convergence,
  the fitter's note and the visible predictions, or the model's error. This
  is the only phase whose text may reach agents. The harness computes the
  in-sample log-likelihood from the visible predictions and responses, so the
  model cannot forge it.
- **Phase 2 (held out), step by step.** Only after phase 1's reply does the
  harness reveal held-out trials, in the causal order of
  ``task.reveal_steps``: at step t it sends the context of every held-out
  group's t-th trial, which the task built from the responses of steps
  before t, and nothing else. The child replies with numbers only: one byte
  ``1`` and then exactly the little-endian float64 values the family's
  ``prediction_sizes`` asks for (the harness computes them from the
  context; one per trial for ``bernoulli``). Only then does the harness send
  step t + 1, whose contexts may hold step t's responses. So when the model
  predicts a held-out trial it has seen the visible data, and the contexts
  of held-out trials at the same or earlier steps; never the response of a
  trial at that step or a later one. Anything else (an error, a wrong size,
  death, the time limit) rejects the candidate with the fixed reason
  ``HELD_OUT_FAILURE``. Nothing the model makes in phase 2 except its
  predictions, which the harness scores, can reach an agent, so model code
  cannot spell held-out contexts into a reason, a parameter name or a note.

**Attribution follows a handshake.** Before any model code is imported, the
child starts its own process group, starts a thread that kills it if the
harness dies, builds the contract, family and fitter, and sends ``ready``.
Model code cannot forge that message, because it has not been loaded yet.

- A worker that fails to start or to hand-shake is ``InfrastructureError``.
- After the handshake, anything that goes wrong is the model's failure:
  dying (an exit, a signal, running out of memory), not delivering a whole
  reply within ``timeout_s`` (the deadline bounds the read itself, so a reply
  that stalls midway is cut off), announcing a reply larger than
  ``fit_reply_cap`` (which grows with the visible predictions), a phase-1
  reply that is not JSON of the exact shape (the declared parameters as
  finite floats, the visible predictions as exactly as many floats as their
  sizes add up to) or that nests so deeply that parsing it overflows, or reporting
  ``error``, which the model could forge. The candidate is rejected with a
  generic reason and an ``error_type`` naming the kind of failure. If a
  harness bug makes every model fail this way, the seeds all fail alike, and
  the loop's seed rule turns that into an infrastructure error.

Replies are read as JSON or raw floats, never unpickled: the model controls
the child and could otherwise send objects that run code in the parent. A
successful result has ``status: ok`` and ``params``, ``train_loglik``,
``converged``, ``note``, ``predictions`` (a float array per requested split)
and ``wall_time_s`` (measured by the harness). A model failure has
``reason`` (which may reach agents and never describes held-out rows),
``detail`` (harness only) and ``error_type``.

On timeout, or whenever ``run_job`` returns or raises, the child's process
group is killed. Model code can escape that (see ``docs/design.md``); the
step-2 sandbox adds a PID namespace and filesystem and network isolation.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import pickle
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
from auto_psych_harness.errors import ContractViolation, InfrastructureError
from auto_psych_harness.modelfile import ModelFile, read_model_file
from auto_psych_harness.task import Step

# A fresh interpreter per job, started by the harness itself: no fork server or
# other process is shared between jobs, so one job cannot stall or alter the
# next through it. It costs about 0.5 s per job (measured on an M-series Mac).
_CONTEXT = multiprocessing.get_context("spawn")

HELD_OUT_FAILURE = "the model failed while predicting held-out trials"
INVALID_RESULT = "the model's worker returned an invalid result"
START_TIMEOUT_S = 120.0   # starting the worker and its handshake, together
TEXT_LIMIT = 2**15            # characters of a reason, detail or note the child sends
FIT_REPLY_BASE_BYTES = 2**18  # room in a phase-1 reply for everything but the numbers
BYTES_PER_NUMBER = 40         # a JSON float and its separator, with room to spare


def fit_reply_cap(n_numbers: int) -> int:
    """The most bytes a phase-1 reply may announce, for ``n_numbers`` visible prediction values."""
    return FIT_REPLY_BASE_BYTES + BYTES_PER_NUMBER * n_numbers


def _clip(text: str) -> str:
    return text if len(text) <= TEXT_LIMIT else text[:TEXT_LIMIT] + " [...]"


@dataclass(frozen=True)
class FitJob:
    model_path: str
    contract: str
    family: str
    fitter: str
    fitter_options: dict
    seed: int
    train: ModelData                          # the visible rows, with responses (phase 1)
    predict: dict[str, list[Step]]            # split -> its reveal steps (phase 2; see task.reveal_steps)
    params: dict[str, float] | None = None    # given: skip fitting and predict at these
    model_file: ModelFile | None = None       # the model file as the harness read it, if it did


def _failure(reason: str, detail: str, error_type: str | None) -> dict:
    return {"status": "model_failure", "reason": reason, "detail": detail, "error_type": error_type}


def _plugins(job: FitJob) -> tuple:
    from auto_psych_harness.contracts import get_contract
    from auto_psych_harness.families import get_family
    from auto_psych_harness.fitting import get_fitter

    return get_contract(job.contract), get_family(job.family), get_fitter(job.fitter, **job.fitter_options)


def fit_visible(job: FitJob, contract: Any, family: Any, fitter: Any) -> tuple[dict, Any, dict | None]:
    """Phase 1, in the child after the handshake: validate, fit (or take
    ``job.params``) and predict the visible rows. Returns the reply and, if
    it succeeded, the model and its parameters for phase 2."""
    from auto_psych_harness.fitting import Fit

    path = Path(job.model_path)
    try:
        model = contract.validate(path, job.train, family)
        if job.params is None:
            fit = fitter.fit(model, job.train, seed=job.seed)
        else:
            fit = Fit(dict(job.params), float("nan"), True, "")
        visible = fitter.predict(model, fit.params, job.train.context, len(job.train))
    except BaseException as exc:  # noqa: BLE001  (model code may raise anything)
        reason = model_failure_reason(exc, path)
        if reason is None:
            return {"status": "error", "detail": _clip(traceback.format_exc())}, None, None
        return _failure(_clip(reason), _clip(reason), type(exc).__name__), None, None
    reply = {"status": "ok", "params": fit.params, "converged": fit.converged, "note": _clip(fit.note),
             "visible": visible}
    return reply, model, fit.params


def predict_step(model: Any, params: dict, fitter: Any, context: Any, n: int) -> bytes:
    """One phase-2 step, in the child: ``b"\\x01"`` and the flat float64
    predictions for the step's ``n`` trials, or ``b"\\x00"`` if anything
    fails. The harness checks the count against the sizes it computes."""
    try:
        prediction = np.asarray(fitter.predict(model, params, context, n), dtype="<f8")
        return b"\x01" + prediction.tobytes() if prediction.ndim == 1 else b"\x00"
    except BaseException:  # noqa: BLE001
        return b"\x00"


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


def _child_main(job: FitJob, conn, alive, held_out) -> None:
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
    model = None
    try:
        reply, model, params = fit_visible(job, *plugins)
        payload = json.dumps(reply, default=_plain)
    except BaseException:  # noqa: BLE001
        model, payload = None, json.dumps({"status": "error", "detail": _clip(traceback.format_exc())})
    conn.send_bytes(payload.encode("utf-8"))
    if model is None:
        return
    while (step := pickle.loads(held_out.recv_bytes())) is not None:
        conn.send_bytes(predict_step(model, params, plugins[2], *step))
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


def _well_formed(result: Any, n_numbers: int, param_names: tuple[str, ...] | None) -> bool:
    """The exact shape of a phase-1 reply. A success has exactly ``status``,
    ``params`` (the declared ``param_names``, each a finite float),
    ``converged``, ``note`` and ``visible`` (``n_numbers`` floats: the
    visible predictions, flat)."""
    if not isinstance(result, dict):
        return False
    status = result.get("status")
    if status == "error":
        return isinstance(result.get("detail"), str)
    if status == "model_failure":
        return (isinstance(result.get("reason"), str) and isinstance(result.get("detail"), str)
                and isinstance(result.get("error_type"), (str, type(None))))
    params, visible = result.get("params"), result.get("visible")
    return (
        set(result) == {"status", "params", "converged", "note", "visible"}
        and status == "ok"
        and isinstance(params, dict)
        and param_names is not None and sorted(params) == sorted(param_names)
        and all(_real(v) for v in params.values())
        and isinstance(result["converged"], bool)
        and isinstance(result["note"], str)
        and isinstance(visible, list) and len(visible) == n_numbers
        and all(_real(v, finite=False) for v in visible)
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


def _recv(conn, deadline: float | None, cap: int) -> bytes:
    """One message sent with ``Connection.send_bytes`` (a 4-byte big-endian
    length, then the bytes), read from the raw pipe so that the deadline
    bounds the whole read, and refused if it announces more than ``cap``
    bytes."""
    (size,) = struct.unpack("!i", _read_exact(conn.fileno(), 4, deadline))
    if not 0 <= size <= cap:
        raise _TooLarge(f"a message of {size} bytes announced (the cap is {cap})")
    return _read_exact(conn.fileno(), size, deadline)


def _decode(payload: bytes, n_numbers: int, param_names: tuple[str, ...] | None) -> dict:
    """A phase-1 reply; anything malformed is the model's failure."""
    try:
        result = json.loads(payload)
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        return _failure(INVALID_RESULT, f"the result could not be parsed: {type(exc).__name__}", "InvalidResult")
    if not _well_formed(result, n_numbers, param_names):
        return _failure(INVALID_RESULT, f"unexpected result shape: {str(result)[:200]}", "InvalidResult")
    if result["status"] == "error":
        return _failure("the model's worker reported an error", result["detail"], "WorkerError")
    if result["status"] == "ok":
        result["params"] = {k: float(v) for k, v in result["params"].items()}
        result["visible"] = np.asarray(result["visible"], dtype=float)
    return result


def _pickled(obj: Any, what: str) -> bytes:
    """``obj`` pickled here, in the harness's main thread: a context the harness
    built and cannot pickle is the harness's failure, not the model's."""
    try:
        return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:  # noqa: BLE001  (pickling raises many types)
        raise InfrastructureError(f"the harness could not send {what} to the model worker: "
                                  f"{type(exc).__name__}: {exc}") from exc


def _send_quietly(conn, payload: bytes) -> None:
    """Send pickled bytes to the child (in a thread, as the child may not
    read); if the child is gone, the read side reports it."""
    try:
        conn.send_bytes(payload)
    except (OSError, ValueError):
        pass


def _held_out_predictions(receiver, held_out, job: FitJob, family: Any,
                          deadline: float | None) -> tuple[dict, dict] | str:
    """Phase 2: for each split, reveal its steps one at a time (send a
    step's context and size, then read back exactly the number of floats the
    family's ``prediction_sizes`` gives for it, before sending the next).
    Returns the flat predictions and the sizes per split, in the split's
    trial order, or a harness-only detail."""
    predictions, sizes = {}, {}
    for split, steps in job.predict.items():
        n_split = sum(step.n for step in steps)
        trial_values: list = [None] * n_split
        trial_sizes = np.zeros(n_split, dtype=int)
        for t, step in enumerate(steps):
            step_sizes = np.asarray(family.prediction_sizes(step.context, step.n), dtype=int)
            message = _pickled((step.context, step.n), f"step {t} of the {split} split")
            threading.Thread(target=_send_quietly, args=(held_out, message), daemon=True).start()
            expected = 1 + 8 * int(step_sizes.sum())
            try:
                payload = _recv(receiver, deadline, cap=expected)
            except _Stalled:
                return f"phase 2, {split} step {t}: the time limit passed"
            except _TooLarge:
                return f"phase 2, {split} step {t}: the reply announced the wrong size"
            except EOFError:
                return f"phase 2, {split} step {t}: the worker died"
            if len(payload) != expected or payload[:1] != b"\x01":
                return f"phase 2, {split} step {t}: a reply of {len(payload)} bytes, not a success of {expected}"
            values = np.frombuffer(payload, dtype="<f8", offset=1).astype(float)
            bounds = np.cumsum([0, *step_sizes])
            for j, i in enumerate(step.index):
                trial_values[i] = values[bounds[j]:bounds[j + 1]]
            trial_sizes[step.index] = step_sizes
        predictions[split] = np.concatenate(trial_values) if n_split else np.zeros(0)
        sizes[split] = trial_sizes
    _send_quietly(held_out, pickle.dumps(None))
    return predictions, sizes


def _start(process, errors: list) -> None:
    try:
        process.start()
    except Exception as exc:  # noqa: BLE001  (reported by the caller)
        errors.append(exc)


def run_job(job: FitJob, timeout_s: float | None = None) -> dict:
    """Run ``job`` in a fresh child process, in the two phases of the module
    docstring, and return the result. ``timeout_s`` limits the time after
    the handshake, both phases together; ``None`` means no limit. Raises
    ``InfrastructureError`` only if the worker fails before model code is
    loaded.

    The model file is ``job.model_file`` or, if that is ``None``, read with
    ``read_model_file`` (an unreadable file is the model's failure). Its
    bytes go to the child; a fit must report exactly its declared
    parameter names.
    The child never learns where the model file lives: the bytes are written
    into a fresh temporary directory, which becomes the child's working
    directory and is removed afterwards."""
    from auto_psych_harness.families import get_family, nuisance

    name = Path(job.model_path).name
    model_file = job.model_file
    if model_file is None:
        from auto_psych_harness.contracts import get_contract

        try:
            model_file = read_model_file(Path(job.model_path), get_contract(job.contract))
        except ContractViolation as exc:
            return _failure(str(exc), str(exc), "ModelFile")
    workdir = Path(tempfile.mkdtemp(prefix="aph-worker-"))
    (workdir / name).write_bytes(model_file.source)
    child_job = replace(job, model_path=str(workdir / name), predict={}, model_file=None)
    receiver, sender = _CONTEXT.Pipe(duplex=False)
    alive_receiver, alive_sender = _CONTEXT.Pipe(duplex=False)
    held_out_receiver, held_out_sender = _CONTEXT.Pipe(duplex=False)
    process = _CONTEXT.Process(target=_child_main, args=(child_job, sender, alive_receiver, held_out_receiver),
                               daemon=True)
    try:
        start_deadline = time.monotonic() + START_TIMEOUT_S
        start_errors: list[BaseException] = []
        starter = threading.Thread(target=_start, args=(process, start_errors), daemon=True)
        starter.start()
        starter.join(START_TIMEOUT_S)
        if starter.is_alive():
            raise InfrastructureError(f"the model worker for {name} did not start within {START_TIMEOUT_S:g} s")
        if start_errors:
            raise InfrastructureError(f"could not start a model worker for {name}: {start_errors[0]}")
        sender.close()
        alive_receiver.close()
        held_out_receiver.close()
        try:
            hello = json.loads(_recv(receiver, start_deadline, cap=2**20))
        except (EOFError, ValueError, _Stalled, _TooLarge):
            hello = None
        if not isinstance(hello, dict) or hello.get("handshake") != "ready":
            detail = hello.get("detail") if isinstance(hello, dict) else "no handshake"
            raise InfrastructureError(f"the model worker for {name} failed before loading the model: {detail}")
        start = time.monotonic()
        deadline = None if timeout_s is None else start + timeout_s
        family = get_family(job.family)
        visible_sizes = np.asarray(family.prediction_sizes(job.train.context, len(job.train)), dtype=int)
        try:
            payload = _recv(receiver, deadline, cap=fit_reply_cap(int(visible_sizes.sum())))
        except _Stalled as exc:
            return _failure(f"the model exceeded its time limit of {timeout_s:g} s",
                            f"no complete result after {timeout_s:g} s: {exc}", "Timeout")
        except _TooLarge as exc:
            return _failure(INVALID_RESULT, str(exc), "InvalidResult")
        except EOFError:
            process.join(5)
            return _failure("the model's worker process died", f"exit code {process.exitcode}", "WorkerDied")
        result = _decode(payload, int(visible_sizes.sum()), model_file.param_names)
        if result["status"] != "ok":
            return result
        params = dict(job.params) if job.params is not None else result["params"]
        try:
            visible = family.check_prediction(result["visible"], visible_sizes)
        except ContractViolation as exc:
            return _failure(f"its predictions for the visible trials are invalid: {exc}", str(exc),
                            "ContractViolation")
        held_out = _held_out_predictions(receiver, held_out_sender, job, family, deadline)
        if isinstance(held_out, str):
            return _failure(HELD_OUT_FAILURE, held_out, "HeldOutFailure")
        predictions, sizes = held_out
        return {
            "status": "ok",
            "params": params,
            "train_loglik": float(np.sum(family.log_prob(job.train.y, visible, visible_sizes,
                                                         nuisance(family, params)))),
            "converged": result["converged"],
            "note": result["note"],
            "predictions": predictions,
            "sizes": sizes,
            "wall_time_s": time.monotonic() - start,
        }
    finally:
        _kill_group(process)
        alive_sender.close()
        held_out_sender.close()
        receiver.close()
        if process.pid is not None:
            process.join(5)
        shutil.rmtree(workdir, ignore_errors=True)
