"""Run a model's code in a sandboxed child process that never sees held-out responses.

The invariant: **when model code predicts a held-out trial, it has seen only
the visible data and the contexts of held-out trials at the same or an
earlier step** (which the task built from responses of earlier steps of
their own groups); never the response of that trial or of a later one. The
harness process loads no model code. For each evaluation it starts a fresh
Python subprocess (``run_job``) wrapped in the OS sandbox (Linux ``bwrap``
with mount/PID/network namespaces; macOS ``sandbox-exec`` Seatbelt with
network, blocked-read, and outside-write denial). Starting it and its
handshake must finish within ``START_TIMEOUT_S``, or the harness raises
``InfrastructureError``. The child works in two phases.

- **Phase 1 (visible).** The child gets only the visible rows, with their
  responses. It validates the model, fits it (or takes given draws) and
  predicts the visible rows once for each of the fitter's
  ``predictive_draws`` S draws of the parameters (one for MLE). It replies
  with two frames: first a compact JSON metadata frame (parameters, their S
  draws, convergence, the fitter's note, plus ``visible_specs`` for
  ``torch_distribution``), or the model's error; immediately followed (on
  ``status == "ok"``) by a raw little-endian ``float64`` binary tensor frame
  (S rows of visible predictions for ``predictive``, or the contiguous
  distribution parameter buffer for ``torch_distribution``). This is the only
  phase whose text may reach agents. The harness scores visible predictions
  itself, so the model cannot forge ``train_loglik``.
- **Phase 2 (held out), step by step.** Only after phase 1's reply does the
  harness reveal held-out trials, in the causal order of
  ``task.reveal_steps``: at step t it sends the context of every held-out
  group's t-th trial, which the task built from the responses of steps
  before t, and nothing else. For ``predictive``, the child replies with
  ``b"\x01"`` and exactly S times the little-endian float64 values the
  family's ``prediction_sizes`` asks for; for ``torch_distribution``, it
  replies with ``b"\x01"``, a 4-byte uint32 JSON spec length, the UTF-8 JSON
  spec tree, and the contiguous little-endian float64 parameter buffer (or
  ``b"\x00"`` on failure). Only after validating step t does the harness send
  step t + 1, whose contexts may hold step t's responses. Anything else (an
  error, a wrong size, an allowlist or ``min_scale`` violation, death, the
  time limit) rejects the candidate with the fixed reason
  ``HELD_OUT_FAILURE``; a ``torch_distribution`` reply over a size cap adds
  only the run's per-trial budget at the visible size
  (``held_out_size_cap_reason``).

**Attribution follows a handshake.** Before any model code is imported, the
child starts its own process group, starts a thread that kills it if the
harness dies, builds the contract, family and fitter (before ``chdir`` into
the worker temp dir so relative ``cwd`` plug-in imports work), changes into
the temp dir, and sends ``ready``. Model code cannot forge that message,
because it has not been loaded yet.

Replies are read as JSON or raw floats, never unpickled: the model controls
the child and could otherwise send objects that run code in the parent.
On timeout, or whenever ``run_job`` returns or raises, the child's process
group is killed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import pickle
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field, replace
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from auto_psych_harness.attribution import model_failure_reason
from auto_psych_harness.contracts.torch_distribution import (
    SizeCapExceeded,
    budget_per_trial,
    check_value_cap,
    dist_binary_cap,
    per_trial_unit,
)
from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import ContractViolation, InfrastructureError
from auto_psych_harness.modelfile import ModelFile, read_model_file
from auto_psych_harness.runtime.sandbox import worker_environment, wrap_worker_command
from auto_psych_harness.task import Step, TaskCode, load_pickle

HELD_OUT_FAILURE = "the model failed while predicting held-out trials"
INVALID_RESULT = "the model's worker returned an invalid result"
START_TIMEOUT_S = 120.0   # starting the worker and its handshake, together
TEXT_LIMIT = 2**15            # characters of a reason, detail or note the child sends
FIT_REPLY_BASE_BYTES = 2**18  # room in a phase-1 JSON metadata frame for everything but the numbers
BYTES_PER_NUMBER = 40         # a JSON float and its separator, with room to spare
DIST_SPEC_CAP_PER_DRAW = 64 * 2**10   # 64 KiB JSON distribution spec tree per draw


def fit_reply_cap(n_numbers: int) -> int:
    """The most bytes a phase-1 JSON metadata frame may announce, for
    ``n_numbers`` numbers (parameters at every draw)."""
    return FIT_REPLY_BASE_BYTES + BYTES_PER_NUMBER * n_numbers


def held_out_size_cap_reason(n_visible: int, n_draws: int, max_elements: int) -> str:
    """The reason for a held-out reply over a size cap. It states the budget
    per trial at the visible split's size only: neither a held-out split's size
    nor anything the model sent for held-out trials, which may encode their
    contexts, reaches agents."""
    values, elements = budget_per_trial(n_visible, n_draws, max_elements)
    return (f"{HELD_OUT_FAILURE}: its distributions exceeded the run's size cap. Keep each trial's distribution "
            f"within the run's size budget: at most {values:,} float64 parameter values and {elements:,} "
            f"broadcast elements {per_trial_unit(n_draws)} (at the visible split's size).")


class _OverCap(str):
    """A phase-2 detail for a reply over a size cap (``_held_out_distributions``)."""


def _oversized_step(receiver: Connection, deadline: float | None, where: str, spec_cap: int) -> str:
    """The detail for a phase-2 ``torch_distribution`` reply that announced more
    bytes than its step allows. Its first 5 bytes (the success byte and the spec
    length) tell an oversized spec, a malformed reply, from parameter values over
    the byte cap (``_OverCap``)."""
    try:
        head = _read_exact(receiver.fileno(), 5, deadline)
    except (EOFError, _Stalled):
        return f"{where}: the reply exceeded the size cap"
    (spec_len,) = struct.unpack("!I", head[1:5])
    if head[:1] == b"\x01" and spec_len > spec_cap:
        return f"{where}: a distribution spec of {spec_len} bytes (the cap is {spec_cap})"
    return _OverCap(f"{where}: the reply's parameter values exceed the byte cap")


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
    draws: dict[str, list[float]] | None = None  # given (the lockbox): skip fitting, predict at these
    model_file: ModelFile | None = None       # the model file as the harness read it, if it did
    contract_options: dict = field(default_factory=dict)


def _failure(reason: str, detail: str, error_type: str | None) -> dict:
    return {"status": "model_failure", "reason": reason, "detail": detail, "error_type": error_type}


def _plugins(job: FitJob) -> tuple:
    from auto_psych_harness.contracts import get_contract
    from auto_psych_harness.families import get_family
    from auto_psych_harness.fitting import get_fitter

    return (
        get_contract(job.contract, **job.contract_options),
        get_family(job.family),
        get_fitter(job.fitter, **job.fitter_options),
    )


def fit_visible(
    job: FitJob, contract: Any, family: Any, fitter: Any
) -> tuple[dict, bytes | None, Any, list[dict] | None]:
    """Phase 1, in the child after the handshake: validate, fit (or take
    ``job.draws``) and predict the visible rows at each draw. Returns the
    JSON metadata reply, the raw float64 binary frame (``None`` on failure),
    and—if it succeeded—the model and the parameters of each draw for
    phase 2."""
    path = Path(job.model_path)
    try:
        model = contract.validate(path, job.train, family)
        if job.draws is None:
            fit = fitter.fit(model, job.train, seed=job.seed)
            params, converged, note = fit.params, fit.converged, fit.note
            draws = fit.draws if fit.draws is not None else {k: [v] for k, v in fit.params.items()}
        else:
            draws, converged, note = job.draws, True, ""
            params = {k: float(np.mean(v)) for k, v in draws.items()}
        at = [{k: float(v[s]) for k, v in draws.items()} for s in range(fitter.predictive_draws)]
        if contract.name == "torch_distribution":
            from auto_psych_harness.contracts.torch_distribution import serialize_distributions

            dists = [fitter.predict(model, p, job.train.context, len(job.train)) for p in at]
            specs, visible_bytes = serialize_distributions(dists)
            reply: dict[str, Any] = {
                "status": "ok",
                "params": params,
                "draws": {k: [float(x) for x in v] for k, v in draws.items()},
                "converged": converged,
                "note": _clip(note),
                "visible_specs": specs,
            }
        else:
            visible = predict_draws(model, at, fitter, job.train.context, len(job.train))
            visible_bytes = np.ascontiguousarray(visible, dtype="<f8").tobytes()
            reply = {
                "status": "ok",
                "params": params,
                "draws": {k: [float(x) for x in v] for k, v in draws.items()},
                "converged": converged,
                "note": _clip(note),
            }
    except BaseException as exc:  # noqa: BLE001  (model code may raise anything)
        reason = model_failure_reason(exc, path)
        if reason is None:
            return {"status": "error", "detail": _clip(traceback.format_exc())}, None, None, None
        return _failure(_clip(reason), _clip(reason), type(exc).__name__), None, None, None
    return reply, visible_bytes, model, at


def predict_draws(model: Any, at: list[dict], fitter: Any, context: Any, n: int) -> np.ndarray:
    """The fitter's prediction for ``n`` trials at each parameter setting in
    ``at``, one row per draw (float64)."""
    return np.stack([np.asarray(fitter.predict(model, params, context, n), dtype="<f8") for params in at])


def predict_step(model: Any, at: list[dict], fitter: Any, context: Any, n: int) -> bytes:
    """One phase-2 step, in the child: ``b"\\x01"`` and the float64
    predictions for the step's ``n`` trials at each draw, draw after draw, or
    ``b"\\x00"`` if anything fails. The harness checks the count against the
    sizes it computes."""
    try:
        prediction = predict_draws(model, at, fitter, context, n)
        return b"\x01" + prediction.tobytes() if prediction.ndim == 2 else b"\x00"
    except BaseException:  # noqa: BLE001
        return b"\x00"


def predict_distribution_step(model: Any, at: list[dict], fitter: Any, context: Any, n: int) -> bytes:
    """One phase-2 step for ``torch_distribution``: ``b"\\x01"`` + 4-byte
    uint32 JSON spec length + UTF-8 JSON spec + raw little-endian float64
    buffer, or ``b"\\x00"`` if anything fails."""
    try:
        from auto_psych_harness.contracts.torch_distribution import serialize_distributions

        dists = [fitter.predict(model, params, context, n) for params in at]
        specs, raw_bytes = serialize_distributions(dists)
        spec_bytes = json.dumps({"specs": specs}).encode("utf-8")
        return b"\x01" + struct.pack("!I", len(spec_bytes)) + spec_bytes + raw_bytes
    except BaseException:  # noqa: BLE001
        return b"\x00"


def _plain(value: Any) -> Any:
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"cannot send {type(value).__name__} from the worker")


def _die_with_harness(alive: Connection) -> None:
    """Block until the harness's end of the liveness pipe closes (the harness
    returned or was killed), then kill this worker's whole process group."""
    try:
        alive.recv_bytes()
    except (EOFError, OSError):
        pass
    try:
        os.killpg(0, signal.SIGKILL)
    except OSError:
        os._exit(1)


def _child_main(job: FitJob, conn: Connection, alive: Connection, held_out: Connection,
                code: TaskCode | None = None) -> None:
    try:
        os.setsid()
        threading.Thread(target=_die_with_harness, args=(alive,), daemon=True).start()
        # Resolve plug-ins before chdir so relative cwd module:attr imports still work.
        plugins = _plugins(job)
        os.chdir(Path(job.model_path).parent)
    except BaseException:  # noqa: BLE001
        conn.send_bytes(json.dumps({"handshake": "failed", "detail": traceback.format_exc()}).encode())
        return
    conn.send_bytes(json.dumps({"handshake": "ready"}).encode())
    # Model code runs from here on.
    model = None
    visible_bytes: bytes | None = None
    try:
        reply, visible_bytes, model, at = fit_visible(job, *plugins)
        payload = json.dumps(reply, default=_plain)
    except BaseException:  # noqa: BLE001
        model, visible_bytes = None, None
        payload = json.dumps({"status": "error", "detail": _clip(traceback.format_exc())})
    conn.send_bytes(payload.encode("utf-8"))
    if model is None or visible_bytes is None or at is None:
        return
    conn.send_bytes(visible_bytes)
    is_dist = plugins[0].name == "torch_distribution"
    while (step := load_pickle(held_out.recv_bytes(), code)) is not None:
        if is_dist:
            conn.send_bytes(predict_distribution_step(model, at, plugins[2], *step))
        else:
            conn.send_bytes(predict_step(model, at, plugins[2], *step))
    conn.close()


def _worker_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-fd", type=int, required=True)
    parser.add_argument("--reply-fd", type=int, required=True)
    parser.add_argument("--alive-fd", type=int, required=True)
    parser.add_argument("--held-out-fd", type=int, required=True)
    parser.add_argument("--task-module")
    parser.add_argument("--task-file")
    args = parser.parse_args(argv)
    code = TaskCode(args.task_module, Path(args.task_file)) if args.task_file else None
    job_conn = Connection(args.job_fd, writable=False)
    reply_conn = Connection(args.reply_fd, readable=False)
    alive_conn = Connection(args.alive_fd, writable=False)
    held_out_conn = Connection(args.held_out_fd, writable=False)
    try:
        job = load_pickle(job_conn.recv_bytes(), code)
        job_conn.close()
    except BaseException:  # noqa: BLE001
        try:
            reply_conn.send_bytes(json.dumps({"handshake": "failed", "detail": traceback.format_exc()}).encode())
        except OSError:
            pass
        return 1
    _child_main(job, reply_conn, alive_conn, held_out_conn, code)
    return 0


def _real(value: Any, finite: bool = True) -> bool:
    """A JSON number that is a float (not a bool, not too big for one), and finite if asked."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        value = float(value)
    except OverflowError:
        return False
    return math.isfinite(value) or not finite


def _well_formed(
    result: Any,
    param_names: tuple[str, ...] | None,
    n_draws: int,
    *,
    is_distribution: bool = False,
) -> bool:
    """The exact shape of a phase-1 JSON metadata frame. A success has
    exactly ``status``, ``params`` (the model's declared parameter names plus
    the family's nuisance parameters, with no collisions, each a finite float),
    ``draws`` (the same names, each a list of ``n_draws`` finite floats),
    ``converged``, ``note``, and (for ``torch_distribution``)
    ``visible_specs``. Visible float64 numbers follow in Frame 2."""
    if not isinstance(result, dict):
        return False
    status = result.get("status")
    if status == "error":
        return isinstance(result.get("detail"), str)
    if status == "model_failure":
        return (isinstance(result.get("reason"), str) and isinstance(result.get("detail"), str)
                and isinstance(result.get("error_type"), (str, type(None))))
    expected_keys = {"status", "params", "draws", "converged", "note"}
    if is_distribution:
        expected_keys.add("visible_specs")
    params, draws = result.get("params"), result.get("draws")
    return (
        set(result) == expected_keys
        and status == "ok"
        and isinstance(params, dict)
        and param_names is not None
        and len(set(param_names)) == len(param_names)
        and sorted(params) == sorted(param_names)
        and all(_real(v) for v in params.values())
        and isinstance(draws, dict) and sorted(draws) == sorted(param_names)
        and all(isinstance(v, list) and len(v) == n_draws and all(_real(x) for x in v) for v in draws.values())
        and isinstance(result["converged"], bool)
        and isinstance(result["note"], str)
    )


def _kill_group(process: subprocess.Popen | None) -> None:
    """Kill the child's process group (it called setsid, so the group id is its pid)."""
    if process is None or process.pid is None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        process.kill()
    except OSError:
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


def _recv(conn: Connection, deadline: float | None, cap: int) -> bytes:
    """One message sent with ``Connection.send_bytes`` (a 4-byte big-endian
    length, then the bytes), read from the raw pipe so that the deadline
    bounds the whole read, and refused if it announces more than ``cap``
    bytes."""
    (size,) = struct.unpack("!i", _read_exact(conn.fileno(), 4, deadline))
    if not 0 <= size <= cap:
        raise _TooLarge(f"a message of {size} bytes announced (the cap is {cap})")
    return _read_exact(conn.fileno(), size, deadline)


def _decode(
    payload: bytes,
    param_names: tuple[str, ...] | None,
    n_draws: int,
    *,
    is_distribution: bool = False,
) -> dict:
    """A phase-1 JSON metadata frame; anything malformed is the model's failure."""
    try:
        result = json.loads(payload)
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        return _failure(INVALID_RESULT, f"the result could not be parsed: {type(exc).__name__}", "InvalidResult")
    if not _well_formed(result, param_names, n_draws, is_distribution=is_distribution):
        return _failure(INVALID_RESULT, f"unexpected result shape: {str(result)[:200]}", "InvalidResult")
    if result["status"] == "error":
        return _failure("the model's worker reported an error", result["detail"], "WorkerError")
    if result["status"] == "ok":
        result["params"] = {k: float(v) for k, v in result["params"].items()}
        result["draws"] = {k: [float(x) for x in v] for k, v in result["draws"].items()}
        if is_distribution:
            from auto_psych_harness.contracts.torch_distribution import validate_specs_and_float_count

            try:
                result["_visible_floats"] = validate_specs_and_float_count(result["visible_specs"], n_draws=n_draws)
            except ContractViolation as exc:
                return _failure(INVALID_RESULT, f"invalid visible distribution spec: {exc}", "InvalidResult")
    return result


def _pickled(obj: Any, what: str) -> bytes:
    """``obj`` pickled here, in the harness's main thread: a context the harness
    built and cannot pickle is the harness's failure, not the model's."""
    try:
        return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:  # noqa: BLE001  (pickling raises many types)
        raise InfrastructureError(f"the harness could not send {what} to the model worker: "
                                  f"{type(exc).__name__}: {exc}") from exc


def _send_quietly(conn: Connection, payload: bytes) -> None:
    """Send pickled bytes to the child (in a thread, as the child may not
    read); if the child is gone, the read side reports it."""
    try:
        conn.send_bytes(payload)
    except (OSError, ValueError):
        pass


def _held_out_predictions(receiver: Connection, held_out: Connection, job: FitJob, family: Any,
                          deadline: float | None, n_draws: int) -> tuple[dict, dict] | str:
    """Phase 2: for each split, reveal its steps one at a time (send a
    step's context and size, then read back exactly ``n_draws`` times the
    number of floats the family's ``prediction_sizes`` gives for it, before
    sending the next). Returns the predictions per split (one row per draw,
    each flat in the split's trial order) and the sizes, or a harness-only
    detail."""
    predictions, sizes = {}, {}
    for split, steps in job.predict.items():
        n_split = sum(step.n for step in steps)
        trial_values: list = [None] * n_split
        trial_sizes = np.zeros(n_split, dtype=int)
        for t, step in enumerate(steps):
            step_sizes = np.asarray(family.prediction_sizes(step.context, step.n), dtype=int)
            message = _pickled((step.context, step.n), f"step {t} of the {split} split")
            threading.Thread(target=_send_quietly, args=(held_out, message), daemon=True).start()
            expected = 1 + 8 * n_draws * int(step_sizes.sum())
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
            values = np.frombuffer(payload, dtype="<f8", offset=1).astype(float).reshape(n_draws, -1)
            bounds = np.cumsum([0, *step_sizes])
            for j, i in enumerate(step.index):
                trial_values[i] = values[:, bounds[j]:bounds[j + 1]]
            trial_sizes[step.index] = step_sizes
        predictions[split] = np.concatenate(trial_values, axis=1) if n_split else np.zeros((n_draws, 0))
        sizes[split] = trial_sizes
    _send_quietly(held_out, pickle.dumps(None))
    return predictions, sizes


def _held_out_distributions(
    receiver: Connection,
    held_out: Connection,
    job: FitJob,
    family: Any,
    deadline: float | None,
    n_draws: int,
    *,
    expected_event_shape: tuple[int, ...],
    expected_is_discrete: bool,
    min_scale: float | None,
    max_elements: int,
) -> dict[str, list[tuple[np.ndarray, list[Any]]]] | str:
    """Phase 2 for ``torch_distribution``: reveal steps one at a time,
    deserialize and validate each step's allowlisted distributions (exactly
    one spec per draw, shapes, ``min_scale``, discrete/continuous
    consistency) in the harness before revealing the next step. The
    distributions of all steps together may span at most ``max_elements``
    (the contract's ``max_dist_elements``) broadcast elements."""
    from auto_psych_harness.contracts.torch_distribution import (
        deserialize_distributions,
        spec_elements,
    )

    distributions: dict[str, list[tuple[np.ndarray, list[Any]]]] = {}
    kept_elements = 0  # every step's distributions are kept until scoring: cap them together
    spec_cap = DIST_SPEC_CAP_PER_DRAW * n_draws
    expected_event = expected_event_shape
    for split, steps in job.predict.items():
        split_dists: list[tuple[np.ndarray, list[Any]]] = []
        for t, step in enumerate(steps):
            message = _pickled((step.context, step.n), f"step {t} of the {split} split")
            threading.Thread(target=_send_quietly, args=(held_out, message), daemon=True).start()
            step_cap = 5 + spec_cap + dist_binary_cap(n_draws, step.n)
            try:
                payload = _recv(receiver, deadline, cap=step_cap)
            except _Stalled:
                return f"phase 2, {split} step {t}: the time limit passed"
            except _TooLarge:
                return _oversized_step(receiver, deadline, f"phase 2, {split} step {t}", spec_cap)
            except EOFError:
                return f"phase 2, {split} step {t}: the worker died"
            if len(payload) < 5 or payload[:1] != b"\x01":
                return f"phase 2, {split} step {t}: worker failed to produce distributions"
            (spec_len,) = struct.unpack("!I", payload[1:5])
            if spec_len > spec_cap or 5 + spec_len > len(payload):
                return f"phase 2, {split} step {t}: invalid distribution spec length {spec_len}"
            try:
                spec_obj = json.loads(payload[5 : 5 + spec_len])
            except (ValueError, UnicodeDecodeError, RecursionError) as exc:
                return f"phase 2, {split} step {t}: invalid distribution spec JSON ({type(exc).__name__})"
            if not isinstance(spec_obj, dict) or set(spec_obj) != {"specs"}:
                return f"phase 2, {split} step {t}: unexpected distribution spec envelope"
            if not isinstance(spec_obj["specs"], list) or len(spec_obj["specs"]) != n_draws:
                return f"phase 2, {split} step {t}: expected {n_draws} distribution spec(s), one per draw"
            raw_bytes = payload[5 + spec_len :]
            try:
                dists, step_is_discrete = deserialize_distributions(
                    spec_obj["specs"],
                    raw_bytes,
                    expected_batch=step.n,
                    expected_event_shape=expected_event,
                    min_scale=min_scale,
                    expected_is_discrete=expected_is_discrete,
                    max_elements=max_elements - kept_elements,
                )
            except SizeCapExceeded:
                return _OverCap(f"phase 2, {split} step {t}: the held-out steps so far exceed "
                                f"max_dist_elements ({max_elements})")
            except ContractViolation as exc:
                return f"phase 2, {split} step {t}: {exc}"
            kept_elements += spec_elements(spec_obj["specs"])
            if step_is_discrete != expected_is_discrete:
                return f"phase 2, {split} step {t}: distribution discreteness changed between visible and held-out"
            split_dists.append((step.index, dists))
        distributions[split] = split_dists
    _send_quietly(held_out, pickle.dumps(None))
    return distributions


def _plugin_import_paths(job: FitJob, blocked: Sequence[Path]) -> list[Path]:
    """Non-blocked directories needed to import custom ``module:attr`` plug-ins."""
    blocked_resolved = [Path(p).resolve() for p in blocked]

    def _is_blocked(p: Path) -> bool:
        rp = p.resolve()
        return any(rp == b or rp.is_relative_to(b) for b in blocked_resolved)

    paths: list[Path] = []
    for spec_str in (job.contract, job.family, job.fitter):
        if ":" not in spec_str:
            continue
        mod_name = spec_str.split(":", 1)[0]
        top_name = mod_name.split(".", 1)[0]
        if not top_name:
            continue
        try:
            spec = importlib.util.find_spec(top_name)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            continue
        roots: list[Path] = []
        if spec.submodule_search_locations:
            roots.extend(Path(loc).parent.resolve() for loc in spec.submodule_search_locations)
        elif spec.has_location and spec.origin:
            roots.append(Path(spec.origin).parent.resolve())
        for root in roots:
            if not _is_blocked(root) and root not in paths:
                paths.append(root)
    return paths


def _spawn_worker(
    argv: Sequence[str],
    *,
    env: dict[str, str],
    pass_fds: tuple[int, ...],
    cwd: Path,
    stderr_file: Any,
) -> subprocess.Popen:
    return subprocess.Popen(
        list(argv),
        env=env,
        cwd=str(cwd),
        pass_fds=pass_fds,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=stderr_file,
    )


def _close_fd(fd: int | None) -> None:
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass


def run_job(
    job: FitJob,
    timeout_s: float | None = None,
    *,
    sandbox: bool = True,
    blocked_paths: Sequence[Path] = (),
    task_code: TaskCode | None = None,
) -> dict:
    """Run ``job`` in a fresh (and by default OS-sandboxed) child subprocess, in
    the two phases of the module docstring, and return the result. ``timeout_s``
    limits the time after the handshake, both phases together; ``None`` means no
    limit. Raises ``InfrastructureError`` only if the worker fails before model
    code is loaded.

    The model file is ``job.model_file`` or, if that is ``None``, read with
    ``read_model_file`` (an unreadable file is the model's failure). Its bytes
    go to the child; a fit must report exactly its declared parameter names
    plus the family's nuisance parameters (with no collisions), and S draws of
    each, S being the fitter's ``predictive_draws``. Predictions come back
    as S rows; the in-sample ``train_loglik`` is the summed log posterior
    predictive over the draws (``families.log_posterior_predictive``). With
    ``job.draws`` (the lockbox) the result's ``draws`` are those, and
    ``params`` their means.
    The child never learns where the model file lives: the bytes are written
    into a fresh temporary directory, which becomes the child's working
    directory after plug-ins are loaded and is removed afterwards.

    ``task_code`` (a copy of the task's code, no data) is readable in the
    sandbox and on the child's ``sys.path``; the child unpickles the job and
    each step with it (``task.load_pickle``), so contexts may hold objects of
    classes the task defines and a family may live beside the task file.
    ``blocked_paths`` (the task directory, the run directory) stay unreadable."""
    from auto_psych_harness.families import get_family, log_posterior_predictive
    from auto_psych_harness.fitting import get_fitter

    name = Path(job.model_path).name
    model_file = job.model_file
    if model_file is None:
        from auto_psych_harness.contracts import get_contract

        try:
            model_file = read_model_file(Path(job.model_path), get_contract(job.contract, **job.contract_options))
        except ContractViolation as exc:
            return _failure(str(exc), str(exc), "ModelFile")

    workdir = Path(tempfile.mkdtemp(prefix="aph-worker-"))
    (workdir / name).write_bytes(model_file.source)
    child_job = replace(job, model_path=str(workdir / name), predict={}, model_file=None)
    job_payload = _pickled(child_job, "the phase-1 job")

    plugin_dirs = _plugin_import_paths(job, blocked_paths)
    base_env = dict(os.environ)
    if plugin_dirs:
        existing_pp = base_env.get("PYTHONPATH", "")
        extra_pp = os.pathsep.join(str(p) for p in plugin_dirs)
        base_env["PYTHONPATH"] = f"{extra_pp}{os.pathsep}{existing_pp}" if existing_pp else extra_pp

    job_r, job_w = os.pipe()
    reply_r, reply_w = os.pipe()
    alive_r, alive_w = os.pipe()
    held_out_r, held_out_w = os.pipe()

    raw_cmd = [
        sys.executable,
        "-m",
        "auto_psych_harness.worker",
        "--job-fd", str(job_r),
        "--reply-fd", str(reply_w),
        "--alive-fd", str(alive_r),
        "--held-out-fd", str(held_out_r),
    ]
    readable = list(plugin_dirs)
    if task_code is not None:
        raw_cmd += ["--task-module", task_code.module, "--task-file", str(task_code.file)]
        readable.append(task_code.dir)
    stderr_file = tempfile.TemporaryFile()
    process: subprocess.Popen | None = None
    job_sender: Connection | None = None
    receiver: Connection | None = None
    alive_sender: Connection | None = None
    held_out_sender: Connection | None = None
    child_fds_open = True

    try:
        if sandbox:
            argv, child_env = wrap_worker_command(
                raw_cmd,
                workdir=workdir,
                blocked_paths=blocked_paths,
                readable_paths=readable,
                env=base_env,
            )
            spawn_cwd = workdir
        else:
            argv = raw_cmd
            child_env = worker_environment(base_env)
            child_env["HOME"] = str(workdir)
            child_env["TMPDIR"] = str(workdir)
            spawn_cwd = Path.cwd()

        start_deadline = time.monotonic() + START_TIMEOUT_S
        started: list[subprocess.Popen] = []
        start_errors: list[BaseException] = []

        def _do_start() -> None:
            try:
                started.append(
                    _spawn_worker(
                        argv,
                        env=child_env,
                        pass_fds=(job_r, reply_w, alive_r, held_out_r),
                        cwd=spawn_cwd,
                        stderr_file=stderr_file,
                    )
                )
            except BaseException as exc:  # noqa: BLE001
                start_errors.append(exc)

        starter = threading.Thread(target=_do_start, daemon=True)
        starter.start()
        starter.join(START_TIMEOUT_S)
        if starter.is_alive():
            raise InfrastructureError(f"the model worker for {name} did not start within {START_TIMEOUT_S:g} s")
        if start_errors:
            raise InfrastructureError(f"could not start a model worker for {name}: {start_errors[0]}")
        process = started[0]

        # Close child ends in parent.
        for fd in (job_r, reply_w, alive_r, held_out_r):
            _close_fd(fd)
        child_fds_open = False

        job_sender = Connection(job_w, readable=False)
        receiver = Connection(reply_r, writable=False)
        alive_sender = Connection(alive_w, readable=False)
        held_out_sender = Connection(held_out_w, readable=False)

        threading.Thread(target=_send_quietly, args=(job_sender, job_payload), daemon=True).start()

        try:
            hello = json.loads(_recv(receiver, start_deadline, cap=2**20))
        except (EOFError, ValueError, _Stalled, _TooLarge):
            hello = None
        if not isinstance(hello, dict) or hello.get("handshake") != "ready":
            stderr_file.seek(0)
            stderr_tail = stderr_file.read(4096).decode("utf-8", errors="replace").strip()
            detail = hello.get("detail") if isinstance(hello, dict) else (stderr_tail or "no handshake")
            raise InfrastructureError(f"the model worker for {name} failed before loading the model: {detail}")

        start = time.monotonic()
        deadline = None if timeout_s is None else start + timeout_s
        from auto_psych_harness.contracts import get_contract

        contract_obj = get_contract(job.contract, **job.contract_options)
        is_dist = contract_obj.name == "torch_distribution"
        family = get_family(job.family)
        n_draws = get_fitter(job.fitter, **job.fitter_options).predictive_draws
        visible_sizes = np.asarray(family.prediction_sizes(job.train.context, len(job.train)), dtype=int)
        n_visible = n_draws * int(visible_sizes.sum())
        expected_params = (
            None
            if model_file.param_names is None
            else (*model_file.param_names, *getattr(family, "nuisance_params", ()))
        )
        n_param_numbers = n_draws * (1 + len(expected_params or ()))
        meta_cap = fit_reply_cap(n_param_numbers) + (DIST_SPEC_CAP_PER_DRAW * n_draws if is_dist else 0)
        try:
            payload = _recv(receiver, deadline, cap=meta_cap)
        except _Stalled as exc:
            return _failure(f"the model exceeded its time limit of {timeout_s:g} s",
                            f"no complete result after {timeout_s:g} s: {exc}", "Timeout")
        except _TooLarge as exc:
            return _failure(INVALID_RESULT, str(exc), "InvalidResult")
        except EOFError:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            return _failure("the model's worker process died", f"exit code {process.returncode}", "WorkerDied")
        result = _decode(payload, expected_params, n_draws, is_distribution=is_dist)
        if result["status"] != "ok":
            return result

        if is_dist:
            expected_visible_bytes = 8 * result["_visible_floats"]
            try:
                check_value_cap(result["_visible_floats"], n_trials=len(job.train), n_draws=n_draws)
            except SizeCapExceeded as exc:
                return _failure(str(exc), f"visible distribution buffer of {expected_visible_bytes} bytes exceeds "
                                f"cap of {dist_binary_cap(n_draws, len(job.train))}", "SizeCapExceeded")
        else:
            expected_visible_bytes = 8 * n_visible

        try:
            raw_visible = _recv(receiver, deadline, cap=expected_visible_bytes)
        except _Stalled as exc:
            return _failure(f"the model exceeded its time limit of {timeout_s:g} s",
                            f"no complete binary result after {timeout_s:g} s: {exc}", "Timeout")
        except _TooLarge as exc:
            return _failure(INVALID_RESULT, str(exc), "InvalidResult")
        except EOFError:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            return _failure("the model's worker process died", f"exit code {process.returncode}", "WorkerDied")
        if len(raw_visible) != expected_visible_bytes:
            return _failure(
                INVALID_RESULT,
                f"visible binary frame had {len(raw_visible)} bytes; expected {expected_visible_bytes}",
                "InvalidResult",
            )

        if job.draws is None:
            params, draws = result["params"], result["draws"]
        else:
            draws = {k: [float(x) for x in v] for k, v in job.draws.items()}
            params = {k: float(np.mean(v)) for k, v in draws.items()}

        if is_dist:
            from auto_psych_harness.contracts.torch_distribution import (
                deserialize_distributions,
                log_posterior_predictive_torch,
                resolve_min_scale,
            )

            eff_min_scale = resolve_min_scale(
                getattr(contract_obj, "min_scale", None), getattr(family, "min_scale", None)
            )
            y_vis = (
                family.stack_responses(job.train.y)
                if hasattr(family, "stack_responses")
                else np.asarray(job.train.y, dtype=np.float64)
            )
            fam_event = getattr(family, "event_shape", None)
            expected_event_shape = tuple(fam_event) if fam_event is not None else tuple(y_vis.shape[1:])
            try:
                visible_dists, is_discrete = deserialize_distributions(
                    result["visible_specs"],
                    raw_visible,
                    expected_batch=len(job.train),
                    expected_event_shape=expected_event_shape,
                    min_scale=eff_min_scale,
                    expected_is_discrete=contract_obj.run_is_discrete(family),
                    max_elements=contract_obj.max_dist_elements,
                )
                train_loglik = float(np.sum(log_posterior_predictive_torch(visible_dists, y_vis)))
            except ContractViolation as exc:
                return _failure(f"its predictions for the visible trials are invalid: {exc}", str(exc),
                                type(exc).__name__)
            held_out_dists = _held_out_distributions(
                receiver,
                held_out_sender,
                job,
                family,
                deadline,
                n_draws,
                expected_event_shape=expected_event_shape,
                expected_is_discrete=is_discrete,
                min_scale=eff_min_scale,
                max_elements=contract_obj.max_dist_elements,
            )
            if isinstance(held_out_dists, _OverCap):
                reason = held_out_size_cap_reason(len(job.train), n_draws, contract_obj.max_dist_elements)
                return _failure(reason, held_out_dists, "HeldOutFailure")
            if isinstance(held_out_dists, str):
                return _failure(HELD_OUT_FAILURE, held_out_dists, "HeldOutFailure")
            return {
                "status": "ok",
                "params": params,
                "draws": draws,
                "train_loglik": train_loglik,
                "converged": result["converged"],
                "note": result["note"],
                "distributions": held_out_dists,
                "is_discrete": is_discrete,
                "wall_time_s": time.monotonic() - start,
            }

        visible_arr = np.frombuffer(raw_visible, dtype="<f8").astype(float).reshape(n_draws, -1)
        is_discrete = bool(getattr(family, "is_discrete", True))
        try:
            train_loglik = float(np.sum(log_posterior_predictive(family, job.train.y, visible_arr,
                                                                 visible_sizes, draws)))
        except ContractViolation as exc:
            return _failure(f"its predictions for the visible trials are invalid: {exc}", str(exc),
                            "ContractViolation")
        held_out = _held_out_predictions(receiver, held_out_sender, job, family, deadline, n_draws)
        if isinstance(held_out, str):
            return _failure(HELD_OUT_FAILURE, held_out, "HeldOutFailure")
        predictions, sizes = held_out
        return {
            "status": "ok",
            "params": params,
            "draws": draws,
            "train_loglik": train_loglik,
            "converged": result["converged"],
            "note": result["note"],
            "predictions": predictions,
            "sizes": sizes,
            "is_discrete": is_discrete,
            "wall_time_s": time.monotonic() - start,
        }
    finally:
        _kill_group(process)
        if child_fds_open:
            for fd in (job_r, reply_w, alive_r, held_out_r):
                _close_fd(fd)
        for conn, raw_fd in (
            (job_sender, job_w),
            (alive_sender, alive_w),
            (held_out_sender, held_out_w),
            (receiver, reply_r),
        ):
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            else:
                _close_fd(raw_fd)
        if process is not None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        stderr_file.close()
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(_worker_cli())
