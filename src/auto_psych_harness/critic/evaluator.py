"""Sandboxed statistic evaluation, report rendering, and critic workspace staging.

Agent-written ``stat_*.py`` files are never imported in the harness process.
Each statistic runs in its own fresh child subprocess wrapped with
:func:`auto_psych_harness.runtime.sandbox.wrap_worker_command` (when
``sandbox=True``). The worker handshakes after loading the staged data and
before importing the statistic file: failures before the handshake raise
:class:`InfrastructureError`; anything after it (exceptions, timeouts, crashes,
oversized/malformed replies, sandbox denials) is isolated as that statistic's
``error`` without failing other statistics or crashing the harness.

Replies cross the pipe as plain JSON numbers read against a deadline and byte
cap, never pickled. All statistical scoring (rank p-values, BH q-values,
``gap_human_sds``) happens in the harness process.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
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
import uuid
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from auto_psych_harness.critic.scoring import (
    StatisticResult,
    benjamini_hochberg,
    group_bootstrap_indices,
    score_statistic,
    validate_critic_params,
)
from auto_psych_harness.errors import ContractViolation, InfrastructureError
from auto_psych_harness.modelfile import read_model_bytes
from auto_psych_harness.records import (
    SCHEMA_VERSION,
    build_dir_atomic,
    write_json,
    write_table,
)
from auto_psych_harness.runtime.sandbox import worker_environment, wrap_worker_command

MAX_STATS = 12
DEFAULT_PER_STAT_TIMEOUT_S = 2.0
START_TIMEOUT_S = 120.0
TEXT_LIMIT = 4096
REPLY_BASE_BYTES = 2**16
BYTES_PER_NUMBER = 40


def _clip(text: str) -> str:
    return text if len(text) <= TEXT_LIMIT else text[:TEXT_LIMIT] + " [...]"


def _is_finite_real(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


@dataclass(frozen=True)
class CriticReport:
    """Versioned, source-bound output of evaluating a critic's statistic files."""

    results: tuple[StatisticResult, ...]
    source_hashes: dict[str, str]
    n_replicates: int
    n_bootstrap: int
    alpha: float
    schema_version: int = SCHEMA_VERSION

    def to_record(self) -> dict[str, Any]:
        """Serialize to a versioned, strict-JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "n_replicates": int(self.n_replicates),
            "n_bootstrap": int(self.n_bootstrap),
            "alpha": float(self.alpha),
            "source_hashes": dict(self.source_hashes),
            "results": [r.to_record() for r in self.results],
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> CriticReport:
        """Reconstruct a :class:`CriticReport`, refusing unknown ``schema_version``."""
        if not isinstance(record, Mapping):
            raise ValueError(f"expected mapping for CriticReport, got {type(record).__name__}")
        version = record.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"expected CriticReport with schema_version {SCHEMA_VERSION}, got {version!r}"
            )
        source_hashes = record.get("source_hashes")
        raw_results = record.get("results")
        if not isinstance(source_hashes, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in source_hashes.items()
        ):
            raise ValueError("CriticReport requires string-to-string 'source_hashes'")
        if not isinstance(raw_results, list):
            raise ValueError("CriticReport requires list 'results'")
        n_replicates = record.get("n_replicates")
        n_bootstrap = record.get("n_bootstrap")
        alpha = record.get("alpha")
        if (
            isinstance(n_replicates, bool)
            or not isinstance(n_replicates, int)
            or isinstance(n_bootstrap, bool)
            or not isinstance(n_bootstrap, int)
            or not _is_finite_real(alpha)
        ):
            raise ValueError("CriticReport requires valid integer counts and finite float 'alpha'")
        return cls(
            results=tuple(StatisticResult.from_record(item) for item in raw_results),
            source_hashes=dict(source_hashes),
            n_replicates=n_replicates,
            n_bootstrap=n_bootstrap,
            alpha=float(alpha),
            schema_version=SCHEMA_VERSION,
        )


def _discover_stat_paths(stat_dir: Path) -> list[Path]:
    directory = Path(stat_dir)
    if not directory.is_dir():  # the critic agent writes it, so this is the agent's doing
        raise ContractViolation(f"stat_dir is not a directory: {directory}")
    return sorted(directory.glob("stat_*.py"), key=lambda p: p.name)


def _read_stat_sources(stat_dir: Path) -> list[tuple[str, bytes, str]]:
    """Read every ``stat_*.py`` safely (regular file, no symlinks, size-capped)
    and return ``(filename, raw_bytes, sha256_hex)`` triples."""
    sources: list[tuple[str, bytes, str]] = []
    for path in _discover_stat_paths(stat_dir):
        raw = read_model_bytes(path)
        digest = hashlib.sha256(raw).hexdigest()
        sources.append((path.name, raw, digest))
    return sources


def hash_statistics(stat_dir: Path) -> dict[str, str]:
    """SHA-256 hex digest of every ``stat_*.py`` file in ``stat_dir``.

    Raises ``ContractViolation`` if ``stat_dir`` is not a directory or a
    statistic file is unreadable."""
    return {name: digest for name, _, digest in _read_stat_sources(stat_dir)}


def verify_report_freshness(report: CriticReport, stat_dir: Path) -> None:
    """Raise ``ValueError`` if ``stat_dir``'s current ``stat_*.py`` hashes do
    not exactly match ``report.source_hashes``, and ``ContractViolation`` if
    ``stat_dir`` is not a directory or a statistic file is unreadable."""
    current = hash_statistics(stat_dir)
    if current == report.source_hashes:
        return
    expected = report.source_hashes
    added = sorted(set(current) - set(expected))
    removed = sorted(set(expected) - set(current))
    modified = sorted(k for k in set(current) & set(expected) if current[k] != expected[k])
    parts: list[str] = []
    if modified:
        parts.append(f"modified: {', '.join(modified)}")
    if added:
        parts.append(f"added: {', '.join(added)}")
    if removed:
        parts.append(f"removed: {', '.join(removed)}")
    raise ValueError(f"stale critic report for {stat_dir} ({'; '.join(parts)})")


# ---------------------------------------------------------------------------
# Subprocess pipe & lifecycle helpers (mirrors worker.py without private coupling)
# ---------------------------------------------------------------------------


class _Stalled(Exception):
    """The deadline passed before a whole message arrived."""


class _TooLarge(Exception):
    """A message announced a size over the cap."""


def _read_exact(fd: int, n: int, deadline: float | None) -> bytes:
    chunks: list[bytes] = []
    got = 0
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
    (size,) = struct.unpack("!i", _read_exact(conn.fileno(), 4, deadline))
    if not 0 <= size <= cap:
        raise _TooLarge(f"a message of {size} bytes announced (the cap is {cap})")
    return _read_exact(conn.fileno(), size, deadline)


def _send_quietly(conn: Connection, payload: bytes) -> None:
    try:
        conn.send_bytes(payload)
    except (OSError, ValueError):
        pass


def _close_fd(fd: int | None) -> None:
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass


def _kill_group(process: subprocess.Popen | None) -> None:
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


def _die_with_harness(alive: Connection) -> None:
    try:
        alive.recv_bytes()
    except (EOFError, OSError):
        pass
    try:
        os.killpg(0, signal.SIGKILL)
    except OSError:
        os._exit(1)


# ---------------------------------------------------------------------------
# Child worker entry point (runs inside OS sandbox)
# ---------------------------------------------------------------------------


def _check_scalar(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"test_statistic returned non-numeric value on {label}: {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"test_statistic returned non-finite value on {label}: {value!r}")
    return out


def _execute_stat_in_worker(
    stat_path: Path,
    human_df: pd.DataFrame,
    replicate_dfs: list[pd.DataFrame],
    boot_indices: list[np.ndarray],
) -> dict[str, Any]:
    description = ""
    direction = ""
    try:
        spec = importlib.util.spec_from_file_location("_critic_stat", stat_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"could not create import spec for {stat_path.name}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        raw_desc = getattr(module, "DESCRIPTION", None)
        if not isinstance(raw_desc, str) or not raw_desc.strip():
            raise ValueError("statistic module must define a non-empty string DESCRIPTION")
        description = _clip(raw_desc.strip())

        raw_dir = getattr(module, "DIRECTION", "")
        if raw_dir is None:
            raw_dir = ""
        if not isinstance(raw_dir, str):
            raise ValueError("DIRECTION must be a string when defined")
        direction = _clip(raw_dir.strip())

        fn = getattr(module, "test_statistic", None)
        if not callable(fn):
            raise ValueError("statistic module must define callable test_statistic(df)")

        human_val = _check_scalar(fn(human_df.copy(deep=True)), "human data")
        rep_vals = [
            _check_scalar(fn(rep_df.copy(deep=True)), f"replicate {i}")
            for i, rep_df in enumerate(replicate_dfs)
        ]
        boot_vals = [
            _check_scalar(fn(human_df.iloc[idx].reset_index(drop=True)), f"bootstrap {i}")
            for i, idx in enumerate(boot_indices)
        ]
        return {
            "status": "ok",
            "description": description,
            "direction": direction,
            "human_value": human_val,
            "replicate_values": rep_vals,
            "boot_values": boot_vals,
        }
    except BaseException as exc:  # noqa: BLE001  (untrusted statistic code may raise anything)
        return {
            "status": "error",
            "description": description,
            "direction": direction,
            "error": _clip(f"{type(exc).__name__}: {exc}"),
        }


def _worker_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stat-file", required=True)
    parser.add_argument("--job-fd", type=int, required=True)
    parser.add_argument("--reply-fd", type=int, required=True)
    parser.add_argument("--alive-fd", type=int, required=True)
    args = parser.parse_args(argv)

    stat_path = Path(args.stat_file)
    job_conn = Connection(args.job_fd, writable=False)
    reply_conn = Connection(args.reply_fd, readable=False)
    alive_conn = Connection(args.alive_fd, writable=False)

    try:
        os.setsid()
        threading.Thread(target=_die_with_harness, args=(alive_conn,), daemon=True).start()
        os.chdir(stat_path.parent)
        human_df, replicate_dfs, boot_indices = pickle.loads(job_conn.recv_bytes())  # noqa: S301
        job_conn.close()
    except BaseException as exc:  # noqa: BLE001
        try:
            reply_conn.send_bytes(
                json.dumps({"handshake": "failed", "detail": _clip(f"{type(exc).__name__}: {exc}")}).encode("utf-8")
            )
        except OSError:
            pass
        return 1

    reply_conn.send_bytes(json.dumps({"handshake": "ready"}).encode("utf-8"))
    # Untrusted statistic code runs from here on.
    result = _execute_stat_in_worker(stat_path, human_df, replicate_dfs, boot_indices)
    payload = json.dumps(result, allow_nan=False).encode("utf-8")
    reply_conn.send_bytes(payload)
    reply_conn.close()
    return 0


# ---------------------------------------------------------------------------
# Harness-side isolated runner & evaluator
# ---------------------------------------------------------------------------


def _decode_worker_reply(
    payload: bytes,
    *,
    n_replicates: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    """Validate the worker's JSON reply strictly (never unpickled)."""
    try:
        msg = json.loads(payload)
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        return {"status": "error", "description": "", "direction": "", "error": f"invalid worker JSON: {type(exc).__name__}"}
    if not isinstance(msg, dict):
        return {"status": "error", "description": "", "direction": "", "error": "critic worker returned non-object JSON"}
    status = msg.get("status")
    if status == "error":
        err = msg.get("error")
        desc = msg.get("description", "")
        direction = msg.get("direction", "")
        if not isinstance(err, str) or not err.strip():
            err = "statistic failed with an unspecified error"
        return {
            "status": "error",
            "description": _clip(desc) if isinstance(desc, str) else "",
            "direction": _clip(direction) if isinstance(direction, str) else "",
            "error": _clip(err),
        }
    expected_keys = {"status", "description", "direction", "human_value", "replicate_values", "boot_values"}
    if status != "ok" or set(msg) != expected_keys:
        return {"status": "error", "description": "", "direction": "", "error": "critic worker returned an invalid result shape"}
    desc = msg["description"]
    direction = msg["direction"]
    human_val = msg["human_value"]
    rep_vals = msg["replicate_values"]
    boot_vals = msg["boot_values"]
    if (
        not isinstance(desc, str)
        or not desc.strip()
        or not isinstance(direction, str)
        or not _is_finite_real(human_val)
        or not isinstance(rep_vals, list)
        or len(rep_vals) != n_replicates
        or not all(_is_finite_real(v) for v in rep_vals)
        or not isinstance(boot_vals, list)
        or len(boot_vals) != n_bootstrap
        or not all(_is_finite_real(v) for v in boot_vals)
    ):
        return {"status": "error", "description": "", "direction": "", "error": "critic worker returned malformed numeric values"}
    return {
        "status": "ok",
        "description": _clip(desc.strip()),
        "direction": _clip(direction.strip()),
        "human_value": float(human_val),
        "replicate_values": [float(v) for v in rep_vals],
        "boot_values": [float(v) for v in boot_vals],
    }


def _run_stat_worker(
    filename: str,
    raw_bytes: bytes,
    job_payload: bytes,
    *,
    n_replicates: int,
    n_bootstrap: int,
    per_stat_timeout_s: float,
    sandbox: bool,
    blocked_paths: Sequence[Path],
) -> dict[str, Any]:
    """Run one ``stat_*.py`` file in a fresh sandboxed subprocess with a hard timeout."""
    workdir = Path(tempfile.mkdtemp(prefix="aph-critic-"))
    stat_path = workdir / filename
    stat_path.write_bytes(raw_bytes)

    job_r, job_w = os.pipe()
    reply_r, reply_w = os.pipe()
    alive_r, alive_w = os.pipe()

    raw_cmd = [
        sys.executable,
        "-m",
        "auto_psych_harness.critic.evaluator",
        "--stat-file",
        str(stat_path),
        "--job-fd",
        str(job_r),
        "--reply-fd",
        str(reply_w),
        "--alive-fd",
        str(alive_r),
    ]

    stderr_file = tempfile.TemporaryFile()
    process: subprocess.Popen | None = None
    job_sender: Connection | None = None
    receiver: Connection | None = None
    alive_sender: Connection | None = None
    child_fds_open = True

    try:
        if sandbox:
            argv, child_env = wrap_worker_command(
                raw_cmd,
                workdir=workdir,
                blocked_paths=blocked_paths,
                readable_paths=(),
                env=os.environ,
            )
        else:
            argv = raw_cmd
            child_env = worker_environment(os.environ)
            child_env["HOME"] = str(workdir)
            child_env["TMPDIR"] = str(workdir)

        start_deadline = time.monotonic() + START_TIMEOUT_S
        try:
            process = subprocess.Popen(
                list(argv),
                env=child_env,
                cwd=str(workdir),
                pass_fds=(job_r, reply_w, alive_r),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
            )
        except BaseException as exc:  # noqa: BLE001
            raise InfrastructureError(f"could not start critic worker for {filename}: {exc}") from exc

        for fd in (job_r, reply_w, alive_r):
            _close_fd(fd)
        child_fds_open = False

        job_sender = Connection(job_w, readable=False)
        receiver = Connection(reply_r, writable=False)
        alive_sender = Connection(alive_w, readable=False)

        threading.Thread(target=_send_quietly, args=(job_sender, job_payload), daemon=True).start()

        try:
            hello = json.loads(_recv(receiver, start_deadline, cap=2**18))
        except (EOFError, ValueError, _Stalled, _TooLarge):
            hello = None
        if not isinstance(hello, dict) or hello.get("handshake") != "ready":
            stderr_file.seek(0)
            stderr_tail = stderr_file.read(4096).decode("utf-8", errors="replace").strip()
            detail = hello.get("detail") if isinstance(hello, dict) else (stderr_tail or "no handshake")
            raise InfrastructureError(f"critic worker for {filename} failed before loading statistic: {detail}")

        deadline = time.monotonic() + per_stat_timeout_s
        reply_cap = REPLY_BASE_BYTES + BYTES_PER_NUMBER * (1 + n_replicates + n_bootstrap)
        try:
            payload = _recv(receiver, deadline, cap=reply_cap)
        except _Stalled:
            return {
                "status": "error",
                "description": "",
                "direction": "",
                "error": f"statistic exceeded time limit of {per_stat_timeout_s:g} s",
            }
        except _TooLarge as exc:
            return {
                "status": "error",
                "description": "",
                "direction": "",
                "error": f"critic worker reply exceeded size cap: {exc}",
            }
        except EOFError:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            return {
                "status": "error",
                "description": "",
                "direction": "",
                "error": f"statistic worker died unexpectedly (exit code {process.returncode})",
            }
        return _decode_worker_reply(payload, n_replicates=n_replicates, n_bootstrap=n_bootstrap)
    finally:
        if child_fds_open:
            for fd in (job_r, reply_w, alive_r):
                _close_fd(fd)
        for conn, raw_fd in ((job_sender, job_w), (receiver, reply_r), (alive_sender, alive_w)):
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            else:
                _close_fd(raw_fd)
        _kill_group(process)
        if process is not None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        stderr_file.close()
        shutil.rmtree(workdir, ignore_errors=True)


def evaluate_statistics(
    stat_dir: Path,
    human_df: pd.DataFrame,
    replicate_dfs: Sequence[pd.DataFrame],
    *,
    group_column: str,
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
    per_stat_timeout_s: float = DEFAULT_PER_STAT_TIMEOUT_S,
    sandbox: bool = True,
    blocked_paths: Sequence[Path] = (),
    max_stats: int = MAX_STATS,
) -> CriticReport:
    """Evaluate all ``stat_*.py`` files in ``stat_dir`` inside isolated OS-sandboxed workers.

    Raises ``ContractViolation`` for what the critic agent wrote: ``stat_dir`` is not a
    directory, or a statistic file is unreadable (``read_model_bytes``). Raises ``ValueError``
    for the caller's arguments (parameters, ``human_df``) and for more than ``max_stats``
    files (which a caller should count first, as the loop does), and ``InfrastructureError``
    if a worker fails before loading its statistic."""
    n_replicates = len(replicate_dfs)
    validate_critic_params(n_replicates=n_replicates, alpha=alpha, n_bootstrap=n_bootstrap)
    if not _is_finite_real(per_stat_timeout_s) or float(per_stat_timeout_s) <= 0.0:
        raise ValueError(f"per_stat_timeout_s must be > 0, got {per_stat_timeout_s!r}")
    if isinstance(max_stats, bool) or not isinstance(max_stats, int) or max_stats < 1:
        raise ValueError(f"max_stats must be a positive integer, got {max_stats!r}")
    if group_column not in human_df.columns:
        raise ValueError(f"group_column {group_column!r} not in human_df columns")
    if len(human_df) == 0:
        raise ValueError("human_df must be non-empty")
    if human_df[group_column].isna().any():
        raise ValueError(f"human_df[{group_column!r}] contains missing values")

    stat_sources = _read_stat_sources(stat_dir)
    if len(stat_sources) > max_stats:
        raise ValueError(
            f"found {len(stat_sources)} statistic files in {stat_dir}, exceeding max_stats={max_stats}"
        )
    source_hashes = {name: digest for name, _, digest in stat_sources}
    if not stat_sources:
        return CriticReport(
            results=(),
            source_hashes=source_hashes,
            n_replicates=n_replicates,
            n_bootstrap=n_bootstrap,
            alpha=float(alpha),
        )

    boot_indices = group_bootstrap_indices(
        human_df[group_column].astype(str).tolist(),
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    try:
        job_payload = pickle.dumps(
            (human_df, list(replicate_dfs), boot_indices),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    except Exception as exc:  # noqa: BLE001
        raise InfrastructureError(f"could not serialize critic data for worker: {type(exc).__name__}: {exc}") from exc

    raw_scored: list[dict[str, Any]] = []
    p_values: list[float | None] = []
    for filename, raw_bytes, _ in stat_sources:
        stem = Path(filename).stem
        reply = _run_stat_worker(
            filename,
            raw_bytes,
            job_payload,
            n_replicates=n_replicates,
            n_bootstrap=n_bootstrap,
            per_stat_timeout_s=float(per_stat_timeout_s),
            sandbox=sandbox,
            blocked_paths=blocked_paths,
        )
        if reply["status"] != "ok":
            raw_scored.append(
                {
                    "name": stem,
                    "description": reply["description"],
                    "direction": reply["direction"],
                    "error": reply["error"],
                }
            )
            p_values.append(None)
            continue

        model_mean, model_sd, human_boot_sd, gap_human_sds, p_value = score_statistic(
            reply["human_value"],
            reply["replicate_values"],
            reply["boot_values"],
        )
        raw_scored.append(
            {
                "name": stem,
                "description": reply["description"],
                "direction": reply["direction"],
                "human_value": reply["human_value"],
                "model_mean": model_mean,
                "model_sd": model_sd,
                "human_boot_sd": human_boot_sd,
                "gap_human_sds": gap_human_sds,
                "p_value": p_value,
                "error": "",
            }
        )
        p_values.append(p_value)

    q_values, significant_flags = benjamini_hochberg(p_values, alpha=float(alpha))
    results: list[StatisticResult] = []
    for entry, q_val, sig in zip(raw_scored, q_values, significant_flags, strict=True):
        if entry["error"]:
            results.append(
                StatisticResult(
                    name=entry["name"],
                    description=entry["description"],
                    direction=entry["direction"],
                    error=entry["error"],
                )
            )
        else:
            results.append(
                StatisticResult(
                    name=entry["name"],
                    description=entry["description"],
                    direction=entry["direction"],
                    human_value=entry["human_value"],
                    model_mean=entry["model_mean"],
                    model_sd=entry["model_sd"],
                    human_boot_sd=entry["human_boot_sd"],
                    gap_human_sds=entry["gap_human_sds"],
                    p_value=entry["p_value"],
                    q_value=q_val,
                    significant=sig,
                    error="",
                )
            )

    return CriticReport(
        results=tuple(results),
        source_hashes=source_hashes,
        n_replicates=n_replicates,
        n_bootstrap=n_bootstrap,
        alpha=float(alpha),
    )


# ---------------------------------------------------------------------------
# Rendering & workspace preparation
# ---------------------------------------------------------------------------


def _fmt_gap(gap: float | None) -> str:
    if gap is None:
        return "n/a"
    if math.isinf(gap):
        return "+inf" if gap > 0 else "-inf"
    return f"{gap:+.2f}"


def _fmt_num(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.4g}"


def render_critiques_md(report: CriticReport) -> str:
    """Render a Markdown critique report ranked by ``abs(gap_human_sds)`` descending."""
    computed = [r for r in report.results if not r.error]
    failed = [r for r in report.results if r.error]
    n_sig = sum(1 for r in computed if r.significant)

    computed.sort(
        key=lambda r: (
            -(abs(r.gap_human_sds) if r.gap_human_sds is not None else -1.0),
            r.name,
        )
    )

    lines = [
        "# Posterior Predictive Critiques",
        "",
        (
            f"Evaluated {len(computed)} statistic(s) ({n_sig} significant at BH q <= {report.alpha:g}; "
            f"{len(failed)} failed) across {report.n_replicates} model replicates and "
            f"{report.n_bootstrap} group-clustered human bootstraps. "
            "Ranked by `|gap_human_sds|` descending."
        ),
        "",
    ]

    if computed:
        lines.extend(
            [
                "| statistic | human | model mean ± SD | gap (human SDs) | p | q | sig | description |",
                "|---|---:|---:|---:|---:|---:|:---:|---|",
            ]
        )
        for r in computed:
            desc = r.description.replace("|", "\\|")
            if r.direction:
                desc = f"{desc} *(direction: {r.direction.replace('|', '\\|')})*"
            model_str = f"{_fmt_num(r.model_mean)} ± {_fmt_num(r.model_sd)}"
            sig_str = "yes" if r.significant else "no"
            lines.append(
                f"| `{r.name}` | {_fmt_num(r.human_value)} | {model_str} "
                f"| {_fmt_gap(r.gap_human_sds)} | {_fmt_num(r.p_value)} "
                f"| {_fmt_num(r.q_value)} | {sig_str} | {desc} |"
            )
    else:
        lines.append("No statistics computed successfully.")

    if failed:
        lines.extend(["", "## Failed statistics", ""])
        for r in sorted(failed, key=lambda item: item.name):
            lines.append(f"- `{r.name}`: {r.error}")

    return "\n".join(lines) + "\n"


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    partial.write_bytes(data)
    os.replace(partial, path)


def _table_schema(df: pd.DataFrame) -> dict[str, dict[str, str | None]]:
    """Each column's pandas dtype and, when every non-null value is a NumPy array, the arrays'
    dtype (``None`` otherwise), for ``load_table.py``."""
    schema: dict[str, dict[str, str | None]] = {}
    for column in df.columns:
        values = [v for v in df[column] if v is not None]
        arrays = bool(values) and all(isinstance(v, np.ndarray) for v in values)
        schema[str(column)] = {"dtype": str(df[column].dtype), "array": str(values[0].dtype) if arrays else None}
    return schema


def prepare_critic_workspace(
    workspace: Path,
    *,
    visible_df: pd.DataFrame,
    replicate_dfs: Sequence[pd.DataFrame],
    previous_stat_dir: Path | None = None,
    previous_report: CriticReport | None = None,
    max_stats: int = MAX_STATS,
) -> Path:
    """Stage visible human data, incumbent replicates, carried-over valid
    ``stat_*.py`` files, and versioned ``previous_results.json`` in ``workspace``, with
    ``load_table.py`` and ``data/schema.json`` (the visible and replicate tables' column
    dtypes and array dtypes), so that ``load_table`` gives the tables statistics are scored on."""
    ws = Path(workspace)
    ws.mkdir(parents=True, exist_ok=True)

    write_table(ws / "data" / "visible.jsonl", visible_df)
    schema = {"visible": _table_schema(visible_df),
              "replicates": _table_schema(replicate_dfs[0]) if replicate_dfs else {}}
    write_json(ws / "data" / "schema.json", schema)
    _write_bytes_atomic(ws / "load_table.py", Path(__file__).with_name("load_table.py").read_bytes())

    def _stage_replicates(staging: Path) -> None:
        width = max(4, len(str(max(len(replicate_dfs) - 1, 0))))
        for i, rep_df in enumerate(replicate_dfs):
            write_table(staging / f"rep_{i:0{width}d}.jsonl", rep_df)

    build_dir_atomic(ws / "data" / "replicates", _stage_replicates)

    if previous_stat_dir is not None:
        prev_dir = Path(previous_stat_dir)
        failed_names = (
            {r.name for r in previous_report.results if r.error}
            if previous_report is not None
            else set()
        )
        carried = 0
        for path in sorted(prev_dir.glob("stat_*.py"), key=lambda p: p.name):
            if carried >= max_stats:
                break
            if path.stem in failed_names:
                continue
            try:
                raw = read_model_bytes(path)
            except ContractViolation:
                continue
            try:
                ast.parse(raw)
            except Exception:  # noqa: BLE001
                continue
            _write_bytes_atomic(ws / path.name, raw)
            carried += 1

    if previous_report is not None:
        write_json(ws / "previous_results.json", previous_report.to_record())

    return ws


if __name__ == "__main__":
    sys.exit(_worker_cli())
