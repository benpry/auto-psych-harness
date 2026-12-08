"""Decide whether an exception is the candidate model's fault.

An exception is the model's if it is a ``ModelFailure`` (a contract violation,
an untrusted fit) or if its traceback passes through the model file: an error
raised by the model's own code, or by a library the model called. Anything
else is the harness's or the environment's, and the caller re-raises it as an
infrastructure failure.
"""

from __future__ import annotations

import traceback
from pathlib import Path

from auto_psych_harness.errors import ModelFailure


def model_failure_reason(exc: BaseException, model_path: Path) -> str | None:
    """The rejection reason if ``exc`` is the model's failure, else ``None``."""
    if isinstance(exc, ModelFailure):
        return str(exc)
    model_path = str(Path(model_path).resolve())
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == model_path]
    if not frames:
        return None
    last = frames[-1]
    return f"{type(exc).__name__} raised in {Path(model_path).name}, line {last.lineno} ({last.line}): {exc}"
