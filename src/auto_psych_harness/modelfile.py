"""Read an agent-written model file in the harness process, once and safely.

The harness never trusts what sits at a workspace's model path: it may be a
directory, a FIFO, a symbolic link (to ``/dev/zero``, say), unreadable, huge,
or Python deep enough to overflow the parser. ``read_model_file`` accepts only
a regular file (not a link) of at most ``MAX_MODEL_BYTES``, reads its bytes
once without blocking, and parses them for the docstring. Every problem is a
``ContractViolation``: the model's failure, never the harness's. The same
bytes then go to the worker and into the zoo, so what is evaluated is what is
stored.
"""

from __future__ import annotations

import ast
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from auto_psych_harness.errors import ContractViolation

MAX_MODEL_BYTES = 2**20


@dataclass(frozen=True)
class ModelFile:
    name: str
    source: bytes
    docstring: str


def read_model_bytes(path: Path) -> bytes:
    """The bytes of the regular file at ``path`` (see the module docstring)."""
    name = path.name
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        raise ContractViolation(f"the agent wrote no {name}") from None
    except OSError as exc:
        raise ContractViolation(f"{name} cannot be examined: {exc.strerror}") from None
    if stat.S_ISLNK(info.st_mode):
        raise ContractViolation(f"{name} is a symbolic link; write a regular file")
    if not stat.S_ISREG(info.st_mode):
        raise ContractViolation(f"{name} is not a regular file")
    if info.st_size > MAX_MODEL_BYTES:
        raise ContractViolation(f"{name} is larger than {MAX_MODEL_BYTES} bytes")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ContractViolation(f"{name} cannot be read: {exc.strerror}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):  # replaced since the lstat
            raise ContractViolation(f"{name} is not a regular file")
        chunks, size = [], 0
        while size <= MAX_MODEL_BYTES:
            chunk = os.read(fd, MAX_MODEL_BYTES + 1 - size)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
    except OSError as exc:
        raise ContractViolation(f"{name} cannot be read: {exc.strerror}") from None
    finally:
        os.close(fd)
    if size > MAX_MODEL_BYTES:
        raise ContractViolation(f"{name} is larger than {MAX_MODEL_BYTES} bytes")
    return b"".join(chunks)


def read_model_file(path: Path) -> ModelFile:
    """The model file at ``path`` (see the module docstring). A syntax error
    leaves the docstring empty; the worker reports it in detail."""
    path = Path(path)
    source = read_model_bytes(path)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ModelFile(path.name, source, "")
    except Exception as exc:  # noqa: BLE001  (RecursionError, MemoryError, ...)
        raise ContractViolation(f"{path.name} could not be parsed ({type(exc).__name__})") from None
    return ModelFile(path.name, source, ast.get_docstring(tree) or "")
