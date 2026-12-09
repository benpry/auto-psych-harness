"""On-disk records: versioned JSON, JSON Lines, and data tables, written atomically.

A resumed run decides what to redo from what is on disk, so a half-written
file must never look finished. Every write here builds the content beside its
destination and renames it into place (atomic within one filesystem). The
exception is appending a line to a JSON Lines file (the ledger): a killed run
can leave a torn final line, which readers drop with a warning and the next
append cuts.

Every JSON record carries ``schema_version``; reading a record of another
version raises rather than guessing. Data tables are JSON Lines, which keep
list-valued columns (a RefBank option set) and free text exactly.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import pandas as pd

SCHEMA_VERSION = 1

log = logging.getLogger(__name__)


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a uniquely named temporary sibling."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def build_dir_atomic(dest: Path, build: Callable[[Path], None]) -> None:
    """Make ``dest`` hold exactly what ``build`` writes into a fresh staging
    directory, renamed into place only when ``build`` returns."""
    dest = Path(dest)
    staging = dest.with_name(f".{dest.name}.partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    build(staging)
    shutil.rmtree(dest, ignore_errors=True)
    os.rename(staging, dest)


def _versioned(record: Mapping[str, Any]) -> dict:
    return {"schema_version": SCHEMA_VERSION, **record}


def _check_version(record: Any, source: Path) -> dict:
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{source}: expected a record with schema_version {SCHEMA_VERSION}, got "
            f"{record.get('schema_version') if isinstance(record, dict) else record!r}"
        )
    return record


def write_json(path: Path, record: Mapping[str, Any]) -> None:
    """Write one record (``schema_version`` added unless present) atomically."""
    write_text_atomic(path, json.dumps(_versioned(record), indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict:
    """Read one record, refusing a different ``schema_version``."""
    return _check_version(json.loads(Path(path).read_text(encoding="utf-8")), Path(path))


def _drop_torn_tail(path: Path) -> None:
    """Cut a final line that has no newline (a run killed mid-append), so the
    next append starts on a line of its own."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        log.warning("%s: dropping a torn final line (%d bytes)", path, len(data) - data.rfind(b"\n") - 1)
        with path.open("r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    """Append one versioned record as a single line, flushed to disk. A
    torn final line left by a killed run is cut first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _drop_torn_tail(path)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_versioned(record), ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Replace a JSON Lines file with ``records``, atomically."""
    write_text_atomic(path, "".join(json.dumps(_versioned(r), ensure_ascii=False) + "\n" for r in records))


def read_jsonl(path: Path) -> list[dict]:
    """Every record in a JSON Lines file (none if it does not exist).
    Appends are not atomic, so a run killed mid-append leaves a torn final
    line without a newline: it is dropped, with a warning. A line that does
    not parse anywhere else is corruption, and raises ``ValueError``."""
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.split("\n")
    records = []
    for i, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            if i == len(lines):  # the last segment: no newline after it
                log.warning("%s: dropping a torn final line (%d characters)", path, len(line))
                continue
            raise ValueError(f"{path}: line {i} is corrupt: {line[:80]!r}") from None
        records.append(_check_version(record, path))
    return records


def write_table(path: Path, df: pd.DataFrame) -> None:
    """Write a data table as JSON Lines, one trial per line, atomically."""
    write_text_atomic(path, df.to_json(orient="records", lines=True, force_ascii=False))


def read_table(path: Path) -> pd.DataFrame:
    """Read a table written by ``write_table``, with values exactly as stored
    (no date or dtype guessing)."""
    return pd.read_json(path, orient="records", lines=True, dtype=False)
