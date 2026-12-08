"""The hypothesis ledger: one JSON line per seed or candidate attempt.

Each line records the round, the call (slot and attempt), the role and lens,
the hypothesis (the model's docstring, in full), the outcome (``admitted`` or
``rejected``), the reason, and the zoo entry if admitted. Lines are appended
the moment the outcome is known, so a crashed run leaves its record. The
ledger is append-only, except that the lines of an unfinished round are
dropped when that round is redone (``drop_from_round``).
"""

from __future__ import annotations

from pathlib import Path

from auto_psych_harness.records import append_jsonl, read_jsonl, write_jsonl


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, record: dict) -> None:
        append_jsonl(self.path, record)

    def entries(self) -> list[dict]:
        return read_jsonl(self.path)

    def drop_from_round(self, round_index: int) -> None:
        write_jsonl(self.path, [e for e in self.entries() if e["round"] < round_index])
