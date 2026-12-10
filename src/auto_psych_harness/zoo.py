"""The zoo: every admitted model, one directory per entry.

An entry holds ``model.py``, ``fit.json`` and ``origin.json`` (round, slot,
role, hypothesis). Entries are built in a hidden staging directory and
renamed into place, so a visible entry is always complete. The zoo is
append-only, except that the entries of an unfinished round are dropped when
that round is redone (``drop_from_round``).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from auto_psych_harness.complexity import CodeComplexity, try_measure_complexity
from auto_psych_harness.fitting import FitResult
from auto_psych_harness.records import build_dir_atomic, read_json, write_json


@dataclass(frozen=True)
class ZooEntry:
    entry_id: str
    dir: Path

    @property
    def model_path(self) -> Path:
        return self.dir / "model.py"

    def fit(self) -> FitResult:
        return FitResult.from_record(read_json(self.dir / "fit.json"))

    def origin(self) -> dict:
        return read_json(self.dir / "origin.json")


class Zoo:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def record(self, entry_id: str, source: bytes, fit: FitResult, origin: dict) -> ZooEntry:
        """Add an entry whose ``model.py`` holds ``source`` (the bytes that were evaluated)."""

        def build(staging: Path) -> None:
            (staging / "model.py").write_bytes(source)
            write_json(staging / "fit.json", fit.to_record())
            write_json(staging / "origin.json", {"entry_id": entry_id, **origin})

        self.root.mkdir(parents=True, exist_ok=True)
        build_dir_atomic(self.root / entry_id, build)
        return self.get(entry_id)

    def get(self, entry_id: str) -> ZooEntry:
        entry = ZooEntry(entry_id, self.root / entry_id)
        for name in ("model.py", "fit.json", "origin.json"):
            if not (entry.dir / name).exists():
                raise FileNotFoundError(f"zoo entry {entry_id!r} is missing {name}")
        return entry

    def entries(self) -> list[ZooEntry]:
        if not self.root.exists():
            return []
        return [self.get(p.name) for p in sorted(self.root.iterdir()) if p.is_dir() and not p.name.startswith(".")]

    def fits(self) -> dict[str, FitResult]:
        return {e.entry_id: e.fit() for e in self.entries()}

    def complexities(self) -> dict[str, CodeComplexity]:
        """Each entry's active-code complexity: as recorded in its ``origin.json``
        at admission, or measured from its ``model.py`` if none was recorded. An entry
        whose complexity is unknown (``try_measure_complexity``) is left out."""
        out: dict[str, CodeComplexity] = {}
        for entry in self.entries():
            rec = entry.origin().get("complexity")
            if isinstance(rec, dict):
                out[entry.entry_id] = CodeComplexity.from_record(rec)
            elif (cx := try_measure_complexity(entry.model_path.read_bytes())) is not None:
                out[entry.entry_id] = cx
        return out

    def drop_from_round(self, round_index: int) -> None:
        """Remove entries admitted in ``round_index`` or later (an unfinished round being redone)."""
        for entry in self.entries():
            if entry.origin()["round"] >= round_index:
                shutil.rmtree(entry.dir)
