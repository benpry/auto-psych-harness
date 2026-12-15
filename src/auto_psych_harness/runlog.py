"""Human-readable, append-only run log (``<run_dir>/run.log``).

Writes single-line ISO-8601 UTC timestamped progress entries protected by a
``threading.Lock`` so ``parallel_slots`` threads never interleave writes.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path


class RunLog:
    """Thread-safe append-only logger writing UTC ISO-8601 lines to ``path``."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def log(self, message: str) -> None:
        """Append one timestamped line to the log file."""
        clean = " ".join(message.splitlines()).strip()
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"{ts} {clean}\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
