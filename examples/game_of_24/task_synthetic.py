"""The Game of 24 on a small synthetic fixture (`synthetic/traces.jsonl`), for tests and tutorials.

The traces were simulated by `data_gen/generate_synthetic.py` from a seed model at known
parameters; everything else is `task.py`'s.
"""

from __future__ import annotations

from pathlib import Path

from g24_game import HERE, Game24Task


class SyntheticGame24Task(Game24Task):
    name = "game_of_24_synthetic"

    def data_path(self) -> Path:
        return HERE / "synthetic" / "traces.jsonl"


TASK = SyntheticGame24Task()
