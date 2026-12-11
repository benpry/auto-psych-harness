"""The Game-of-24 task class shared by `task.py` (the real data) and `task_synthetic.py` (the
synthetic fixture). See `task.py` for the task."""


from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from g24_sequence import make_context, read_traces, trace_rows
import g24_library  # noqa: F401  (copied as task code: models import it)
import g24_vectorized  # noqa: F401  (copied as task code: models import it)

HERE = Path(__file__).resolve().parent
DATA_ENV = "GAME24_TRACES"


class Game24Task:
    name = "game_of_24"
    group_column = "problem"
    response_column = "response"
    response_derived_columns = ("action", "n_steps")
    order_column = "t"
    family = "sequential_step"
    lenses = (  # think-aloud's explore lenses (src/cog_models/disco_loop/agents.py, LENSES)
        "A mechanism from a genuinely different cognitive process family than anything in the zoo — one "
        "the current models cannot express, not a variant of them.",
        "A mechanism whose predicted traces would disagree most sharply with the incumbent on a class of "
        "problems — say in the docstring which property of the numbers defines the class.",
        "A mechanism built around information the current models ignore: properties of the numbers, "
        "operator preferences, subgoal structure, recency or memory of visited states.",
        "A process-level account — a memory limit, attention window, encoding cost, or sequential-updating "
        "process — rather than another variation on search order.",
        "A normative account (e.g. best-first search under the true task objective) with exactly one "
        "principled distortion: a bias, a resource limit, or a mis-weighting.",
        "A different heuristic: a new account of how people judge which state or operation looks promising, "
        "not a re-weighting of the existing heuristic's components. Say what feature of the numbers it reads "
        "(e.g. whether 24 is reachable in one operation, whether a factor of 24 is present, how many numbers "
        "remain) and why people would use it.",
    )

    def data_path(self) -> Path:
        return Path(os.environ.get(DATA_ENV) or HERE / "data" / "traces.jsonl")

    def load_data(self) -> pd.DataFrame:
        path = self.data_path()
        if not path.exists():
            raise FileNotFoundError(f"no Game-of-24 traces at {path}: set ${DATA_ENV} (see the example's README)")
        return trace_rows(read_traces(path))

    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict:
        return make_context(rows, history)

    def description(self) -> str:
        return (HERE / "description.md").read_text(encoding="utf-8")

    def seed_models(self, contract: str) -> dict[str, Path]:
        folder = HERE / "seeds" / contract
        return {p.stem: p for p in sorted(folder.glob("*.py"))} if folder.is_dir() else {}

    def simulate(self, model, params, rng: np.random.Generator) -> pd.DataFrame:
        raise NotImplementedError("simulate traces with data_gen/generate_synthetic.py")

