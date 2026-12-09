"""A test task whose family the task brings itself (``stub_family:RAGGED``).

Each trial offers two to four options; people choose uniformly at random.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


class RaggedChoices:
    name = "ragged_choices"
    group_column = "item"
    response_column = "choice"
    response_derived_columns = ()
    order_column = None
    family = "stub_family:RAGGED"
    lenses = ()

    def load_data(self) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        k = rng.integers(2, 5, 30).repeat(8)
        return pd.DataFrame({"item": [f"item_{i:02d}" for i in range(30) for _ in range(8)],
                             "k": k, "choice": rng.integers(0, k)})

    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict:
        return {"k": rows["k"].to_numpy(int)}

    def description(self) -> str:
        return "Each trial offers k options; predict which one is chosen."

    def seed_models(self, contract: str) -> dict[str, Path]:
        folder = HERE / "seeds" / contract
        return {p.stem: p for p in sorted(folder.glob("*.py"))} if folder.is_dir() else {}

    def simulate(self, model, params, rng):
        raise NotImplementedError


TASK = RaggedChoices()
