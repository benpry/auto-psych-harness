"""A test task whose code is spread over files beside ``task.py``.

Its contexts are a dataclass defined here (so pickled contexts name this
module), and its family lives in ``local_family.py`` beside it, named
``local_family:LOCAL_BERNOULLI``. ``data.csv`` holds binary choices drawn
from a logistic function of ``x``; model code must never read it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Stimuli:
    """What a model reads about its trials: one feature per trial."""

    x: np.ndarray


class LocalCode:
    name = "local_code"
    group_column = "item"
    response_column = "choice"
    response_derived_columns = ()
    order_column = None
    family = "local_family:LOCAL_BERNOULLI"
    lenses = ()

    def load_data(self) -> pd.DataFrame:
        return pd.read_csv(HERE / "data.csv", dtype={"item": str})

    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> Stimuli:
        return Stimuli(x=rows["x"].to_numpy(float))

    def description(self) -> str:
        return "Each trial shows a stimulus with one feature, x; predict whether the participant says yes."

    def seed_models(self, contract: str) -> dict[str, Path]:
        folder = HERE / "seeds" / contract
        return {p.stem: p for p in sorted(folder.glob("*.py"))} if folder.is_dir() else {}

    def simulate(self, model, params, rng):
        raise NotImplementedError


TASK = LocalCode()
