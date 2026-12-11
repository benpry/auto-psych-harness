"""The number game (Tenenbaum 2000) on the Bigelow & Piantadosi (2016) dataset.

A participant sees one to four example numbers between 1 and 100, produced by a
hidden program, and answers yes (1) or no (0): would the program also produce
the target? The example set is the grouping unit, so splits hold out whole sets.

The data are not in this repository. ``load_data`` reads the dataset's
``numbergame_data.csv`` (raw columns ``set``, ``id``, ``rating``, ``target``,
``trial``) from the path in the ``NUMBER_GAME_DATA`` environment variable, else
from ``data/numbergame_data.csv`` beside this file, which git ignores. A
synthetic file in the same format is in ``synthetic/``; see ``README.md``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_ENV = "NUMBER_GAME_DATA"


class NumberGameTask:
    name = "number_game"
    group_column = "number_set"
    response_column = "rating"
    order_column = None
    response_derived_columns = ()
    family = "bernoulli"
    # auto-psych's lenses for the number game (src/tasks/number_game.py), with its
    # PyMC hooks (compute_features, prepare_observed) replaced by the context.
    lenses = (
        "Propose a mechanism from a genuinely different psychological process "
        "family than anything in the current set — one the current models cannot "
        "express, not a variant of them.",
        "Propose a single mechanism whose predictions would disagree most sharply "
        "with the current best model somewhere in the (set, target) space — and say "
        "in your hypothesis where that disagreement lives.",
        "Build a mechanism around information the current models ignore. Derive "
        "the exact statistic your hypothesis needs from the context's `number_set` "
        "and `target` (the examples' order, spacing, digits, magnitude, how many "
        "there are).",
        "Propose a process-level account — a memory limit, attention to some "
        "examples over others, a cost of considering more complex concepts, or a "
        "sequential update as the examples are read — rather than another "
        "summary of the stimulus.",
        "Take a normative account (e.g. Bayesian inference over candidate "
        "concepts) and add exactly one principled distortion: a bias, a resource "
        "limit, or a mis-weighting.",
        "Propose something simpler or higher-variance than anything in the set — "
        "if it is wrong, the model comparison will say so loudly, and that is "
        "informative.",
        "Propose a mechanism in which the order of the examples matters: the first "
        "or the last example is weighted more, or each new example revises a "
        "running guess about the concept.",
        "Propose a mechanism built on similarity: the target is judged by how close "
        "it is to the examples on some explicit metric (numerical distance, shared "
        "digits, parity, magnitude band), with the metric and its gradient stated "
        "as the single mechanism.",
        "Propose a mechanism at the level of the decision rule rather than the "
        "inference: a lapse rate, a bias toward answering yes or no, a threshold on "
        "how sure one must be, or probability matching — with the inference itself "
        "kept as simple as the simplest current model.",
        "Propose a change to the space of concepts people consider: concepts the "
        "current models lack (arithmetic progressions, digit sums, near-misses of a "
        "rule, unions or exceptions), stated explicitly with how likely each is a "
        "priori.",
        "Propose an exemplar or prototype account: people compare the target to "
        "stored examples or prototypes of number concepts rather than inferring a "
        "concept — define the stored items and the comparison explicitly, as the "
        "single mechanism.",
    )

    def data_path(self) -> Path:
        """``$NUMBER_GAME_DATA`` if set (relative paths against the working directory), else
        ``data/numbergame_data.csv`` beside this file."""
        return Path(os.environ[DATA_ENV]) if os.environ.get(DATA_ENV) else HERE / "data" / "numbergame_data.csv"

    def load_data(self) -> pd.DataFrame:
        """One row per answer: ``number_set`` ("16,8": the examples in the order shown),
        ``target``, ``participant_id``, ``trial_index`` and ``rating``."""
        path = self.data_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"no number game data at {path}. Put the Bigelow & Piantadosi (2016) dataset's "
                f"numbergame_data.csv there, or set {DATA_ENV} to its path (examples/number_game/README.md)"
            )
        raw = pd.read_csv(path, usecols=["set", "id", "rating", "target", "trial"])
        return pd.DataFrame({
            "number_set": raw["set"].map(lambda s: ",".join(str(int(x)) for x in str(s).split("_"))),
            "target": raw["target"].astype(int),
            "participant_id": raw["id"].astype(int),
            "trial_index": raw["trial"].astype(int),
            "rating": raw["rating"].astype(int),
        })

    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict[str, np.ndarray]:
        """Each trial's example set and target; trials do not depend on each other, so
        ``history`` is unused."""
        return {"number_set": rows["number_set"].to_numpy(dtype=object), "target": rows["target"].to_numpy(int)}

    def description(self) -> str:
        return (HERE / "description.md").read_text(encoding="utf-8")

    def seed_models(self, contract: str) -> dict[str, Path]:
        folder = HERE / "seeds" / contract
        return {p.stem: p for p in sorted(folder.glob("*.py"))} if folder.is_dir() else {}

    def simulate(self, model, params, rng: np.random.Generator) -> pd.DataFrame:
        design = self.load_data()
        design[self.response_column] = model.sample(params, self.context(design, design), len(design), rng)
        return design


TASK = NumberGameTask()
