"""Posterior predictive replicates of the visible data, for the critic.

The harness never runs model code: a model worker predicts the visible trials
at the incumbent's stored draws (its fit to the visible data), and this module
turns those predictions into simulated datasets with the family's ``sample``.
Nothing here reads held-out data.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from auto_psych_harness.families import nuisance


def replicate_responses(family: Any, predictions: np.ndarray, sizes: np.ndarray,
                        draws: Mapping[str, Sequence[float]], *, n_replicates: int, seed: int) -> np.ndarray:
    """``n_replicates`` simulated response vectors, one row each. Replicate j
    samples every trial from draw ``j mod S``'s prediction (``predictions`` has
    one row per draw), with that draw's nuisance values, from one generator
    seeded by ``seed``. Each trial is sampled at its observed context, so for a
    task whose contexts hold earlier responses the replicates condition on the
    human history rather than simulating it."""
    rng = np.random.default_rng(seed)
    n_draws = len(predictions)
    rows = []
    for j in range(n_replicates):
        s = j % n_draws
        params = {name: float(values[s]) for name, values in draws.items()}
        rows.append(family.sample(predictions[s], sizes, rng, nuisance(family, params)))
    return np.stack(rows)


def critic_frames(task: Any, visible_rows: pd.DataFrame,
                  replicates: np.ndarray) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """The human table and one table per replicate, as statistics read them:
    the visible rows without the task's ``response_derived_columns`` (a
    replicate could not keep them consistent), and in each replicate the
    simulated responses in the response column."""
    derived = [c for c in getattr(task, "response_derived_columns", ()) if c in visible_rows.columns]
    human = visible_rows.drop(columns=derived).reset_index(drop=True)
    frames = []
    for y in replicates:
        frame = human.copy()
        frame[task.response_column] = y
        frames.append(frame)
    return human, frames
