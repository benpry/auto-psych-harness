"""The ``Task`` protocol: what the harness needs to know about one modeled response.

A task is a Python file that defines ``TASK``, an object with

- ``name``, ``group_column`` (the unit for splits and clustered SEs),
  ``response_column`` and ``family`` (the response's ``ResponseFamily``);
- ``order_column``: the order of trials within a group, or ``None`` if the
  trials of a group do not depend on each other; trials that tie (several
  listeners on one trial) are revealed together;
- ``response_derived_columns`` (optional): columns computed from the
  response (RefBank's ``choice_id``, ``correct``). They are dropped from the
  trials being described, like the response, and kept in history;
- ``lenses``: optional exploration prompts for explore slots;
- ``load_data()``: the data table, one row per trial;
- ``context(rows, history)``: what models may read about ``rows`` (given
  without their responses or response-derived columns). ``history`` holds rows with responses; a
  trial's context may use those of its own group that come before it by
  ``order_column`` (a game's history), never the trial's own response or a
  later one;
- ``description()``: markdown describing the task as participants saw it;
- ``seed_models(contract)``: literature models written for that contract;
- ``simulate(model, params, rng)``: the real design with responses drawn
  from ``model`` at ``params``.

See ``docs/design.md``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

from auto_psych_harness.data import ModelData


class Task(Protocol):
    name: str
    group_column: str
    response_column: str
    response_derived_columns: Sequence[str]   # optional; dropped like the response
    order_column: str | None
    family: str
    lenses: Sequence[str]

    def load_data(self) -> pd.DataFrame: ...

    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> Any: ...

    def description(self) -> str: ...

    def seed_models(self, contract: str) -> dict[str, Path]: ...

    def simulate(self, model: Any, params: Mapping[str, float], rng: np.random.Generator) -> pd.DataFrame: ...


def load_task(path: Path) -> Task:
    """Execute a task file and return its ``TASK``."""
    path = Path(path).resolve()
    name = f"apharness_task_{hashlib.sha256(str(path).encode()).hexdigest()[:16]}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "TASK"):
        raise ValueError(f"{path} must define TASK")
    return module.TASK


@dataclass(frozen=True)
class Step:
    """One step of revealing a held-out split: the context of each group's
    trial at this position, and where those trials sit in the split."""

    context: Any
    n: int
    index: np.ndarray


def reveal_steps(task: Task, rows: pd.DataFrame) -> list[Step]:
    """A held-out split's trials in causal order. Step t holds every group's
    t-th position (by ``order_column``; tied trials share a step); its
    context is built by the task, without responses or response-derived
    columns, with the full rows of steps before t as history, so it can
    hold no response of step t or later. A task without an order column has one step. The
    model worker predicts the steps one at a time (``worker.py``), so there
    are as many round trips as the most trials any group has."""
    rows = rows.reset_index(drop=True)
    order = getattr(task, "order_column", None)
    if order is None or rows.empty:
        step = np.zeros(len(rows), dtype=int)
    else:  # dense: trials at the same position of a group are one step
        step = rows.groupby(task.group_column, sort=False)[order].rank(method="dense").to_numpy(int) - 1
    steps = []
    for t in range(int(step.max()) + 1 if len(rows) else 0):
        index = np.flatnonzero(step == t)
        current = _without_responses(task, rows.iloc[index]).reset_index(drop=True)
        history = rows[step < t].reset_index(drop=True)
        steps.append(Step(task.context(current, history), len(index), index))
    return steps


def _without_responses(task: Task, rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` without the response and the columns derived from it."""
    hidden = [task.response_column, *getattr(task, "response_derived_columns", ())]
    return rows.drop(columns=[c for c in hidden if c in rows.columns])


def model_data(task: Task, rows: pd.DataFrame) -> ModelData:
    """The ``ModelData`` for some rows of ``task``'s table, all at once: each
    trial's context may use the earlier trials of its group among ``rows``.
    Used for visible data; held-out data reach models only through
    ``reveal_steps``."""
    return ModelData(
        context=task.context(_without_responses(task, rows), rows),
        y=rows[task.response_column].to_numpy(),
        groups=rows[task.group_column].astype(str).to_numpy(dtype=object),
    )
