"""The ``Task`` protocol: what the harness needs to know about one modeled response.

A task is a Python file that defines ``TASK``, an object with

- ``name``, ``group_column`` (the unit for splits and clustered SEs),
  ``response_column`` and ``family`` (the response's ``ResponseFamily``);
- ``lenses``: optional exploration prompts for explore slots;
- ``load_data()``: the data table, one row per trial;
- ``context(rows)``: what models may read about those trials (never the
  response of a trial they predict);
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
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

from auto_psych_harness.data import ModelData


class Task(Protocol):
    name: str
    group_column: str
    response_column: str
    family: str
    lenses: Sequence[str]

    def load_data(self) -> pd.DataFrame: ...

    def context(self, rows: pd.DataFrame) -> Any: ...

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


def model_data(task: Task, rows: pd.DataFrame) -> ModelData:
    """The ``ModelData`` for some rows of ``task``'s table."""
    return ModelData(
        context=task.context(rows),
        y=rows[task.response_column].to_numpy(),
        groups=rows[task.group_column].astype(str).to_numpy(dtype=object),
    )
