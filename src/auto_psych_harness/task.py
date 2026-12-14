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
- ``load_data()``: the data table, one row per trial; every response must be
  valid for the family and its trial (the loop raises ``TaskError`` when the
  run opens otherwise), so drop trials not modeled (timed-out choices) here;
- ``prepare_visible(visible_rows: pd.DataFrame) -> None`` (optional): called
  by ``Run._open()`` with a copy of the visible split's rows right after
  splitting and before building any ``model_data`` or ``reveal_steps`` contexts,
  for tasks that derive population-level context statistics from visible trials
  only;
- ``context(rows, history)``: what models may read about ``rows`` (given
  without their responses or response-derived columns). ``history`` holds rows with responses; a
  trial's context may use those of its own group that come before it by
  ``order_column`` (a game's history), never the trial's own response or a
  later one;
- ``description()``: markdown describing the task as participants saw it;
- ``seed_models(contract)``: literature models written for that contract;
- ``simulate(model, params, rng)``: the real design with responses drawn
  from ``model`` at ``params``.

**Task code and task data.** The harness loads the task file under a module
name of its own (``task_module_name``) and puts its directory on
``sys.path``, so modules beside it (a family named ``module:attr``, helpers)
import by name. Model workers and agents never see the task directory,
which holds the data. They get a copy of its code instead: the task file, a
family module beside it, and the modules beside it that these import
(``copy_task_code``), which ``load_pickle`` uses to unpickle contexts holding
objects of classes the task defines. Agents can read that copy, so keep data,
the true model and its parameters out of it (a data generator belongs outside
the task directory), and do not read data when the task file is imported.

See ``docs/design.md``.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import pickle
import shutil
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


def task_module_name(path: Path) -> str:
    """The module name a task file is loaded under, here and wherever its code is copied."""
    return f"apharness_task_{hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:16]}"


def _on_path(folder: Path) -> None:
    if str(folder) not in sys.path:
        sys.path.append(str(folder))


def _exec_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_task(path: Path) -> Task:
    """Execute a task file and return its ``TASK``. Its directory goes on
    ``sys.path`` (at the end), so modules beside it import by name."""
    path = Path(path).resolve()
    _on_path(path.parent)
    module = _exec_module(task_module_name(path), path)
    if not hasattr(module, "TASK"):
        raise ValueError(f"{path} must define TASK")
    return module.TASK


@dataclass(frozen=True)
class TaskCode:
    """A copy of a task's code and no data: ``file`` is the copy of the task
    file, beside copies of the task-local modules it needs
    (:func:`copy_task_code`), and ``module`` the name the harness loaded the
    task file under."""

    module: str
    file: Path

    @property
    def dir(self) -> Path:
        return self.file.parent


def _imported_names(path: Path) -> set[str]:
    """Top-level names of the absolute imports in ``path`` (``import a.b`` -> ``a``)."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def copy_task_code(task_path: Path, dest: Path, family: str | None = None) -> TaskCode:
    """Copy the task's code into ``dest``: the task file, the family's module
    when ``family`` (``module:attr``) names a module beside it, and every module
    beside it that these import with an ``import`` statement, transitively.

    Nothing else in the task directory is copied (no data, no subdirectories,
    no scripts the task does not import, such as a data generator). Whatever
    is copied is visible to agents and models, so task code must not encode
    the data or the true model. Modules imported only dynamically
    (``importlib``) are not found."""
    task_path = Path(task_path).resolve()
    folder = task_path.parent
    dest.mkdir(parents=True, exist_ok=True)
    pending = [task_path]
    if family and ":" in family:
        pending.append(folder / f"{family.split(':')[0]}.py")
    copied: set[Path] = set()
    while pending:
        source = pending.pop()
        if source in copied or not source.is_file():
            continue
        copied.add(source)
        shutil.copyfile(source, dest / source.name)
        pending += [folder / f"{name}.py" for name in _imported_names(source)]
    return TaskCode(task_module_name(task_path), dest / task_path.name)


class _TaskUnpickler(pickle.Unpickler):
    def __init__(self, file: Any, code: TaskCode) -> None:
        super().__init__(file)
        self.code = code

    def find_class(self, module: str, name: str) -> Any:
        if module == self.code.module and module not in sys.modules:
            _exec_module(module, self.code.file)
        return super().find_class(module, name)


def load_pickle(data: bytes, code: TaskCode | None) -> Any:
    """Unpickle what the harness pickled from task-built data, outside the
    harness process (a model worker, ``check-model``). With ``code``, its
    directory goes on ``sys.path`` and the task file is loaded under its
    module name the first time the data name a class from it."""
    if code is None:
        return pickle.loads(data)
    _on_path(code.dir)
    return _TaskUnpickler(io.BytesIO(data), code).load()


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
