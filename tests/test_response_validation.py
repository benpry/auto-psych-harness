"""Responses that are not valid for their family and context stop a run before any agent
runs, with a task error that counts them and shows examples."""

import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pyprojroot import here

from auto_psych_harness.config import load_config
from auto_psych_harness.families import get_family
from auto_psych_harness.loop import run

TOY = here("examples/toy_binary")


@pytest.mark.parametrize("name, y, sizes, valid", [
    ("bernoulli", [0, 1, 2, np.nan, 0.5, -1], [1] * 6, [True, True, False, False, False, False]),
    ("categorical_varying", [0, 2, 3, -1, np.nan, 1.5], [3] * 6, [True, True, False, False, False, False]),
    ("sequential_action", [0, 1, 2], [2, 2, 3], [True, True, True]),
    ("poisson", [0, 7, -1, 2.5, np.nan], [1] * 5, [True, True, False, False, False]),
    ("negative_binomial", [0, 7, -1, 2.5, np.inf], [1] * 5, [True, True, False, False, False]),
])
def test_each_family_says_which_responses_it_can_score(name, y, sizes, valid):
    got = get_family(name).valid_responses(np.asarray(y, dtype=float), np.asarray(sizes))
    assert got.tolist() == valid


def test_a_choice_outside_the_option_set_is_a_task_error_before_any_agent_runs(tmp_path):
    from auto_psych_harness.errors import TaskError

    task_dir = tmp_path / "task"
    task_dir.mkdir()
    shutil.copy(TOY / "task.py", task_dir / "task.py")
    data = pd.read_csv(TOY / "data.csv", dtype={"stimulus": str})
    data["choice"] = data["choice"].astype(object)
    data.loc[[3, 500, 998], "choice"] = ["timed_out", 2, ""]
    data.to_csv(task_dir / "data.csv", index=False)
    calls = []

    class Backend:
        name = "recording"

        def run(self, call):
            calls.append(call)

    cfg = replace(load_config(TOY / "config.yaml"), run_dir=tmp_path / "run", task=task_dir / "task.py")
    with pytest.raises(TaskError) as raised:
        run(cfg, backend=Backend())
    message = str(raised.value)
    assert "3 of 1000" in message and "choice" in message and "bernoulli" in message
    assert "timed_out" in message and "stim_" in message
    assert calls == [] and not (cfg.run_dir / "ledger.jsonl").exists()
