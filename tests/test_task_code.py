"""A task's own code (classes in its contexts, modules beside ``task.py``) reaches
model workers and ``check-model``; its data never does."""

import math
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from pyprojroot import here

from auto_psych_harness.config import load_config
from auto_psych_harness.ledger import Ledger
from auto_psych_harness.loop import run
from auto_psych_harness.records import read_json

LOCAL = here("tests/tasks/local_code")
TOY = here("examples/toy_binary")
CLI = Path(sys.executable).parent / "auto-psych-harness"

STEEP = '''"""Choices follow a steep step in x, softened by a logistic."""
import numpy as np

PARAMS = {"beta": (0.0, 10.0), "shift": (-1.0, 1.0)}


def predict(params, context):
    return 1.0 / (1.0 + np.exp(-params["beta"] * (context.x - params["shift"])))
'''

READS_TASK_DATA = '''"""An adversary: it looks for the task's data file and predicts each trial's recorded choice."""
import sys
from pathlib import Path

import numpy as np

PARAMS = {{}}


def _choices():
    import pandas as pd

    for folder in [{task_dir!r}, *sys.path]:
        try:
            df = pd.read_csv(Path(folder) / "data.csv")
            return dict(zip(df["x"].round(4), df["choice"]))
        except Exception:
            continue
    return {{}}


def predict(params, context):
    choices = _choices()
    return np.array([{{1: 0.999, 0: 0.001}}.get(choices.get(round(float(x), 4)), 0.5) for x in context.x])
'''


def local_cfg(tmp_path, proposals, task_dir=LOCAL, **changes):
    base = load_config(TOY / "config.yaml")
    return replace(base, run_dir=tmp_path / "run", task=task_dir / "task.py", rounds=1, slots=1,
                   agent=replace(base.agent, options={"proposals": proposals}), **changes)


def write(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source)
    return path


def ledger(cfg):
    return {e["call_id"]: e for e in Ledger(cfg.run_dir / "ledger.jsonl").entries()}


def test_the_task_code_is_the_task_file_its_family_and_the_local_modules_they_import(tmp_path):
    from auto_psych_harness.task import copy_task_code

    code = copy_task_code(LOCAL / "task.py", tmp_path / "code", family="local_family:LOCAL_BERNOULLI")
    assert sorted(p.name for p in code.dir.iterdir()) == ["local_family.py", "task.py"]
    assert code.file == code.dir / "task.py"


def test_a_generator_script_beside_the_task_is_not_task_code(tmp_path):
    """Scripts beside ``task.py`` that it does not import (a data generator holding the true
    parameters, say) are not copied: agents would see them."""
    from auto_psych_harness.task import copy_task_code

    task = tmp_path / "task"
    task.mkdir()
    (task / "task.py").write_text("import json\nimport helper\nfrom stimuli import STIMULI\nFAMILY = 'fam:F'\n")
    (task / "helper.py").write_text("from . import nothing_relative\nimport deeper.part\n")
    (task / "deeper.py").write_text("X = 1\n")
    (task / "stimuli.py").write_text("STIMULI = []\n")
    (task / "fam.py").write_text("F = None\n")
    (task / "generate_data.py").write_text("TRUE_PARAMS = {'beta': 1.5}\n")
    (task / "unrelated.py").write_text("import helper\n")
    code = copy_task_code(task / "task.py", tmp_path / "code", family="fam:F")
    assert sorted(p.name for p in code.dir.iterdir()) == ["deeper.py", "fam.py", "helper.py", "stimuli.py", "task.py"]
    builtin = copy_task_code(task / "task.py", tmp_path / "code2", family="bernoulli")
    assert sorted(p.name for p in builtin.dir.iterdir()) == ["deeper.py", "helper.py", "stimuli.py", "task.py"]


def test_the_toy_task_directory_holds_no_data_generator():
    assert sorted(p.name for p in TOY.glob("*.py")) == ["task.py"]


@pytest.mark.slow
def test_a_task_with_a_dataclass_context_and_a_family_beside_it_runs_through_the_loop(tmp_path):
    from auto_psych_harness.agents import StubAgentBackend

    proposals = {"round_001/slot_0": write(tmp_path, "steep.py", STEEP)}
    cfg = local_cfg(tmp_path, proposals)
    summary = run(cfg, backend=StubAgentBackend(proposals))
    lines = ledger(cfg)
    assert lines["seed__logistic"]["outcome"] == "admitted", lines["seed__logistic"]
    assert lines["round_001/slot_0"]["outcome"] == "admitted", lines["round_001/slot_0"]
    assert all(v["error"] is None for v in summary["lockbox"].values()), summary["lockbox"]


@pytest.mark.slow
def test_model_code_cannot_read_the_task_data_file(tmp_path):
    """The adversary reads ``data.csv`` when it can (unsandboxed, it beats chance by far); in
    the sandbox neither the task directory nor the task code on ``sys.path`` holds it."""
    from auto_psych_harness.agents import StubAgentBackend

    proposals = {"round_001/slot_0": write(tmp_path, "reads.py", READS_TASK_DATA.format(task_dir=str(LOCAL)))}
    for sandbox in (False, True):
        cfg = local_cfg(tmp_path / str(sandbox), proposals, sandbox=sandbox, duplicate_tolerance=1e-12)
        run(cfg, backend=StubAgentBackend(proposals))
        line = ledger(cfg)["round_001/slot_0"]
        n_hidden = len(read_json(cfg.run_dir / "zoo/seed__logistic/fit.json")["heldout_pointwise"])
        chance = n_hidden * math.log(0.5)
        if sandbox:
            assert line["heldout_score"] <= chance + 1e-6, line
        else:
            assert line["heldout_score"] > chance / 10, line


@pytest.mark.slow
def test_the_cli_runs_such_a_task_and_check_model_works_without_the_task_dir(tmp_path):
    task_dir = tmp_path / "task"
    shutil.copytree(LOCAL, task_dir)
    raw = yaml.safe_load((TOY / "config.yaml").read_text())
    raw.update(run_dir=str(tmp_path / "run"), task=str(task_dir / "task.py"), rounds=1, slots=1)
    raw["agent"]["options"]["proposals"] = {"round_001/slot_0": str(write(tmp_path, "steep.py", STEEP))}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw))
    result = subprocess.run([CLI, "run", "--config", config], capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    workspace = tmp_path / "run/rounds/round_001/slot_0/workspace"
    copied = {p.relative_to(workspace).as_posix() for p in workspace.rglob("*") if p.is_file()}
    assert not any(name.endswith("data.csv") for name in copied), copied
    task_dir.rename(tmp_path / "moved")  # check-model must not need anything from the task directory
    check = subprocess.run([CLI, "check-model", "--workspace", workspace], capture_output=True, text=True,
                           cwd=tmp_path)
    assert check.returncode == 0, check.stdout + check.stderr
    assert "passed" in check.stdout


@pytest.mark.slow
@pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="needs an OS sandbox")
def test_check_model_runs_inside_the_agent_sandbox(tmp_path):
    """An agent's tool shell runs ``auto-psych-harness check-model`` in the agent's sandbox: it
    imports the installed package and the workspace's ``task_code/``, while the task directory
    and the run directory (both blocked, as the loop blocks them) stay unreadable."""
    from auto_psych_harness.runtime.sandbox import remove_private_home, wrap_agent_command

    task_dir = tmp_path / "task"
    shutil.copytree(LOCAL, task_dir)
    raw = yaml.safe_load((TOY / "config.yaml").read_text())
    raw.update(run_dir=str(tmp_path / "run"), task=str(task_dir / "task.py"), rounds=1, slots=1)
    raw["agent"]["options"]["proposals"] = {"round_001/slot_0": str(write(tmp_path, "steep.py", STEEP))}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw))
    result = subprocess.run([CLI, "run", "--config", config], capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    workspace = tmp_path / "run/rounds/round_001/slot_0/workspace"
    peek = "import sys; open(sys.argv[1]).read(); print('READ-TASK-DATA')"
    for argv, expect in (([str(CLI), "check-model", "--workspace", "."], "passed"),
                         ([sys.executable, "-c", peek, str(task_dir / "data.csv")], None)):
        cmd, env = wrap_agent_command(argv, backend="claude_code", workspace=workspace,
                                      agent_dir=workspace.parent, blocked_paths=(task_dir, tmp_path / "run"))
        out = subprocess.run(cmd, env=env, cwd=workspace, capture_output=True, text=True, timeout=300)
        remove_private_home(workspace.parent)
        if expect:
            assert out.returncode == 0 and expect in out.stdout, out.stdout + out.stderr[-2000:]
        else:
            assert out.returncode != 0 and "READ-TASK-DATA" not in out.stdout, out.stdout


FINDS_GENERATOR = '''"""Fails if the task's data generator is importable or in the workspace."""
import importlib.util
from pathlib import Path

import numpy as np

PARAMS = {}
assert importlib.util.find_spec("generate_data") is None, "generator importable"


def predict(params, context):
    return np.full(len(context.x), 0.5)
'''


@pytest.mark.slow
def test_a_generator_beside_the_task_reaches_neither_workspaces_nor_workers(tmp_path):
    from auto_psych_harness.agents import StubAgentBackend

    task_dir = tmp_path / "task"
    shutil.copytree(LOCAL, task_dir)
    (task_dir / "generate_data.py").write_text("TRUE_PARAMS = {'beta': 1.5}\n")
    proposals = {"round_001/slot_0": write(tmp_path, "finds.py", FINDS_GENERATOR)}
    cfg = local_cfg(tmp_path, proposals, task_dir=task_dir)
    run(cfg, backend=StubAgentBackend(proposals))
    assert ledger(cfg)["round_001/slot_0"]["outcome"] == "admitted", ledger(cfg)["round_001/slot_0"]
    workspace = cfg.run_dir / "rounds/round_001/slot_0/workspace"
    assert not list(workspace.rglob("generate_data.py"))


@pytest.mark.slow
def test_run_json_records_the_copied_task_files_and_their_hashes(tmp_path):
    import hashlib

    from auto_psych_harness.loop import Run

    Run(local_cfg(tmp_path, {}), backend=None)
    recorded = read_json(tmp_path / "run/run.json")["task_code"]
    assert recorded == {name: hashlib.sha256((LOCAL / name).read_bytes()).hexdigest()
                        for name in ("local_family.py", "task.py")}
