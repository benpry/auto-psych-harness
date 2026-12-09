import subprocess
import sys
from pathlib import Path

import yaml
from pyprojroot import here

from auto_psych_harness.cli import main

TOY = here("examples/toy_binary")
CLI = Path(sys.executable).parent / "auto-psych-harness"


def toy_config(tmp_path):
    raw = yaml.safe_load((TOY / "config.yaml").read_text())
    raw["run_dir"] = str(tmp_path / "run")
    raw["task"] = str(TOY / "task.py")
    raw["agent"]["options"]["proposals"] = {k: str(TOY / v) for k, v in raw["agent"]["options"]["proposals"].items()}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_run_command_runs_the_loop(tmp_path):
    config = toy_config(tmp_path)
    result = subprocess.run([CLI, "run", "--config", config], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "round_001__slot_0" in result.stdout
    assert (tmp_path / "run/final/lockbox.json").exists()


def test_check_model_passes_a_good_model_and_fails_a_broken_one(tmp_path, capsys):
    main(["run", "--config", str(toy_config(tmp_path))])
    capsys.readouterr()
    good = tmp_path / "run/rounds/round_001/slot_0/workspace"
    assert main(["check-model", "--workspace", str(good)]) == 0
    assert "passed" in capsys.readouterr().out
    broken = tmp_path / "run/rounds/round_001/slot_2/workspace"
    assert main(["check-model", "--workspace", str(broken)]) == 1
    assert "KeyError" in capsys.readouterr().out


def test_check_model_fails_a_model_file_that_is_not_utf8(tmp_path, capsys):
    from conftest import NOT_UTF8

    main(["run", "--config", str(toy_config(tmp_path))])
    capsys.readouterr()
    workspace = tmp_path / "run/rounds/round_001/slot_0/workspace"
    (workspace / "model.py").write_bytes(NOT_UTF8)
    assert main(["check-model", "--workspace", str(workspace)]) == 1
    assert "UTF-8" in capsys.readouterr().out
