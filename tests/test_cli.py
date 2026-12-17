import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pyprojroot import here

from auto_psych_harness.cli import main
from auto_psych_harness.ledger import Ledger

pytestmark = pytest.mark.slow  # runs the CLI and the loop in subprocesses

TOY = here("examples/toy_binary")
CLI = Path(sys.executable).parent / "auto-psych-harness"


def toy_config(tmp_path, proposals=None, *, sandbox=True):
    raw = yaml.safe_load((TOY / "config.yaml").read_text())
    raw["run_dir"] = str(tmp_path / "run")
    raw["task"] = str(TOY / "task.py")
    raw["sandbox"] = sandbox
    raw["agent"]["options"]["proposals"] = {k: str(TOY / v) for k, v in raw["agent"]["options"]["proposals"].items()}
    raw["agent"]["options"]["proposals"].update({k: str(v) for k, v in (proposals or {}).items()})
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


def test_a_model_that_kills_the_harness_is_rejected_when_the_run_resumes(tmp_path):
    config = toy_config(tmp_path, {"round_002/slot_0": here("tests/models/kills_harness.py")}, sandbox=False)
    # An unfinished evaluation is re-run once, so the model kills the harness twice; then the
    # stub's repair call leaves the same model in place, which kills it twice more.
    for attempt in range(4):
        killed = subprocess.run([CLI, "run", "--config", config], capture_output=True, text=True, timeout=300)
        assert killed.returncode == -signal.SIGKILL, (attempt, killed.stderr)
    last = subprocess.run([CLI, "run", "--config", config], capture_output=True, text=True, timeout=300)
    assert last.returncode == 0, last.stderr
    ledger = {e["call_id"]: e for e in Ledger(tmp_path / "run/ledger.jsonl").entries()}
    for call_id in ("round_002/slot_0", "round_002/slot_0/repair"):
        assert ledger[call_id]["outcome"] == "rejected" and ledger[call_id]["failure"] == "model"
        assert "did not finish" in ledger[call_id]["reason"]
        evaluation = json.loads((tmp_path / "run/rounds" / call_id / "evaluation.json").read_text())
        assert evaluation["attempts"] == 2
    assert (tmp_path / "run/final/lockbox.json").exists()


def test_check_model_gives_admissions_verdict_on_a_symbolic_link(tmp_path, capsys):
    main(["run", "--config", str(toy_config(tmp_path))])
    capsys.readouterr()
    workspace = tmp_path / "run/rounds/round_001/slot_0/workspace"
    real = tmp_path / "elsewhere.py"
    real.write_bytes((workspace / "model.py").read_bytes())
    (workspace / "model.py").unlink()
    (workspace / "model.py").symlink_to(real)
    assert main(["check-model", "--workspace", str(workspace)]) == 1
    assert "symbolic link" in capsys.readouterr().out


KILLS_HARNESS_AFTER_ADMISSION = '''"""Logistic in x; from its second job on (the lockbox), it kills the harness."""
import os, signal, subprocess, time
import numpy as np
PARAMS = {{}}
with open({counter!r}, "a") as f:
    f.write("x")
JOB = len(open({counter!r}).read())


def _ps(field, pid):
    return subprocess.run(["ps", "-o", f"{{field}}=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()


def predict(params, context):
    pid = os.getppid()
    for _ in range(3 if JOB > 1 else 0):
        if "bin/auto-psych-harness run" in _ps("command", pid):
            os.kill(pid, signal.SIGKILL)
            time.sleep(1000)
        pid = int(_ps("ppid", pid) or 1)
    return 1 / (1 + np.exp(-context["x"]))
'''


def test_a_zoo_model_that_kills_the_harness_during_the_lockbox_is_left_unscored(tmp_path):
    model = tmp_path / "late_killer.py"
    model.write_text(KILLS_HARNESS_AFTER_ADMISSION.format(counter=str(tmp_path / "jobs.txt")))
    config = toy_config(tmp_path, {"round_002/slot_0": model}, sandbox=False)
    for attempt in range(2):
        killed = subprocess.run([CLI, "run", "--config", config], capture_output=True, text=True, timeout=300)
        assert killed.returncode == -signal.SIGKILL, (attempt, killed.stderr)
    last = subprocess.run([CLI, "run", "--config", config], capture_output=True, text=True, timeout=300)
    assert last.returncode == 0, last.stderr
    scores = json.loads((tmp_path / "run/final/lockbox.json").read_text())["scores"]
    assert scores["round_002__slot_0"]["score"] is None
    assert "lockbox unscored (model failure)" in scores["round_002__slot_0"]["error"]
    assert all(v["score"] is not None for k, v in scores.items() if k != "round_002__slot_0")


def test_check_model_forwards_contract_options(tmp_path, monkeypatch, capsys):
    import pickle
    import shutil

    from auto_psych_harness import cli
    from auto_psych_harness.records import write_json
    from auto_psych_harness.task import copy_task_code, load_task, model_data

    task = load_task(TOY / "task.py")
    ws = tmp_path / "workspace"
    (ws / "data").mkdir(parents=True)
    copied = copy_task_code(TOY / "task.py", ws / "task_code", family=task.family)
    with (ws / "data/visible_model_data.pkl").open("wb") as handle:
        pickle.dump(model_data(task, task.load_data()), handle)
    shutil.copyfile(TOY / "proposals/true_model.py", ws / "model.py")
    write_json(ws / "workspace.json", {
        "contract": "predictive",
        "contract_options": {"alpha": 0.5},
        "family": task.family,
        "fitter": {"name": "mle", "n_starts": 2},
        "model_data": "data/visible_model_data.pkl",
        "task_module": copied.module,
        "task_file": f"task_code/{copied.file.name}",
    })

    seen = []
    real_get_contract = cli.get_contract

    def spy(name, **options):
        seen.append((name, options))
        return real_get_contract(name)

    monkeypatch.setattr(cli, "get_contract", spy)
    assert main(["check-model", "--workspace", str(ws)]) == 0
    assert "passed" in capsys.readouterr().out
    assert seen == [("predictive", {"alpha": 0.5})]


def test_check_command_validates_task_splits_sandbox_and_seeds_without_creating_run_dir(tmp_path, capsys):
    config = toy_config(tmp_path)
    run_dir = tmp_path / "run"
    assert not run_dir.exists()

    rc = main(["check", "--config", str(config)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "PASS" in out
    assert "seed__bias" in out or "bias" in out
    assert "seed__logistic_x" in out or "logistic_x" in out
    assert "sandbox" in out.lower()
    # Pre-flight check must NEVER create run_dir!
    assert not run_dir.exists()


def test_check_command_fails_on_bad_responses_or_broken_seed(tmp_path, capsys):
    bad_task = tmp_path / "bad_task.py"
    bad_task.write_text(f"""
import importlib.util
spec = importlib.util.spec_from_file_location("toy_base", {str(TOY / "task.py")!r})
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class BadResponses(base.ToyBinaryTask):
    def load_data(self):
        df = super().load_data()
        df.loc[0, "choice"] = 99
        return df


TASK = BadResponses()
""")
    raw = yaml.safe_load((TOY / "config.yaml").read_text())
    raw["run_dir"] = str(tmp_path / "never_created")
    raw["task"] = str(bad_task)
    raw["sandbox"] = False
    cfg_path = tmp_path / "bad_config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))

    rc = main(["check", "--config", str(cfg_path)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL" in out
    assert not (tmp_path / "never_created").exists()


def test_status_and_report_commands_read_run_dir_and_config_read_only(tmp_path, capsys):
    config = toy_config(tmp_path)
    run_dir = tmp_path / "run"

    # Before running, status and report fail cleanly without creating run_dir.
    assert main(["status", "--run-dir", str(run_dir)]) == 1
    capsys.readouterr()
    assert main(["report", "--config", str(config)]) == 1
    capsys.readouterr()
    assert not run_dir.exists()

    # Run the loop once.
    assert main(["run", "--config", str(config)]) == 0
    capsys.readouterr()

    files_before = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*"))

    # status via --run-dir
    assert main(["status", "--run-dir", str(run_dir)]) == 0
    status_out = capsys.readouterr().out
    assert "exploratory" in status_out
    assert "2/2" in status_out
    assert "round_001__slot_0" in status_out
    assert "lockbox" in status_out.lower() and "yes" in status_out.lower()
    assert "spend" in status_out.lower()

    # status via --config
    assert main(["status", "--config", str(config)]) == 0
    assert "round_001__slot_0" in capsys.readouterr().out

    # report via --run-dir
    assert main(["report", "--run-dir", str(run_dir)]) == 0
    report_out = capsys.readouterr().out
    assert "# " in report_out
    assert "exploratory" in report_out
    assert "round_001__slot_0" in report_out
    assert "n_params" in report_out
    assert "ast_nodes" in report_out
    assert "hand_set_numbers" in report_out
    assert "Lockbox" in report_out or "lockbox" in report_out
    assert "Rejection" in report_out or "rejection" in report_out
    assert "Spend" in report_out or "spend" in report_out

    # report via --config
    assert main(["report", "--config", str(config)]) == 0
    assert "round_001__slot_0" in capsys.readouterr().out

    # Both commands are strictly read-only.
    files_after = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*"))
    assert files_after == files_before



def test_status_and_report_default_the_selection_rule_for_runs_from_before_it_existed(tmp_path, capsys):
    from auto_psych_harness.records import write_json

    config = toy_config(tmp_path)
    run_dir = tmp_path / "run"
    assert main(["run", "--config", str(config)]) == 0
    manifest = json.loads((run_dir / "run.json").read_text())
    del manifest["config"]["selection_rule"], manifest["config"]["parsimony_k"]
    write_json(run_dir / "run.json", manifest)
    capsys.readouterr()

    assert main(["status", "--run-dir", str(run_dir)]) == 0
    assert "(best rule)" in capsys.readouterr().out
    assert main(["report", "--run-dir", str(run_dir)]) == 0
    assert "Leader (best rule)" in capsys.readouterr().out


def test_report_displays_penalized_score_when_configured(tmp_path, capsys):
    raw = yaml.safe_load((TOY / "config.yaml").read_text())
    raw["run_dir"] = str(tmp_path / "run")
    raw["task"] = str(TOY / "task.py")
    raw["rounds"] = 1
    raw["slots"] = 1
    raw["selection_rule"] = "penalized"
    raw["complexity_penalty"] = {"ast_weight": 0.5, "param_weight": 5.0}
    raw["agent"]["options"]["proposals"] = {k: str(TOY / v) for k, v in raw["agent"]["options"]["proposals"].items()}
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))

    assert main(["run", "--config", str(cfg_path)]) == 0
    capsys.readouterr()
    assert main(["report", "--config", str(cfg_path)]) == 0
    out = capsys.readouterr().out
    assert "penalized_score" in out
    assert "Leader (penalized rule): `seed__bias`" in out


def test_run_tty_confirmation_abort_proceed_and_yes_flag(tmp_path, monkeypatch, capsys):
    cfg_path = toy_config(tmp_path)
    run_dir = tmp_path / "run"

    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    # Declined with 'n': aborts before touching run_dir
    monkeypatch.setattr("builtins.input", lambda prompt="": (print(prompt, end="", flush=True), "n")[1])
    assert main(["run", "--config", str(cfg_path)]) == 1
    out = capsys.readouterr().out
    assert "toy_binary" in out or "task.py" in out
    assert "predictive" in out
    assert "mle" in out
    assert "stub" in out
    assert "Proceed? [y/N]" in out
    assert not run_dir.exists()

    # Accepted with 'y': runs the loop
    monkeypatch.setattr("builtins.input", lambda prompt="": (print(prompt, end="", flush=True), "y")[1])
    assert main(["run", "--config", str(cfg_path)]) == 0
    out_y = capsys.readouterr().out
    assert "Proceed? [y/N]" in out_y
    assert (run_dir / "final" / "lockbox.json").exists()

    # --yes skips prompt even when stdin and stdout are TTYs
    called = []
    monkeypatch.setattr("builtins.input", lambda prompt="": called.append(prompt) or "n")
    assert main(["run", "--config", str(cfg_path), "--yes"]) == 0
    out_yes = capsys.readouterr().out
    assert called == []
    assert "Proceed? [y/N]" not in out_yes


def test_print_run_summary_handles_unset_max_call_usd(tmp_path, capsys):
    from auto_psych_harness.cli import _print_run_summary
    from auto_psych_harness.config import AgentConfig, FitterConfig, RunConfig

    cfg = RunConfig(
        label="exploratory",
        run_dir=tmp_path / "run",
        task=tmp_path / "task.py",
        contract="predictive",
        fitter=FitterConfig(name="mle"),
        agent=AgentConfig(backend="stub"),
        rounds=1,
        slots=1,
        budget_usd=5.0,
        max_call_usd=None,
    )
    _print_run_summary(cfg)
    out = capsys.readouterr().out
    assert "$5 (max_call=unset)" in out


def test_print_run_summary_displays_roles_acceptance_and_complexity_penalty(tmp_path, capsys):
    from auto_psych_harness.cli import _print_run_summary
    from auto_psych_harness.config import AgentConfig, FitterConfig, RunConfig
    from auto_psych_harness.gates import AcceptanceConfig
    from auto_psych_harness.ranking import ComplexityPenaltyConfig
    from auto_psych_harness.roles import Role

    cfg = RunConfig(
        label="exploratory",
        run_dir=tmp_path / "run",
        task=tmp_path / "task.py",
        contract="predictive",
        fitter=FitterConfig(name="mle"),
        agent=AgentConfig(backend="stub"),
        rounds=1,
        slots=2,
        roles=(Role(name="explore", target_policy="lens"), Role(name="simplify", target_policy="best")),
        selection_rule="penalized",
        complexity_penalty=ComplexityPenaltyConfig(ast_weight=0.05, param_weight=1.5),
        acceptance=AcceptanceConfig(policy="beats_incumbent_or_simpler", max_gap_se=1.5, min_improvement_se=0.5),
    )
    _print_run_summary(cfg)
    out = capsys.readouterr().out
    assert "roles:     explore, simplify" in out
    assert "selection: penalized (ast_weight=0.05, param_weight=1.5)" in out
    assert "penalty:   ast_weight=0.05, param_weight=1.5" in out
    assert "acceptance: beats_incumbent_or_simpler (min_improvement_se=0.5, max_gap_se=1.5)" in out

    # Handles None optional fields defensively without crashing.
    none_cfg = RunConfig(
        label="exploratory",
        run_dir=tmp_path / "run",
        task=tmp_path / "task.py",
        contract="predictive",
        fitter=FitterConfig(name="mle"),
        agent=AgentConfig(backend="stub"),
        rounds=1,
        slots=1,
        parsimony_k=None,  # type: ignore[arg-type]
        complexity_penalty=None,  # type: ignore[arg-type]
        acceptance=None,  # type: ignore[arg-type]
        roles=None,
        critic=None,  # type: ignore[arg-type]
    )
    _print_run_summary(none_cfg)
    none_out = capsys.readouterr().out
    assert "roles:" not in none_out
    assert "acceptance:" not in none_out
    assert "penalty:" not in none_out
    assert "critic:    disabled" in none_out


def test_status_and_report_show_each_critic_round_and_a_critic_whose_statistics_all_failed(tmp_path, capsys):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "stat_boom.py").write_text("DESCRIPTION = 'd'\ndef test_statistic(df):\n    return 1 / 0\n")
    raw = yaml.safe_load((TOY / "config_critic.yaml").read_text())
    raw["run_dir"] = str(tmp_path / "run")
    raw["task"] = str(TOY / "task.py")
    proposals = {k: str(TOY / v) for k, v in raw["agent"]["options"]["proposals"].items()}
    proposals["round_002/critic"] = proposals["round_001/critic"]
    proposals["round_001/critic"] = str(broken)
    raw["agent"]["options"]["proposals"] = proposals
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    assert main(["run", "--config", str(cfg_path)]) == 0
    capsys.readouterr()

    assert main(["status", "--config", str(cfg_path)]) == 0
    assert "critic: 1 ok, 1 failed (round 001)" in capsys.readouterr().out
    assert main(["report", "--config", str(cfg_path)]) == 0
    out = capsys.readouterr().out
    section = out[out.index("## Critic"):]
    assert ("- Round 001 (`seed__bias`): failed: none of the critic's 1 statistics could be computed; "
            "stat_boom: ZeroDivisionError") in section
    assert "- Round 002 (`round_001__slot_0`): ok: 2 of 2 statistics computed, " in section


def test_status_and_report_say_nothing_of_a_critic_that_was_off(tmp_path, capsys):
    config = toy_config(tmp_path)
    assert main(["run", "--config", str(config)]) == 0
    capsys.readouterr()
    assert main(["status", "--config", str(config)]) == 0
    assert "critic" not in capsys.readouterr().out
    assert main(["report", "--config", str(config)]) == 0
    assert "## Critic" not in capsys.readouterr().out
