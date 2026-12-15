"""Tests for `auto-psych-harness init` (deterministic scaffold + agent-assisted onboarding)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from auto_psych_harness.agents import AgentCall, AgentOutcome, StubAgentBackend
from auto_psych_harness.cli import main
from auto_psych_harness.config import load_config
from auto_psych_harness.errors import InfrastructureError
from auto_psych_harness.task import load_task


def _make_binary_csv(path: Path, n_groups: int = 30, group_col: str = "subject_id", resp_col: str = "response") -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for g in range(n_groups):
        for t in range(3):
            x = float(rng.normal())
            y = int(rng.random() < 1.0 / (1.0 + np.exp(-x)))
            rows.append({group_col: f"subj_{g:02d}", "x": x, resp_col: y})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_init_deterministic_tabular_without_data_creates_clean_scaffold(tmp_path):
    from auto_psych_harness.init import init_task

    target = tmp_path / "my_study"
    init_task(target=target, sandbox=False)

    assert (target / "task.py").is_file()
    assert (target / "description.md").is_file()
    assert (target / "seeds" / "predictive" / "baseline.py").is_file()
    assert (target / "config.yaml").is_file()
    assert (target / ".gitignore").is_file()
    assert (target / "data").is_dir()

    task_src = (target / "task.py").read_text(encoding="utf-8")
    assert "TabularTask" in task_src
    cfg = load_config(target / "config.yaml")
    assert cfg.agent.backend == "stub"
    assert cfg.contract == "predictive"
    assert cfg.fitter.name == "mle"
    assert cfg.sandbox is False

    task = load_task(target / "task.py")
    assert task.name == "my_study"
    assert task.group_column == "subject_id"
    assert task.response_column == "response"
    assert task.family == "bernoulli"


def test_init_deterministic_non_tabular_creates_base_task_skeleton(tmp_path):
    from auto_psych_harness.init import init_task

    target = tmp_path / "custom_study"
    init_task(target=target, tabular=False, group_column="game_id", response_column="choice")

    task_src = (target / "task.py").read_text(encoding="utf-8")
    assert "BaseTask" in task_src
    assert "TabularTask" not in task_src
    task = load_task(target / "task.py")
    assert task.group_column == "game_id"
    assert task.response_column == "choice"
    with pytest.raises(NotImplementedError):
        task.load_data()


@pytest.mark.slow
def test_init_deterministic_tabular_with_data_passes_check(tmp_path, capsys):
    data_src = _make_binary_csv(tmp_path / "raw.csv", group_col="pid", resp_col="choice")
    target = tmp_path / "study_dir"

    rc = main([
        "init",
        "--target", str(target),
        "--name", "binary_study",
        "--data", str(data_src),
        "--group-column", "pid",
        "--response-column", "choice",
        "--family", "bernoulli",
        "--contract", "predictive",
        "--no-sandbox",
    ])
    assert rc == 0
    assert (target / "data" / "raw.csv").is_file()
    capsys.readouterr()

    check_rc = main(["check", "--config", str(target / "config.yaml")])
    out = capsys.readouterr().out
    assert check_rc == 0, out
    assert "PASS" in out
    assert "binary_study" in out


@pytest.mark.slow
@pytest.mark.parametrize("family, make_df", [
    ("poisson", lambda: pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(15) for _ in range(2)],
        "x": [float(j) for i in range(15) for j in range(2)],
        "response": [int((i + j) % 4) for i in range(15) for j in range(2)],
    })),
    ("negative_binomial", lambda: pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(15) for _ in range(2)],
        "x": [float(j) for i in range(15) for j in range(2)],
        "response": [int((i + j) % 5) for i in range(15) for j in range(2)],
    })),
    ("categorical_varying", lambda: pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(15) for _ in range(2)],
        "option_sizes": [3 for _ in range(30)],
        "response": [int(i % 3) for i in range(15) for _ in range(2)],
    })),
])
def test_init_deterministic_other_families_pass_check(tmp_path, capsys, family, make_df):
    data_file = tmp_path / "data.jsonl"
    make_df().to_json(data_file, orient="records", lines=True)
    target = tmp_path / f"task_{family}"

    rc = main([
        "init",
        "--target", str(target),
        "--data", str(data_file),
        "--family", family,
        "--no-sandbox",
    ])
    assert rc == 0
    capsys.readouterr()
    assert main(["check", "--config", str(target / "config.yaml")]) == 0, capsys.readouterr().out


class _RecordingBackend:
    name = "stub"

    def __init__(self, refined_task: Path | None = None) -> None:
        self.calls: list[AgentCall] = []
        self.refined_task = refined_task

    def run(self, call: AgentCall) -> AgentOutcome:
        self.calls.append(call)
        if self.refined_task is not None:
            (call.workspace / "task.py").write_text(self.refined_task.read_text(encoding="utf-8"), encoding="utf-8")
        return AgentOutcome(status="completed")


@pytest.mark.slow
def test_init_agent_assisted_with_stub_backend_runs_prompt_and_passes_check(tmp_path, capsys):
    from auto_psych_harness.init import init_task

    data_src = _make_binary_csv(tmp_path / "study.csv")
    target = tmp_path / "assisted"
    recorder = _RecordingBackend()

    init_task(
        target=target,
        data=data_src,
        agent="stub",
        model="stub-model",
        sandbox=False,
        backend=recorder,
    )

    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert call.call_id == "init"
    assert call.workspace == target.resolve()
    assert call.model == "stub-model"
    assert "study.csv" in call.prompt
    assert "auto-psych-harness check" in call.prompt

    capsys.readouterr()
    assert main(["check", "--config", str(target / "config.yaml")]) == 0, capsys.readouterr().out


def test_init_cli_agent_stub_runs_end_to_end(tmp_path):
    data_src = _make_binary_csv(tmp_path / "study.csv")
    target = tmp_path / "cli_stub_init"
    rc = main([
        "init",
        "--target", str(target),
        "--data", str(data_src),
        "--agent", "stub",
        "--no-sandbox",
    ])
    assert rc == 0
    assert (target / "task.py").is_file()


def test_init_enforces_subscription_only_and_pricing_policies(tmp_path, monkeypatch):
    from auto_psych_harness import init as init_mod

    target = tmp_path / "policy_test"
    # opencode refuses without allow_api_billing=True
    with pytest.raises(ValueError, match="opencode"):
        init_mod.init_task(target=target, agent="opencode", allow_api_billing=False, sandbox=False)

    # require_priced_model enforces pricing when budget_usd is passed
    with pytest.raises(ValueError, match="known price"):
        init_mod.init_task(
            target=target,
            agent="claude_code",
            model="unpriced-custom-model",
            budget_usd=5.0,
            max_call_usd=1.0,
            sandbox=False,
        )

    # Passes sandbox and allow_api_billing=False to real backend constructor
    captured = {}

    class _FakeCliBackend:
        name = "claude_code"

        def run(self, call: AgentCall) -> AgentOutcome:
            return AgentOutcome(status="completed")

    def fake_get_backend(name: str, **opts):
        captured["name"] = name
        captured["opts"] = opts
        return _FakeCliBackend()

    monkeypatch.setattr(init_mod, "get_backend", fake_get_backend)
    init_mod.init_task(
        target=target,
        agent="claude_code",
        model="claude-sonnet-5-5",
        allow_api_billing=False,
        sandbox=True,
    )
    assert captured["name"] == "claude_code"
    assert captured["opts"]["sandbox"] is True
    assert captured["opts"]["allow_api_billing"] is False

    # Failed agent outcome raises InfrastructureError
    class _FailingBackend:
        name = "claude_code"

        def run(self, call: AgentCall) -> AgentOutcome:
            return AgentOutcome(status="error", detail="cli crashed")

    with pytest.raises(InfrastructureError, match="cli crashed"):
        init_mod.init_task(target=tmp_path / "fail_test", agent="stub", backend=_FailingBackend())
