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

    def __init__(self, extra_desc: str | None = None) -> None:
        self.calls: list[AgentCall] = []
        self.extra_desc = extra_desc

    def run(self, call: AgentCall) -> AgentOutcome:
        self.calls.append(call)
        if self.extra_desc is not None:
            (call.workspace / "description.md").write_text(self.extra_desc, encoding="utf-8")
        return AgentOutcome(status="completed")


@pytest.mark.slow
def test_init_agent_assisted_with_stub_backend_runs_prompt_and_passes_check(tmp_path, capsys):
    from auto_psych_harness.init import init_task

    data_src = _make_binary_csv(tmp_path / "study.csv")
    target = tmp_path / "assisted"
    recorder = _RecordingBackend(extra_desc="# Refined by agent\n")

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
    assert call.workspace != target.resolve()
    assert call.workspace.parent != target.resolve().parent
    assert call.model == "stub-model"
    assert "study.csv" in call.prompt
    assert "do not run" in call.prompt and "inside the sandbox" in call.prompt
    assert "load_task" in call.prompt
    assert (target / "description.md").read_text(encoding="utf-8") == "# Refined by agent\n"

    capsys.readouterr()
    assert main(["check", "--config", str(target / "config.yaml")]) == 0, capsys.readouterr().out


@pytest.mark.slow
def test_init_cli_agent_runs_in_staging_workspace_without_polluting_target_parent(tmp_path, monkeypatch):
    import stat
    import sys
    from auto_psych_harness import init as init_mod
    from auto_psych_harness.runtime.cli_agents import ClaudeCodeBackend

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_claude = bin_dir / "claude"
    fake_claude.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib\n"
        "pathlib.Path('description.md').write_text('# Agent edited\\n', encoding='utf-8')\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False}))\n",
        encoding="utf-8",
    )
    fake_claude.chmod(fake_claude.stat().st_mode | stat.S_IXUSR)

    parent_dir = tmp_path / "projects"
    parent_dir.mkdir()
    target = parent_dir / "my_task"
    data_src = _make_binary_csv(tmp_path / "study.csv")

    monkeypatch.setattr(
        init_mod,
        "get_backend",
        lambda name, **opts: ClaudeCodeBackend(binary=str(fake_claude), sandbox=False),
    )
    init_mod.init_task(
        target=target,
        data=data_src,
        agent="claude_code",
        model="claude-sonnet-5-5",
        allow_agent_network_on_macos=True,
        sandbox=False,
    )

    assert (target / "description.md").read_text(encoding="utf-8") == "# Agent edited\n"
    assert sorted(p.name for p in parent_dir.iterdir()) == ["my_task"]
    assert not (parent_dir / "agent.jsonl").exists()
    assert not (parent_dir / ".home").exists()
    assert not (parent_dir / "scratch").exists()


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


def test_init_enforces_subscription_only_pricing_and_macos_network_policies(tmp_path, monkeypatch):
    from auto_psych_harness import init as init_mod

    target = tmp_path / "policy_test"
    # opencode refuses without allow_api_billing=True BEFORE creating target
    with pytest.raises(ValueError, match="opencode"):
        init_mod.init_task(target=target, agent="opencode", allow_api_billing=False, sandbox=False)
    assert not target.exists()

    # require_priced_model enforces pricing when budget_usd is passed BEFORE creating target
    with pytest.raises(ValueError, match="known price"):
        init_mod.init_task(
            target=target,
            agent="claude_code",
            model="unpriced-custom-model",
            budget_usd=5.0,
            max_call_usd=1.0,
            allow_agent_network_on_macos=True,
            sandbox=False,
        )
    assert not target.exists()

    # agent_network_policy refuses real agent on macOS without allow_agent_network_on_macos=True
    from auto_psych_harness.runtime.sandbox import agent_network_policy as real_net_policy

    monkeypatch.setattr(
        init_mod,
        "agent_network_policy",
        lambda backend, *, allow_agent_network_on_macos: real_net_policy(
            backend, allow_agent_network_on_macos=allow_agent_network_on_macos, platform="darwin"
        ),
    )
    with pytest.raises(ValueError, match="allow_agent_network_on_macos"):
        init_mod.init_task(
            target=target,
            agent="claude_code",
            model="claude-sonnet-5-5",
            allow_agent_network_on_macos=False,
            sandbox=True,
        )
    assert not target.exists()

    # Passes sandbox and allow_api_billing=False to real backend constructor when opted in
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
    with pytest.warns(UserWarning, match="macOS"):
        init_mod.init_task(
            target=target,
            agent="claude_code",
            model="claude-sonnet-5-5",
            allow_api_billing=False,
            allow_agent_network_on_macos=True,
            sandbox=True,
        )
    assert captured["name"] == "claude_code"
    assert captured["opts"]["sandbox"] is True
    assert captured["opts"]["allow_api_billing"] is False

    # Failed agent outcome raises InfrastructureError without writing target
    class _FailingBackend:
        name = "claude_code"

        def run(self, call: AgentCall) -> AgentOutcome:
            return AgentOutcome(status="error", detail="cli crashed")

    fail_target = tmp_path / "fail_test"
    with pytest.raises(InfrastructureError, match="cli crashed"):
        init_mod.init_task(
            target=fail_target,
            agent="stub",
            backend=_FailingBackend(),
        )
    assert not fail_target.exists()


def test_init_refuses_non_empty_target_invalid_agent_and_incompatible_contract_family(tmp_path):
    from auto_psych_harness.init import init_task

    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="not empty"):
        init_task(target=existing, sandbox=False)
    assert marker.read_text(encoding="utf-8") == "keep"
    assert not (existing / "task.py").exists()

    # --force allows overwriting existing non-empty directory
    rc = main(["init", "--target", str(existing), "--force", "--no-sandbox"])
    assert rc == 0
    assert (existing / "task.py").is_file()
    assert marker.read_text(encoding="utf-8") == "keep"

    # Invalid agent backend refused before writing anything
    bad_agent_target = tmp_path / "bad_agent"
    with pytest.raises(ValueError, match="unknown agent backend"):
        init_task(target=bad_agent_target, agent="nonexistent_agent", sandbox=False)
    assert not bad_agent_target.exists()

    # Incompatible (contract, family) pairs refused before writing anything
    for contract, family in (
        ("sequential_step", "bernoulli"),
        ("predictive", "torch_distribution"),
        ("predictive", "sequential_step"),
        ("torch_distribution", "sequential_step"),
        ("torch_distribution", "categorical_varying"),
        ("torch_distribution", "sequential_action"),
    ):
        bad_target = tmp_path / f"bad_{contract}_{family}"
        with pytest.raises(ValueError):
            init_task(target=bad_target, contract=contract, family=family, sandbox=False)
        assert not bad_target.exists()


@pytest.mark.parametrize(
    "family, expected_dist, y_vals",
    [
        ("bernoulli", "Categorical", [0, 1, 0, 1, 1, 0]),
        ("poisson", "Poisson", [0, 2, 1, 3, 0, 4]),
        ("negative_binomial", "NegativeBinomial", [0, 3, 1, 5, 2, 0]),
    ],
)
def test_init_torch_distribution_discrete_starter_seeds_validate(tmp_path, family, expected_dist, y_vals):
    pytest.importorskip("torch")
    from auto_psych_harness.contracts import get_contract
    from auto_psych_harness.data import ModelData
    from auto_psych_harness.families import get_family
    from auto_psych_harness.init import init_task

    target = tmp_path / f"td_{family}"
    init_task(target=target, contract="torch_distribution", family=family, sandbox=False)

    seed = target / "seeds" / "torch_distribution" / "baseline.py"
    src = seed.read_text(encoding="utf-8")
    assert expected_dist in src
    assert "Normal" not in src

    cfg = load_config(target / "config.yaml")
    assert cfg.contract == "torch_distribution"
    assert cfg.contract_options["is_discrete"] is True

    contract = get_contract(cfg.contract, **cfg.contract_options)
    md = ModelData(
        context={"x": np.arange(len(y_vals), dtype=float)},
        y=np.asarray(y_vals),
        groups=np.array([f"s{i % 3}" for i in range(len(y_vals))], dtype=object),
    )
    model = contract.validate(seed, md, get_family(family))
    assert model is not None


def test_init_sequential_step_starter_seed_validates(tmp_path):
    pytest.importorskip("jax")
    from pyprojroot import here
    from auto_psych_harness.contracts import get_contract
    from auto_psych_harness.families import get_family
    from auto_psych_harness.fitting import get_fitter
    from auto_psych_harness.init import init_task
    from auto_psych_harness.task import model_data

    target = tmp_path / "seq_step"
    init_task(target=target, contract="sequential_step", family="sequential_step", tabular=False, sandbox=False)

    seed = target / "seeds" / "sequential_step" / "baseline.py"
    g24_task = load_task(here("examples/game_of_24/task_synthetic.py"))
    df = g24_task.load_data()
    md = model_data(g24_task, df)

    contract = get_contract("sequential_step")
    fam = get_family("sequential_step")
    model = contract.validate(seed, md, fam)
    fit = get_fitter("jax_mle_screened").fit(model, md, seed=0)
    assert fit.converged
    assert np.isfinite(fit.train_loglik)
