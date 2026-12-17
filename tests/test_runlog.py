"""Tests for human-readable RunLog and run_dir provenance snapshots (task.md, config.yaml)."""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime
from pathlib import Path

import pytest
import yaml
from pyprojroot import here

from auto_psych_harness.agents import StubAgentBackend
from auto_psych_harness.config import load_config
from auto_psych_harness.loop import Run, run
from auto_psych_harness.runlog import RunLog

TOY = here("examples/toy_binary")
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z ")


def _toy_cfg(tmp_path: Path, *, critic: bool = False, parallel_slots: bool = True, rounds: int = 1):
    raw = yaml.safe_load((TOY / "config.yaml").read_text(encoding="utf-8"))
    raw["run_dir"] = str(tmp_path / "run")
    raw["task"] = str(TOY / "task.py")
    raw["sandbox"] = False
    raw["rounds"] = rounds
    raw["parallel_slots"] = parallel_slots
    raw["agent"]["options"]["proposals"] = {
        k: str(TOY / v) for k, v in raw["agent"]["options"]["proposals"].items()
    }
    if critic:
        raw["critic"] = {"enabled": True, "n_replicates": 40, "n_bootstrap": 10, "top_misfits": 2}
        raw["agent"]["options"]["proposals"]["round_001/critic"] = str(TOY / "critic_stats")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("# original comment\n" + yaml.safe_dump(raw), encoding="utf-8")
    return load_config(cfg_path), cfg_path


def test_runlog_appends_utc_iso8601_lines_and_is_thread_safe(tmp_path):
    log_path = tmp_path / "run.log"
    rl = RunLog(log_path)
    assert not log_path.exists()

    def worker(tid: int) -> None:
        for i in range(25):
            rl.log(f"thread={tid} step={i}\nwith newline")

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 200
    for line in lines:
        assert ISO_UTC_RE.match(line), line
        ts_str = line.split(" ", 1)[0]
        parsed = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        assert parsed.tzinfo is not None


@pytest.mark.slow
def test_run_writes_run_log_and_snapshots_task_md_and_config_yaml(tmp_path):
    cfg, cfg_path = _toy_cfg(tmp_path, critic=True, parallel_slots=True, rounds=1)
    run(cfg)

    log_file = cfg.run_dir / "run.log"
    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert all(ISO_UTC_RE.match(line) for line in lines)
    text = "\n".join(lines)

    assert "run opened" in text
    assert "label=exploratory" in text
    assert "task=toy_binary" in text
    assert "contract=predictive" in text
    assert "fitter=mle" in text
    assert "split_sizes=" in text

    assert "seed seed__bias admitted" in text
    assert "seed seed__logistic_x admitted" in text

    assert "round 001 critic started" in text
    assert "round 001 critic ok" in text
    assert "stats=" in text
    assert "significant=" in text

    assert "round_001/slot_0 (initial) admitted" in text
    assert "round_001/slot_1 (initial) rejected" in text
    assert "round_001/slot_2 (initial) rejected" in text
    assert "round_001/slot_2/repair" in text
    assert "round 001 complete leader=round_001__slot_0" in text
    assert "lockbox scored" in text
    assert "spend=$" in text

    # Snapshots
    task_md = cfg.run_dir / "task.md"
    assert task_md.exists()
    assert task_md.read_text(encoding="utf-8") == (TOY / "description.md").read_text(encoding="utf-8")

    snap_cfg = cfg.run_dir / "config.yaml"
    assert snap_cfg.exists()
    assert snap_cfg.read_text(encoding="utf-8") == cfg_path.read_text(encoding="utf-8")

    # Never leak run.log or lockbox scores into any agent workspace or prompt
    for ws in list(cfg.run_dir.glob("rounds/*/slot_*/workspace")) + list(
        cfg.run_dir.glob("rounds/*/slot_*/repair/workspace")
    ):
        assert not (ws / "run.log").exists()
        prompt = (ws.parent / "prompt.md").read_text(encoding="utf-8")
        assert "lockbox_score=" not in prompt


@pytest.mark.slow
def test_resume_appends_to_run_log_and_preserves_snapshots(tmp_path):
    cfg, cfg_path = _toy_cfg(tmp_path, critic=False, parallel_slots=False, rounds=1)
    loop_obj = Run(cfg, StubAgentBackend())
    loop_obj.seed_zoo()

    # Edit source config comment shouldn't overwrite existing snapshot on resume;
    # wait: changing non-comment would fail config_hash, so add a comment only.
    (cfg.run_dir / "config.yaml").write_text("# preserved snapshot\n" + cfg_path.read_text(encoding="utf-8"))

    run(cfg)
    text = (cfg.run_dir / "run.log").read_text(encoding="utf-8")
    assert "run opened" in text
    assert "run resumed" in text
    assert (cfg.run_dir / "config.yaml").read_text(encoding="utf-8").startswith("# preserved snapshot\n")


@pytest.mark.slow
def test_run_log_records_torch_critic_roles_acceptance_rejection_and_penalized_winner(tmp_path):
    pytest.importorskip("torch")

    task_file = tmp_path / "scalar_task.py"
    task_file.write_text(
        """
import numpy as np
import pandas as pd

class ScalarNormalTask:
    name = "scalar_normal_log"
    group_column = "subject"
    response_column = "y"
    family = "torch_distribution"
    lenses = ()

    def load_data(self):
        rng = np.random.default_rng(7)
        rows = []
        for s in range(18):
            for t in range(4):
                x = float(t - 1.5)
                rows.append({"subject": f"s{s:02d}", "x": x, "y": float(1.5 * x + rng.normal(0.0, 0.2))})
        return pd.DataFrame(rows)

    def context(self, rows, history):
        return {"x": rows["x"].to_numpy(float)}

    def description(self):
        return "Scalar response y predicted from x."

    def seed_models(self, contract):
        return {"intercept_only": __import__("pathlib").Path(__file__).with_name("seed_intercept.py")}

    def simulate(self, model, params, rng):
        raise NotImplementedError

TASK = ScalarNormalTask()
""",
        encoding="utf-8",
    )
    (tmp_path / "seed_intercept.py").write_text(
        '"""Intercept only."""\n'
        "import torch\n"
        "import torch.distributions as D\n"
        'PARAMS = {"mu": (-5.0, 5.0)}\n'
        "def predict(params, context):\n"
        "    n = len(context['x'])\n"
        "    return D.Normal(params['mu'].expand(n), torch.full((n,), 1.5, dtype=torch.float64))\n",
        encoding="utf-8",
    )
    bloated_cand = tmp_path / "bloated.py"
    bloated_cand.write_text(
        '"""Over-parameterized intercept model dominated by seed__intercept_only."""\n'
        "import torch\n"
        "import torch.distributions as D\n"
        'PARAMS = {"mu": (-5.0, 5.0), "unused_a": (-5.0, 5.0), "unused_b": (-5.0, 5.0)}\n'
        "def predict(params, context):\n"
        "    n = len(context['x'])\n"
        "    loc = params['mu'].expand(n) + 0.0 * params['unused_a'] + 0.0 * params['unused_b']\n"
        "    return D.Normal(loc, torch.full((n,), 5.0, dtype=torch.float64))\n",
        encoding="utf-8",
    )
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    (stats_dir / "stat_corr_xy.py").write_text(
        "import numpy as np\n"
        "DESCRIPTION = 'Slope-like covariance of x and y'\n"
        "def test_statistic(df):\n"
        "    return float(np.mean(df['x'].to_numpy(float) * df['y'].to_numpy(float)))\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "label": "exploratory",
                "run_dir": str(tmp_path / "run"),
                "task": str(task_file),
                "contract": {"name": "torch_distribution", "is_discrete": False, "min_scale": 0.05},
                "fitter": {"name": "torch_mle", "n_starts": 2},
                "agent": {
                    "backend": "stub",
                    "options": {
                        "proposals": {
                            "round_001/critic": str(stats_dir),
                            "round_001/slot_0": str(bloated_cand),
                        }
                    },
                },
                "rounds": 1,
                "roles": ["simplify"],
                "acceptance": {"policy": "pareto_frontier"},
                "selection_rule": "penalized",
                "complexity_penalty": {"ast_weight": 0.01, "param_weight": 1.0},
                "critic": {"enabled": True, "n_replicates": 40, "n_bootstrap": 20, "top_misfits": 2},
                "sandbox": False,
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    run(cfg)

    text = (cfg.run_dir / "run.log").read_text(encoding="utf-8")
    assert "run opened" in text
    assert "contract=torch_distribution" in text
    assert "roles=['simplify']" in text
    assert "acceptance=pareto_frontier" in text
    assert "rule=penalized" in text
    assert "round 001 critic started incumbent=seed__intercept_only" in text
    assert "round 001 critic ok stats=1 computed=1 failed=0 significant=1" in text
    assert "round_001/slot_0 (initial) rejected role=simplify gate=Acceptance" in text
    assert "round 001 complete leader=seed__intercept_only" in text
    assert "penalized_score=" in text
    assert "lockbox scored selected=seed__intercept_only rule=penalized penalized_score=" in text
