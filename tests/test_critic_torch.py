"""Tests for posterior predictive critic support on ``torch_distribution`` runs."""

from __future__ import annotations

import builtins
import importlib
import re
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.distributions as D
import yaml
from pyprojroot import here

from auto_psych_harness import loop
from auto_psych_harness.agents import StubAgentBackend
from auto_psych_harness.config import load_config
from auto_psych_harness.critic import CriticReport
from auto_psych_harness.critic.ppc import critic_frames
from auto_psych_harness.errors import ContractViolation
from auto_psych_harness.prompts import critic_prompt
from auto_psych_harness.records import read_json, read_table, write_table
from auto_psych_harness.split import assign_splits


# ---------------------------------------------------------------------------
# Config validation (Cycle 1)
# ---------------------------------------------------------------------------


def _write_cfg(tmp_path, *, contract, fitter, critic=None):
    raw = {
        "schema_version": 1,
        "label": "exploratory",
        "run_dir": "runs/r",
        "task": "task.py",
        "contract": contract,
        "fitter": fitter,
        "agent": {"backend": "stub"},
        "rounds": 1,
        "slots": 1,
    }
    if critic is not None:
        raw["critic"] = critic
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_config_allows_critic_with_torch_distribution_and_refuses_sequential_step(tmp_path):
    for contract in (
        {"name": "torch_distribution", "is_discrete": False, "min_scale": 0.05},
        {"name": "torch_distribution", "is_discrete": True},
    ):
        cfg = load_config(
            _write_cfg(
                tmp_path,
                contract=contract,
                fitter={"name": "torch_mle", "n_starts": 2},
                critic={"enabled": True, "n_replicates": 40, "n_bootstrap": 20, "top_misfits": 3},
            )
        )
        assert cfg.critic.enabled is True
        assert cfg.contract == "torch_distribution"

    with pytest.raises(ValueError, match="predictive.*torch_distribution"):
        load_config(
            _write_cfg(
                tmp_path,
                contract="sequential_step",
                fitter={"name": "jax_mle_screened"},
                critic={"enabled": True},
            )
        )


# ---------------------------------------------------------------------------
# Torch-free core imports & replicate_responses_torch (Cycle 2)
# ---------------------------------------------------------------------------


def test_ppc_and_loop_imports_stay_torch_free(monkeypatch):
    from auto_psych_harness.critic.ppc import replicate_responses_torch

    real_import = builtins.__import__
    for name in list(sys.modules):
        if name == "torch" or name.startswith("torch."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    for mod in (
        "auto_psych_harness.critic.ppc",
        "auto_psych_harness.critic",
        "auto_psych_harness.loop",
        "auto_psych_harness.config",
    ):
        monkeypatch.delitem(sys.modules, mod, raising=False)

    def block_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_torch)
    ppc = importlib.import_module("auto_psych_harness.critic.ppc")
    importlib.import_module("auto_psych_harness.critic")
    importlib.import_module("auto_psych_harness.loop")
    importlib.import_module("auto_psych_harness.config")
    assert not any(m == "torch" or m.startswith("torch.") for m in sys.modules)

    with pytest.raises(ImportError, match="torch"):
        ppc.replicate_responses_torch([], 0, n_replicates=1, seed=0)
    assert callable(replicate_responses_torch)


def test_replicate_responses_torch_scalar_draw_cycling_and_step_scattering():
    from auto_psych_harness.critic.ppc import replicate_responses_torch

    # 4 trials split across two out-of-order steps: [2, 0] and [1, 3]; 2 draws with distinct means.
    d0_step0 = D.Normal(torch.tensor([10.0, 20.0], dtype=torch.float64), torch.full((2,), 1e-6, dtype=torch.float64))
    d1_step0 = D.Normal(torch.tensor([-10.0, -20.0], dtype=torch.float64), torch.full((2,), 1e-6, dtype=torch.float64))
    d0_step1 = D.Normal(torch.tensor([30.0, 40.0], dtype=torch.float64), torch.full((2,), 1e-6, dtype=torch.float64))
    d1_step1 = D.Normal(torch.tensor([-30.0, -40.0], dtype=torch.float64), torch.full((2,), 1e-6, dtype=torch.float64))

    step_dists = [
        (np.array([2, 0]), [d0_step0, d1_step0]),
        (np.array([1, 3]), [d0_step1, d1_step1]),
    ]
    reps = replicate_responses_torch(step_dists, n_trials=4, n_replicates=5, seed=123)
    assert reps.shape == (5, 4)
    assert reps.dtype == np.float64
    np.testing.assert_allclose(reps[0], [20.0, 30.0, 10.0, 40.0], atol=1e-4)
    np.testing.assert_allclose(reps[1], [-20.0, -30.0, -10.0, -40.0], atol=1e-4)
    np.testing.assert_allclose(reps[2], [20.0, 30.0, 10.0, 40.0], atol=1e-4)
    np.testing.assert_allclose(reps[3], [-20.0, -30.0, -10.0, -40.0], atol=1e-4)
    np.testing.assert_allclose(reps[4], [20.0, 30.0, 10.0, 40.0], atol=1e-4)

    # Discrete scalar distributions also produce float64 of shape (n_replicates, n_trials)
    cat_step = (np.array([0, 1]), [D.Categorical(logits=torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64))])
    cat_reps = replicate_responses_torch([cat_step], n_trials=2, n_replicates=4, seed=7)
    assert cat_reps.shape == (4, 2)
    assert cat_reps.dtype == np.float64
    assert set(np.unique(cat_reps)) <= {0.0, 1.0}


def test_replicate_responses_torch_determinism_and_rng_isolation():
    from auto_psych_harness.critic.ppc import replicate_responses_torch

    dist = D.Normal(torch.zeros(6, dtype=torch.float64), torch.ones(6, dtype=torch.float64))
    step_dists = [(np.arange(6), [dist])]

    torch.manual_seed(999)
    state_before = torch.get_rng_state().clone()
    a = replicate_responses_torch(step_dists, n_trials=6, n_replicates=4, seed=42)
    state_after = torch.get_rng_state().clone()
    assert torch.equal(state_before, state_after)

    b = replicate_responses_torch(step_dists, n_trials=6, n_replicates=4, seed=42)
    c = replicate_responses_torch(step_dists, n_trials=6, n_replicates=4, seed=43)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert not np.array_equal(a[0], a[1])


def test_replicate_responses_torch_vector_and_mixture_embeddings():
    from auto_psych_harness.critic.ppc import replicate_responses_torch

    dim = 4
    mix = D.MixtureSameFamily(
        D.Categorical(logits=torch.zeros(3, 2, dtype=torch.float64)),
        D.Independent(
            D.Normal(torch.zeros(3, 2, dim, dtype=torch.float64), torch.full((3, 2, dim), 0.1, dtype=torch.float64)),
            1,
        ),
    )
    ind = D.Independent(
        D.Normal(torch.ones(2, dim, dtype=torch.float64), torch.full((2, dim), 0.1, dtype=torch.float64)),
        1,
    )
    step_dists = [
        (np.array([4, 1, 0]), [mix]),
        (np.array([2, 3]), [ind]),
    ]
    reps = replicate_responses_torch(step_dists, n_trials=5, n_replicates=6, seed=11)
    assert reps.shape == (6, 5, dim)
    assert reps.dtype == np.float64
    assert np.all(np.isfinite(reps))
    # Trials 2 and 3 came from ind (loc=1.0), trials 0, 1, 4 from mix (loc=0.0)
    assert np.mean(reps[:, [2, 3], :]) > 0.7
    assert abs(np.mean(reps[:, [0, 1, 4], :])) < 0.3


def test_replicate_responses_torch_rejects_invalid_shapes_counts_and_samples():
    from auto_psych_harness.critic.ppc import replicate_responses_torch

    good_d = D.Normal(torch.zeros(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64))

    with pytest.raises(ValueError, match="n_replicates"):
        replicate_responses_torch([(np.array([0, 1]), [good_d])], n_trials=2, n_replicates=0, seed=0)
    with pytest.raises(ValueError, match="n_replicates"):
        replicate_responses_torch([(np.array([0, 1]), [good_d])], n_trials=2, n_replicates=True, seed=0)

    # Empty step_dists or empty draws
    with pytest.raises(ContractViolation):
        replicate_responses_torch([], n_trials=2, n_replicates=2, seed=0)
    with pytest.raises(ContractViolation):
        replicate_responses_torch([(np.array([0, 1]), [])], n_trials=2, n_replicates=2, seed=0)

    # Mismatched draw count S across steps
    with pytest.raises(ContractViolation):
        replicate_responses_torch(
            [
                (np.array([0, 1]), [good_d, good_d]),
                (np.array([2, 3]), [good_d]),
            ],
            n_trials=4,
            n_replicates=2,
            seed=0,
        )

    # Mismatched batch_shape
    with pytest.raises(ContractViolation):
        replicate_responses_torch([(np.array([0]), [good_d])], n_trials=1, n_replicates=2, seed=0)

    # Mismatched event_shape across draws/steps
    vec_d = D.Independent(D.Normal(torch.zeros(2, 3, dtype=torch.float64), torch.ones(2, 3, dtype=torch.float64)), 1)
    with pytest.raises(ContractViolation):
        replicate_responses_torch(
            [
                (np.array([0, 1]), [good_d]),
                (np.array([2, 3]), [vec_d]),
            ],
            n_trials=4,
            n_replicates=2,
            seed=0,
        )

    # Missing, duplicate, or out-of-range trial indices
    with pytest.raises(ContractViolation):
        replicate_responses_torch([(np.array([0, 1]), [good_d])], n_trials=3, n_replicates=2, seed=0)
    with pytest.raises(ContractViolation):
        replicate_responses_torch([(np.array([0, 0]), [good_d])], n_trials=2, n_replicates=2, seed=0)
    with pytest.raises(ContractViolation):
        replicate_responses_torch([(np.array([0, 2]), [good_d])], n_trials=2, n_replicates=2, seed=0)

    # Sampling failure and non-finite samples
    class _BrokenDist:
        batch_shape = (2,)
        event_shape = ()

        def sample(self):
            raise RuntimeError("sample exploded")

    class _NanDist:
        batch_shape = (2,)
        event_shape = ()

        def sample(self):
            return torch.tensor([0.0, float("nan")], dtype=torch.float64)

    with pytest.raises(ContractViolation, match="sampling failed"):
        replicate_responses_torch([(np.array([0, 1]), [_BrokenDist()])], n_trials=2, n_replicates=2, seed=0)
    with pytest.raises(ContractViolation, match="non-finite"):
        replicate_responses_torch([(np.array([0, 1]), [_NanDist()])], n_trials=2, n_replicates=2, seed=0)


def test_critic_frames_handles_vector_replicates_and_keeps_scalar_behavior(tmp_path):
    task = SimpleNamespace(response_column="utterance_embedding", response_derived_columns=("utterance_text",))
    rows = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g2"],
            "trial": [0, 1, 0],
            "utterance_embedding": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
            "utterance_text": ["a", "b", "c"],
        }
    )
    reps = np.array(
        [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            [[-1.0, -2.0, -3.0], [-4.0, -5.0, -6.0], [-7.0, -8.0, -9.0]],
        ],
        dtype=np.float64,
    )
    human, frames = critic_frames(task, rows, reps)
    assert list(human.columns) == ["game_id", "trial", "utterance_embedding"]
    assert "utterance_text" in rows.columns  # input untouched
    assert len(frames) == 2
    for j, frame in enumerate(frames):
        assert list(frame.columns) == ["game_id", "trial", "utterance_embedding"]
        stacked = np.stack(frame["utterance_embedding"].to_numpy())
        np.testing.assert_array_equal(stacked, reps[j])
        # JSONL write_table / read_table round-trip
        p = tmp_path / f"rep_{j}.jsonl"
        write_table(p, frame)
        back = read_table(p)
        np.testing.assert_allclose(np.stack(back["utterance_embedding"].to_numpy()), reps[j])
        back_pd = pd.read_json(p, lines=True)
        np.testing.assert_allclose(np.stack(back_pd["utterance_embedding"].to_numpy()), reps[j])


# ---------------------------------------------------------------------------
# Prompt, loop wiring, replicates.npz, resume, and sentinel leak tests (Cycle 3)
# ---------------------------------------------------------------------------


def test_critic_prompt_documents_vector_column_handling():
    text = critic_prompt(
        task_description="TASK",
        incumbent_summary="INCUMBENT",
        group_column="game_id",
        max_stats=12,
        per_stat_timeout_s=2.0,
        n_bootstrap=20,
        n_replicates=40,
    )
    assert "np.stack(" in text
    assert "$" not in text


def test_read_replicates_npz_requires_matching_schema_version(tmp_path):
    missing = tmp_path / "missing.npz"
    np.savez_compressed(missing, responses=np.zeros((2, 3, 4), dtype=np.float64))
    with pytest.raises(ValueError, match="schema_version"):
        loop._read_replicates_npz(missing)

    wrong = tmp_path / "wrong.npz"
    np.savez_compressed(wrong, schema_version=np.int64(999), responses=np.zeros((2, 3, 4), dtype=np.float64))
    with pytest.raises(ValueError, match="schema_version"):
        loop._read_replicates_npz(wrong)

    good = tmp_path / "good.npz"
    arr = np.ones((2, 3, 4), dtype=np.float64)
    loop._write_replicates_npz(good, "seed__x", arr)
    np.testing.assert_array_equal(loop._read_replicates_npz(good), arr)


@pytest.mark.slow
def test_end_to_end_sandboxed_critic_on_speaker_fixture_with_replicates_npz_and_resume(tmp_path, monkeypatch):
    refbank = here("examples/refbank")
    base_cfg = load_config(refbank / "config_speaker_fixture.yaml")
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    (stats_dir / "stat_emb_norm.py").write_text(
        "import numpy as np\n"
        "DESCRIPTION = 'Mean L2 norm of utterance embeddings'\n"
        "DIRECTION = 'higher means larger utterance embedding norms'\n"
        "def test_statistic(df):\n"
        "    embs = np.stack(df['utterance_embedding'].to_numpy())\n"
        "    return float(np.mean(np.linalg.norm(embs, axis=1)))\n",
        encoding="utf-8",
    )
    (stats_dir / "stat_repeat_cosine.py").write_text(
        "import numpy as np\n"
        "DESCRIPTION = 'Mean cosine similarity between consecutive utterances for the same target'\n"
        "DIRECTION = 'higher means stronger lexical repetition'\n"
        "def test_statistic(df):\n"
        "    ordered = df.sort_values(['game_id', 'target', 'trial_num'])\n"
        "    embs = np.stack(ordered['utterance_embedding'].to_numpy())\n"
        "    norms = np.linalg.norm(embs, axis=1, keepdims=True)\n"
        "    unit = embs / np.maximum(norms, 1e-12)\n"
        "    same = (ordered['game_id'].to_numpy()[1:] == ordered['game_id'].to_numpy()[:-1]) & (\n"
        "        ordered['target'].to_numpy()[1:] == ordered['target'].to_numpy()[:-1]\n"
        "    )\n"
        "    if not np.any(same):\n"
        "        return 0.0\n"
        "    dots = np.sum(unit[1:] * unit[:-1], axis=1)\n"
        "    return float(np.mean(dots[same]))\n",
        encoding="utf-8",
    )

    cfg = replace(
        base_cfg,
        run_dir=tmp_path / "run",
        rounds=1,
        slots=1,
        critic=replace(base_cfg.critic, enabled=True, n_replicates=40, n_bootstrap=20, top_misfits=5),
    )

    class _CountingStub:
        name = "counting-stub"

        def __init__(self, inner):
            self.inner = inner
            self.calls = []

        def run(self, call):
            self.calls.append(call.call_id)
            return self.inner.run(call)

    backend = _CountingStub(StubAgentBackend({"round_001/critic": stats_dir}))

    orig_eval = loop.Run._evaluate_critic
    eval_calls = {"n": 0}

    def interrupted_eval(self, *args, **kwargs):
        eval_calls["n"] += 1
        if eval_calls["n"] == 1:
            raise KeyboardInterrupt("stop before scoring")
        return orig_eval(self, *args, **kwargs)

    monkeypatch.setattr(loop.Run, "_evaluate_critic", interrupted_eval)
    with pytest.raises(KeyboardInterrupt):
        loop.run(cfg, backend=backend)

    cdir = cfg.run_dir / "rounds/round_001/critic"
    assert (cdir / "replicates.npz").exists()
    assert not (cdir / "replicates.json").exists()
    assert not (cdir / "replicating.json").exists()
    assert (cdir / "agent.json").exists()
    assert (cdir / "evaluating.json").exists()
    assert not (cdir / "critic.json").exists()

    # On resume, replicates.npz is reused without calling _visible_replicates or the critic agent again.
    rep_calls = {"n": 0}
    orig_reps = loop.Run._visible_replicates

    def spy_reps(self, *args, **kwargs):
        rep_calls["n"] += 1
        return orig_reps(self, *args, **kwargs)

    monkeypatch.setattr(loop.Run, "_visible_replicates", spy_reps)
    summary = loop.run(cfg, backend=backend)
    assert summary["selected"] in {"seed__population_mean", "seed__repeat_or_population"}
    assert rep_calls["n"] == 0
    assert backend.calls.count("round_001/critic") == 1

    critic_rec = read_json(cdir / "critic.json")
    assert critic_rec["status"] == "ok" and critic_rec["attempts"] == 2
    report = CriticReport.from_record(critic_rec["report"])
    by_name = {r.name: r for r in report.results}
    assert set(by_name) == {"stat_emb_norm", "stat_repeat_cosine"}
    assert all(r.error == "" for r in by_name.values())

    with np.load(cdir / "replicates.npz", allow_pickle=False) as z:
        reps_arr = z["responses"]
    split = read_json(cfg.run_dir / "split.json")["groups"]
    n_visible_games = sum(1 for v in split.values() if v == "visible")
    assert n_visible_games > 0
    ws = cdir / "workspace"
    vis_df = pd.read_json(ws / "data/visible.jsonl", lines=True)
    assert "utterance_text" not in vis_df.columns
    assert reps_arr.shape == (40, len(vis_df), 16)
    rep_files = sorted((ws / "data/replicates").glob("rep_*.jsonl"))
    assert len(rep_files) == 40
    rep0 = pd.read_json(rep_files[0], lines=True)
    assert "utterance_text" not in rep0.columns
    assert np.stack(rep0["utterance_embedding"].to_numpy()).shape == (len(vis_df), 16)

    assert (cdir / "critiques.md").exists()
    slot_prompt = (cfg.run_dir / "rounds/round_001/slot_0/prompt.md").read_text(encoding="utf-8")
    assert "Where the best model misfits the visible data" in slot_prompt
    assert "stat_emb_norm" in slot_prompt and "stat_repeat_cosine" in slot_prompt


@pytest.mark.slow
def test_scalar_torch_distribution_critic_writes_replicates_json(tmp_path):
    task_file = tmp_path / "scalar_task.py"
    task_file.write_text(
        """
import numpy as np
import pandas as pd

class ScalarNormalTask:
    name = "scalar_normal"
    group_column = "group_id"
    response_column = "y"
    order_column = None
    family = "torch_distribution"
    lenses = ()

    def load_data(self):
        rng = np.random.default_rng(5)
        rows = []
        for g in range(15):
            for t in range(4):
                rows.append({
                    "group_id": f"g{g:02d}",
                    "x": float(t - 1.5),
                    "y": float(1.5 * (t - 1.5) + rng.normal(0.0, 0.2)),
                })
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
        "    return D.Normal(params['mu'].expand(n), torch.full((n,), 0.5, dtype=torch.float64))\n",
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
                "agent": {"backend": "stub", "options": {"proposals": {"round_001/critic": str(stats_dir)}}},
                "rounds": 1,
                "slots": 1,
                "critic": {"enabled": True, "n_replicates": 40, "n_bootstrap": 20, "top_misfits": 3},
                "sandbox": True,
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    loop.run(cfg)

    cdir = cfg.run_dir / "rounds/round_001/critic"
    assert (cdir / "replicates.json").exists()
    assert not (cdir / "replicates.npz").exists()
    rec = read_json(cdir / "critic.json")
    assert rec["status"] == "ok"
    report = CriticReport.from_record(rec["report"])
    assert len(report.results) == 1 and report.results[0].significant


@pytest.mark.slow
def test_torch_distribution_critic_records_failure_when_visible_replicates_fail(tmp_path, monkeypatch):
    refbank = here("examples/refbank")
    base_cfg = load_config(refbank / "config_speaker_fixture.yaml")
    cfg = replace(
        base_cfg,
        run_dir=tmp_path / "run",
        rounds=1,
        slots=1,
        critic=replace(base_cfg.critic, enabled=True, n_replicates=40, n_bootstrap=20),
    )

    orig_run_job = loop.Run._run_job

    def fail_visible(self, model_path, entry_id, split, **kwargs):
        if split == "visible":
            return {"status": "model_failure", "detail": "visible torch predict failed"}
        return orig_run_job(self, model_path, entry_id, split, **kwargs)

    monkeypatch.setattr(loop.Run, "_run_job", fail_visible)
    called = []

    class _RecordingStub:
        name = "recording-stub"

        def run(self, call):
            called.append(call.call_id)
            return StubAgentBackend({}).run(call)

    loop.run(cfg, backend=_RecordingStub())
    cdir = cfg.run_dir / "rounds/round_001/critic"
    rec = read_json(cdir / "critic.json")
    assert rec["status"] == "failed"
    assert "visible torch predict failed" in rec["reason"]
    assert not (cdir / "replicates.npz").exists()
    assert not (cdir / "replicates.json").exists()
    assert not (cdir / "replicating.json").exists()
    assert "round_001/critic" not in called
    slot_prompt = (cfg.run_dir / "rounds/round_001/slot_0/prompt.md").read_text(encoding="utf-8")
    assert "Where the best model misfits" not in slot_prompt


@pytest.mark.slow
def test_speaker_critic_heldout_and_lockbox_sentinels_never_leak(tmp_path):
    task_dir = here("examples/refbank/task")
    if str(task_dir) not in sys.path:
        sys.path.append(str(task_dir))
    sd = importlib.import_module("refbank_speaker_data")

    fixture = task_dir / "fixture_speaker"
    data = tmp_path / "data"
    data.mkdir()
    for name in ("trials.csv", "selections.csv", "messages.csv"):
        (data / name).write_bytes((fixture / name).read_bytes())

    utt = sd.read_cache(sd.cache_path(fixture, "utterances", "synthetic-bow16"))
    base_cfg = load_config(here("examples/refbank/config_speaker_fixture.yaml"))
    trials = sd.speaker_trials(data)
    assignment = assign_splits(trials, "game_id", base_cfg.split)
    which = trials["game_id"].map(assignment)
    hidden_games = {g for g, s in assignment.items() if s == "hidden"}
    lockbox_games = {g for g, s in assignment.items() if s == "lockbox"}
    visible_games = {g for g, s in assignment.items() if s == "visible"}
    assert hidden_games and lockbox_games and visible_games

    hidden_tids = set(trials.loc[which == "hidden", "trial_id"])
    lockbox_tids = set(trials.loc[which == "lockbox", "trial_id"])
    embs = utt["embeddings"].copy()
    for i, tid in enumerate(utt["keys"].tolist()):
        if tid in hidden_tids:
            embs[i] = 987654.321
        elif tid in lockbox_tids:
            embs[i] = -765432.123
    sd.write_cache(sd.cache_path(data, "utterances", "synthetic-bow16"),
                   keys=utt["keys"], embeddings=embs, model="synthetic-bow16", texts=utt["texts"])

    task_file = tmp_path / "sentinel_speaker_task.py"
    task_file.write_text(
        f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(task_dir)!r})
from refbank_speaker_task import SpeakerTask

class SentinelSpeakerTask(SpeakerTask):
    def load_data(self):
        df = super().load_data()
        held = ~df["game_id"].isin({sorted(visible_games)!r})
        df["sentinel_tag"] = ["HELDOUT-TAG-9941" if h else "visible" for h in held]
        return df

TASK = SentinelSpeakerTask(Path({str(data)!r}), utterance_model="synthetic-bow16")
""",
        encoding="utf-8",
    )
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    (stats_dir / "stat_sentinel.py").write_text(
        "import numpy as np\n"
        "DESCRIPTION = 'Checks for any held-out sentinel tag or embedding magnitude'\n"
        "def test_statistic(df):\n"
        "    tag_hits = int((df['sentinel_tag'] != 'visible').sum())\n"
        "    emb_hits = int((np.abs(np.stack(df['utterance_embedding'].to_numpy())) > 1e4).sum())\n"
        "    return float(tag_hits + emb_hits)\n",
        encoding="utf-8",
    )

    cfg = replace(
        base_cfg,
        task=task_file,
        run_dir=tmp_path / "run",
        rounds=1,
        slots=1,
        critic=replace(base_cfg.critic, enabled=True, n_replicates=40, n_bootstrap=20),
    )
    loop.run(cfg, backend=StubAgentBackend({"round_001/critic": stats_dir}))

    cdir = cfg.run_dir / "rounds/round_001/critic"
    rec = read_json(cdir / "critic.json")
    assert rec["status"] == "ok"
    res = CriticReport.from_record(rec["report"]).results[0]
    assert res.error == ""
    assert (res.human_value, res.model_mean, res.model_sd, res.human_boot_sd) == (0.0, 0.0, 0.0, 0.0)

    with np.load(cdir / "replicates.npz", allow_pickle=False) as z:
        reps = z["responses"]
    assert np.all(np.abs(reps) < 1e4)

    ws = cdir / "workspace"
    assert set(read_table(ws / "data/visible.jsonl")["game_id"].astype(str)) == visible_games
    assert np.all(np.abs(np.stack(read_table(ws / "data/visible.jsonl")["utterance_embedding"].to_numpy())) < 1e4)
    for rep_path in (ws / "data/replicates").glob("rep_*.jsonl"):
        rep_df = read_table(rep_path)
        assert set(rep_df["game_id"].astype(str)) == visible_games
        assert np.all(np.abs(np.stack(rep_df["utterance_embedding"].to_numpy())) < 1e4)

    for f in list(cdir.rglob("*")) + list((cfg.run_dir / "rounds/round_001/slot_0").rglob("prompt.md")):
        if f.is_file() and f.suffix != ".npz":
            text = f.read_bytes().decode("utf-8", errors="ignore")
            assert "HELDOUT-TAG-9941" not in text, f
            assert not re.search(r"(?<![.\d])(?:987654|765432)", text), f
