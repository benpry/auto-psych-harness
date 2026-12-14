"""The RefBank speaker task end to end on its synthetic fixture, with and
without the CLIP option: ``check``, and a run with a stub agent (seeds only)
that fits every seed with torch_mle in the sandbox, ranks them and scores
the lockbox."""

from dataclasses import replace

import numpy as np
import pytest
from pyprojroot import here

from auto_psych_harness.cli import main
from auto_psych_harness.config import load_config
from auto_psych_harness.loop import run
from auto_psych_harness.records import read_json

pytestmark = pytest.mark.slow  # runs sandboxed model workers and the loop

REFBANK = here("examples/refbank")
SEEDS = {"seed__population_mean", "seed__repeat_or_population"}
CASES = [("config_speaker_fixture.yaml", SEEDS), ("config_speaker_clip_fixture.yaml", SEEDS | {"seed__clip_kernel"})]


@pytest.mark.parametrize("config, seeds", CASES)
def test_check_passes_on_the_speaker_fixture_configs(config, seeds, capsys):
    rc = main(["check", "--config", str(REFBANK / config)])
    out = capsys.readouterr().out
    assert rc == 0, out
    for seed in seeds:
        assert f"[PASS] {seed}" in out, out
    assert not (REFBANK / "runs").exists()


@pytest.mark.parametrize("config, seeds", CASES)
def test_a_stub_agent_run_fits_ranks_and_scores_the_speaker_seeds(config, seeds, tmp_path):
    cfg = replace(load_config(REFBANK / config), run_dir=tmp_path / "run")
    summary = run(cfg)
    zoo = {e.name for e in (cfg.run_dir / "zoo").iterdir()}
    assert zoo == seeds
    fits = {e: read_json(cfg.run_dir / "zoo" / e / "fit.json") for e in zoo}
    assert all(f["trusted"] and np.isfinite(f["heldout_score"]) for f in fits.values())
    # copying the target's earlier utterance pays: the fixture repeats about 30% of descriptions
    assert fits["seed__repeat_or_population"]["heldout_score"] > fits["seed__population_mean"]["heldout_score"]
    ranking = read_json(cfg.run_dir / "rounds/round_001/round_complete.json")["ranking"]
    assert {r["entry_id"] for r in ranking} == seeds
    assert summary["selected"] in seeds
    lockbox = read_json(cfg.run_dir / "final/lockbox.json")
    assert set(lockbox["scores"]) == seeds
    assert all(s["error"] is None and np.isfinite(s["score"]) for s in lockbox["scores"].values())


def _setup_clip_sentinel_run(dest, split_cfg, hidden_fill, lockbox_fill):
    import importlib
    import sys

    task_dir = REFBANK / "task"
    if str(task_dir) not in sys.path:
        sys.path.append(str(task_dir))
    sd = importlib.import_module("refbank_speaker_data")

    fixture = task_dir / "fixture_speaker"
    data = dest / "data"
    data.mkdir(parents=True, exist_ok=True)
    for name in ("trials.csv", "selections.csv", "messages.csv"):
        (data / name).write_bytes((fixture / name).read_bytes())

    utt = sd.read_cache(sd.cache_path(fixture, "utterances", "synthetic-bow16"))
    img = sd.read_cache(sd.cache_path(fixture, "images", "synthetic-image8"))
    sd.write_cache(sd.cache_path(data, "images", "synthetic-image8"),
                   keys=img["keys"], embeddings=img["embeddings"], model="synthetic-image8")

    from auto_psych_harness.split import assign_splits
    trials = sd.speaker_trials(data)
    assignment = assign_splits(trials, "game_id", split_cfg)
    which = trials["game_id"].map(assignment)
    hidden_tids = set(trials.loc[which == "hidden", "trial_id"])
    lockbox_tids = set(trials.loc[which == "lockbox", "trial_id"])

    embs = utt["embeddings"].copy()
    for i, tid in enumerate(utt["keys"].tolist()):
        if tid in hidden_tids and hidden_fill is not None:
            embs[i] = hidden_fill
        elif tid in lockbox_tids and lockbox_fill is not None:
            embs[i] = lockbox_fill
    sd.write_cache(sd.cache_path(data, "utterances", "synthetic-bow16"),
                   keys=utt["keys"], embeddings=embs, model="synthetic-bow16", texts=utt["texts"])

    task_file = dest / "task_clip.py"
    task_file.write_text(f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(task_dir)!r})
from refbank_speaker_task import SpeakerTask

TASK = SpeakerTask(Path({str(data)!r}), utterance_model="synthetic-bow16", image_model="synthetic-image8")
""")
    base_cfg = load_config(REFBANK / "config_speaker_clip_fixture.yaml")
    return replace(base_cfg, task=task_file, run_dir=dest / "run")


def _assert_same_speaker_context(ctx_a, ctx_b):
    assert set(ctx_a) == set(ctx_b)
    for key in ("population_mean", "population_count"):
        np.testing.assert_array_equal(ctx_a[key], ctx_b[key])
    assert np.all(np.abs(ctx_a["population_mean"]) < 10.0)
    for mapping in ("reference_means", "image_embeddings"):
        assert set(ctx_a[mapping]) == set(ctx_b[mapping])
        for k in ctx_a[mapping]:
            np.testing.assert_array_equal(ctx_a[mapping][k], ctx_b[mapping][k])
            assert np.all(np.abs(ctx_a[mapping][k]) < 10.0)


def test_end_to_end_run_with_heldout_and_lockbox_sentinels_matches_zeroed_heldout(tmp_path):
    from auto_psych_harness.loop import Run

    split_cfg = load_config(REFBANK / "config_speaker_clip_fixture.yaml").split
    clip_seeds = SEEDS | {"seed__clip_kernel"}

    # 1. Distinct extreme sentinels in both hidden (+1e6) and lockbox (-1e6) vs zeros in both:
    # visible contexts, held-out population_mean/reference_means, fitted params, and train_loglik match.
    cfg_both_sent = _setup_clip_sentinel_run(tmp_path / "both_sent", split_cfg, hidden_fill=1e6, lockbox_fill=-1e6)
    cfg_both_zero = _setup_clip_sentinel_run(tmp_path / "both_zero", split_cfg, hidden_fill=0.0, lockbox_fill=0.0)
    open_sent = Run(cfg_both_sent, None)
    open_zero = Run(cfg_both_zero, None)
    _assert_same_speaker_context(open_sent.data["visible"].context, open_zero.data["visible"].context)
    for split in ("hidden", "lockbox"):
        assert len(open_sent.steps[split]) == len(open_zero.steps[split])
        for step_a, step_b in zip(open_sent.steps[split], open_zero.steps[split]):
            _assert_same_speaker_context(step_a.context, step_b.context)
    run(cfg_both_sent)
    run(cfg_both_zero)
    for seed in clip_seeds:
        fit_a = read_json(cfg_both_sent.run_dir / "zoo" / seed / "fit.json")
        fit_b = read_json(cfg_both_zero.run_dir / "zoo" / seed / "fit.json")
        assert fit_a["train_loglik"] == pytest.approx(fit_b["train_loglik"], abs=1e-9)
        assert fit_a["params"] == pytest.approx(fit_b["params"], abs=1e-9)

    # 2. Sentinels in lockbox (-1e6) vs zeros (0.0) with real hidden embeddings:
    # visible/hidden contexts and hidden seed scores are identical.
    cfg_lck_sent = _setup_clip_sentinel_run(tmp_path / "lck_sent", split_cfg, hidden_fill=None, lockbox_fill=-1e6)
    cfg_lck_zero = _setup_clip_sentinel_run(tmp_path / "lck_zero", split_cfg, hidden_fill=None, lockbox_fill=0.0)
    run(cfg_lck_sent)
    run(cfg_lck_zero)
    for seed in clip_seeds:
        fit_a = read_json(cfg_lck_sent.run_dir / "zoo" / seed / "fit.json")
        fit_b = read_json(cfg_lck_zero.run_dir / "zoo" / seed / "fit.json")
        assert fit_a["heldout_score"] == pytest.approx(fit_b["heldout_score"], abs=1e-9)

    # 3. Sentinels in hidden (+1e6) vs zeros (0.0) with real lockbox embeddings:
    # visible/lockbox contexts and lockbox seed scores are identical.
    cfg_hid_sent = _setup_clip_sentinel_run(tmp_path / "hid_sent", split_cfg, hidden_fill=1e6, lockbox_fill=None)
    cfg_hid_zero = _setup_clip_sentinel_run(tmp_path / "hid_zero", split_cfg, hidden_fill=0.0, lockbox_fill=None)
    run(cfg_hid_sent)
    run(cfg_hid_zero)
    lck_a = read_json(cfg_hid_sent.run_dir / "final/lockbox.json")["scores"]
    lck_b = read_json(cfg_hid_zero.run_dir / "final/lockbox.json")["scores"]
    for seed in clip_seeds:
        assert lck_a[seed]["score"] == pytest.approx(lck_b[seed]["score"], abs=1e-9)
