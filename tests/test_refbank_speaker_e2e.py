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
    print({e: round(f["heldout_score"], 1) for e, f in fits.items()})
