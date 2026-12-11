"""The RefBank example end to end on its synthetic fixture: ``check`` and a stub-agent run."""

from dataclasses import replace

import numpy as np
import pytest
from pyprojroot import here

from auto_psych_harness.cli import main
from auto_psych_harness.config import load_config
from auto_psych_harness.ledger import Ledger
from auto_psych_harness.loop import run
from auto_psych_harness.records import read_json

pytestmark = pytest.mark.slow  # runs sandboxed model workers and the loop

REFBANK = here("examples/refbank")
SEEDS = {"seed__chance", "seed__accuracy_by_rep", "seed__lexical_entrainment"}


def test_check_passes_on_the_fixture_config(capsys):
    rc = main(["check", "--config", str(REFBANK / "config_fixture.yaml")])
    out = capsys.readouterr().out
    assert rc == 0, out
    for seed in SEEDS:
        assert f"[PASS] {seed}" in out, out
    assert not (REFBANK / "runs").exists()


def test_a_stub_agent_run_completes_on_the_fixture(tmp_path):
    cfg = load_config(REFBANK / "config_fixture.yaml")
    cfg = replace(cfg, run_dir=tmp_path / "run")
    summary = run(cfg)
    ledger = {e["call_id"]: e for e in Ledger(cfg.run_dir / "ledger.jsonl").entries()}
    assert ledger["round_001/slot_0"]["outcome"] == "admitted"
    assert ledger["round_001/slot_1"]["outcome"] == "rejected"
    assert ledger["round_001/slot_1"]["reason"].startswith("duplicate of seed__chance")
    zoo = {e.name for e in (cfg.run_dir / "zoo").iterdir()}
    assert zoo == SEEDS | {"round_001__slot_0"}
    ranking = read_json(cfg.run_dir / "rounds/round_001/round_complete.json")["ranking"]
    assert ranking[-1]["entry_id"] == "seed__chance"
    assert summary["selected"] == "round_001__slot_0"
    lockbox = read_json(cfg.run_dir / "final/lockbox.json")
    assert set(lockbox["scores"]) == zoo
    assert all(np.isfinite(s["score"]) for s in lockbox["scores"].values())


def test_check_passes_on_the_message_length_fixture_config(capsys):
    rc = main(["check", "--config", str(REFBANK / "config_length_fixture.yaml")])
    out = capsys.readouterr().out
    assert rc == 0, out
    for seed in ("seed__constant_length", "seed__rep_decay"):
        assert f"[PASS] {seed}" in out, out
