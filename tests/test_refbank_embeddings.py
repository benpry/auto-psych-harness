"""End-to-end tests for the Hawkins-2020-style RefBank embeddings fixture."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import yaml
from pyprojroot import here

from auto_psych_harness import loop
from auto_psych_harness.config import load_config
from auto_psych_harness.records import read_json, read_jsonl
from auto_psych_harness.task import load_task, reveal_steps

TASK_DIR = here("tests/tasks/refbank_embeddings")
TASK_FILE = TASK_DIR / "task.py"
PROPOSALS_DIR = TASK_DIR / "proposals"


def test_refbank_embeddings_task_schema_exact_repeats_and_causal_reveal():
    task = load_task(TASK_FILE)
    assert task.group_column == "game_id"
    assert task.response_column == "utterance_embedding"
    assert task.order_column == "trial_num"

    df = task.load_data()
    for col in ("game_id", "corpus", "rep_num", "trial_num", "speaker", "target", "utterance_embedding"):
        assert col in df.columns
    assert df["corpus"].nunique() >= 2

    # Verify exact repeated utterances across rounds (e_t == e_{t-1}) exist in the dataset
    exact_repeats = 0
    for (_, _), grp in df.sort_values("trial_num").groupby(["game_id", "target"]):
        embs = list(grp["utterance_embedding"])
        assert all(len(e) == 8 for e in embs)
        for prev_e, cur_e in zip(embs, embs[1:]):
            if np.array_equal(prev_e, cur_e):
                exact_repeats += 1
    assert exact_repeats >= 20

    # Causal reveal check: held-out trial t sees ONLY earlier trials (< t) and no current response
    steps = reveal_steps(task, df.head(48).reset_index(drop=True))
    assert len(steps) > 1
    for step in steps:
        assert "utterance_embedding" not in step.context
        assert "utterance_text" not in step.context
        assert "selection" not in step.context
        for t_cur, hist in zip(step.context["trial_num"], step.context["history"]):
            assert all(h["trial_num"] < t_cur for h in hist)
            for h in hist:
                assert "utterance_embedding" in h and "selection" in h and "utterance_text" in h


@pytest.mark.slow
def test_refbank_embeddings_end_to_end_sandboxed_loop_and_check_model(tmp_path):
    run_dir = tmp_path / "run_refbank_emb"
    cfg_file = tmp_path / "config.yaml"
    cfg_raw = {
        "schema_version": 1,
        "label": "exploratory",
        "run_dir": str(run_dir),
        "task": str(TASK_FILE),
        "contract": {"name": "torch_distribution", "is_discrete": False, "min_scale": 0.05},
        "fitter": {"name": "torch_mle", "n_starts": 2},
        "agent": {
            "backend": "stub",
            "options": {
                "proposals": {
                    "round_001/slot_0": str(PROPOSALS_DIR / "mixture_history.py"),
                    "round_001/slot_1": str(PROPOSALS_DIR / "dirac_spike.py"),
                    "round_001/slot_2": str(PROPOSALS_DIR / "forged_subclass.py"),
                }
            },
        },
        "rounds": 1,
        "slots": 3,
        "split": {
            "strategy": "hash",
            "stratify_by": "corpus",
            "visible": 0.6,
            "hidden": 0.2,
            "lockbox": 0.2,
            "seed": 1,
            "lockbox_seed": 0,
        },
        "sandbox": True,
    }
    cfg_file.write_text(yaml.safe_dump(cfg_raw), encoding="utf-8")
    cfg = load_config(cfg_file)

    summary = loop.run(cfg)

    # mixture_history (slot_0) admitted and beats seed; dirac_spike and forged_subclass rejected
    assert summary["selected"] == "round_001__slot_0"
    assert set(summary["lockbox"]) == {"seed__isotropic_prototype", "round_001__slot_0"}

    seed_fit = read_json(run_dir / "zoo" / "seed__isotropic_prototype" / "fit.json")
    mix_fit = read_json(run_dir / "zoo" / "round_001__slot_0" / "fit.json")
    assert mix_fit["trusted"] is True and seed_fit["trusted"] is True
    # Continuous positive held-out log-density admitted cleanly
    assert mix_fit["heldout_score"] > 0.0
    assert any(v > 0.0 for v in mix_fit["heldout_pointwise"])
    assert mix_fit["heldout_score"] > seed_fit["heldout_score"] + 10.0

    # Verify dirac_spike and forged_subclass rejections in ledger
    ledger = read_jsonl(run_dir / "ledger.jsonl")
    by_call = {row["call_id"]: row for row in ledger}
    assert by_call["round_001/slot_0"]["outcome"] == "admitted"
    assert by_call["round_001/slot_1"]["outcome"] == "rejected"
    assert "min_scale" in by_call["round_001/slot_1"]["reason"]
    assert by_call["round_001/slot_2"]["outcome"] == "rejected"
    assert "allowlist" in by_call["round_001/slot_2"]["reason"]

    # Lockbox scored once and both admitted entries scored cleanly
    lockbox = read_json(run_dir / "final" / "lockbox.json")
    assert lockbox["selected"] == "round_001__slot_0"
    for eid in ("seed__isotropic_prototype", "round_001__slot_0"):
        assert lockbox["scores"][eid]["error"] is None
        assert np.isfinite(lockbox["scores"][eid]["score"])
    assert lockbox["scores"]["round_001__slot_0"]["score"] > lockbox["scores"]["seed__isotropic_prototype"]["score"]

    # check-model CLI passes on mixture_history and fails cleanly on dirac_spike & forged_subclass
    ws_mix = run_dir / "rounds" / "round_001" / "slot_0" / "workspace"
    ws_spike = run_dir / "rounds" / "round_001" / "slot_1" / "workspace"
    ws_forged = run_dir / "rounds" / "round_001" / "slot_2" / "workspace"

    res_mix = subprocess.run(
        [sys.executable, "-m", "auto_psych_harness.cli", "check-model", "--workspace", str(ws_mix)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_mix.returncode == 0, res_mix.stdout + res_mix.stderr
    assert "check-model passed" in res_mix.stdout
    assert "MixtureSameFamily" in res_mix.stdout

    res_spike = subprocess.run(
        [sys.executable, "-m", "auto_psych_harness.cli", "check-model", "--workspace", str(ws_spike)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_spike.returncode == 1
    assert "min_scale" in res_spike.stdout

    res_forged = subprocess.run(
        [sys.executable, "-m", "auto_psych_harness.cli", "check-model", "--workspace", str(ws_forged)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_forged.returncode == 1
    assert "allowlist" in res_forged.stdout


def test_a_run_whose_discreteness_contradicts_the_family_fails_before_writing_run_json(tmp_path):
    """The fixture's family declares continuous embeddings; a run config that
    says is_discrete: true must be a TaskError when the run opens, not a
    worker error on every seed."""
    from auto_psych_harness.errors import TaskError

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump({
        "schema_version": 1, "label": "exploratory", "run_dir": str(tmp_path / "run"), "task": str(TASK_FILE),
        "contract": {"name": "torch_distribution", "is_discrete": True},
        "fitter": {"name": "torch_mle", "n_starts": 1},
        "agent": {"backend": "stub", "options": {"proposals": {}}}, "rounds": 1, "slots": 1,
    }), encoding="utf-8")
    cfg = load_config(cfg_file)
    with pytest.raises(TaskError, match="is_discrete"):
        loop.Run(cfg, None)
    assert not (tmp_path / "run" / "run.json").exists()


def test_a_run_too_big_for_max_dist_elements_fails_when_it_opens(tmp_path):
    """The 8-D fixture's largest split sets the smallest reply (one draw for
    torch_mle): a cap of exactly that opens the run; one less is a TaskError
    that names the option and the value needed, before run.json is written."""
    from auto_psych_harness.errors import TaskError

    def config(name, cap=None):
        contract = {"name": "torch_distribution", "is_discrete": False, "min_scale": 0.05}
        if cap is not None:
            contract["max_dist_elements"] = cap
        cfg_file = tmp_path / f"{name}.yaml"
        cfg_file.write_text(yaml.safe_dump({
            "schema_version": 1, "label": "exploratory", "run_dir": str(tmp_path / name), "task": str(TASK_FILE),
            "contract": contract, "fitter": {"name": "torch_mle", "n_starts": 1},
            "agent": {"backend": "stub", "options": {"proposals": {}}}, "rounds": 1, "slots": 1,
        }), encoding="utf-8")
        return load_config(cfg_file)

    opened = loop.Run(config("default"), None)
    need = 8 * max(len(opened.data[s]) for s in ("visible", "hidden", "lockbox"))
    loop.Run(config("fits", cap=need), None)
    assert (tmp_path / "fits" / "run.json").exists()
    with pytest.raises(TaskError, match=rf"max_dist_elements \({need - 1}\).*max_dist_elements: {need}\b"):
        loop.Run(config("too_small", cap=need - 1), None)
    assert not (tmp_path / "too_small" / "run.json").exists()


def test_the_proposer_prompt_states_the_runs_size_budget_at_the_visible_size(tmp_path):
    """Agents learn the per-trial size budget before they write code. It is
    computed from the visible split and the contract options alone."""
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump({
        "schema_version": 1, "label": "exploratory", "run_dir": str(tmp_path / "run"), "task": str(TASK_FILE),
        "contract": {"name": "torch_distribution", "is_discrete": False, "min_scale": 0.05,
                     "max_dist_elements": 100_000},
        "fitter": {"name": "torch_mle", "n_starts": 1},
        "agent": {"backend": "stub", "options": {"proposals": {}}}, "rounds": 1, "slots": 1,
    }), encoding="utf-8")
    run = loop.Run(load_config(cfg_file), None)
    empty_zoo = loop._RoundSnapshot(fits={}, complexities={}, ranking=[], hypotheses={}, params={},
                                    ledger_entries=[], zoo_entries=[])
    prompt = run._prompt("Propose a model.", empty_zoo)
    budget = run.contract.size_budget(len(run.data["visible"]), 1)
    assert budget in prompt
    assert f"this run's {len(run.data['visible']):,} visible trials" in budget


@pytest.mark.slow
def test_an_over_cap_proposal_is_rejected_with_its_size_and_the_repair_prompt_says_so(tmp_path):
    """With 132 visible trials and max_dist_elements 2,000 the budget is 15 elements per trial;
    the two-component 8-D mixture spans 18. The proposer saw the budget, and the rejection
    (in the ledger digest and the repair prompt) names the cap and both sizes."""
    run_dir = tmp_path / "run"
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump({
        "schema_version": 1, "label": "exploratory", "run_dir": str(run_dir), "task": str(TASK_FILE),
        "contract": {"name": "torch_distribution", "is_discrete": False, "min_scale": 0.05,
                     "max_dist_elements": 2000},
        "fitter": {"name": "torch_mle", "n_starts": 1},
        "agent": {"backend": "stub", "options": {"proposals": {
            "round_001/slot_0": str(PROPOSALS_DIR / "mixture_history.py")}}},
        "rounds": 1, "slots": 1,
    }), encoding="utf-8")
    loop.run(load_config(cfg_file))

    reason = {row["call_id"]: row for row in read_jsonl(run_dir / "ledger.jsonl")}["round_001/slot_0"]["reason"]
    assert ("its distributions exceed the run's size cap: they span 2,376 broadcast elements "
            "(18 per trial, over 132 trials), but the cap is 2,000 (15 per trial)") in reason
    initial = (run_dir / "rounds" / "round_001" / "slot_0" / "prompt.md").read_text()
    assert "this run's 132 visible trials" in initial and "**15 broadcast elements**" in initial
    assert reason in (run_dir / "rounds" / "round_001" / "slot_0" / "repair" / "prompt.md").read_text()
