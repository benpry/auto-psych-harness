"""The critic stage in the loop: the toy run with the critic on, held-out integrity, and resume."""

import shutil
from dataclasses import replace

import numpy as np
import pytest
from pyprojroot import here

from auto_psych_harness import loop
from auto_psych_harness.agents import StubAgentBackend
from auto_psych_harness.config import SplitConfig, load_config
from auto_psych_harness.critic import CriticReport
from auto_psych_harness.loop import run
from auto_psych_harness.records import read_json, read_jsonl, read_table

from test_loop import Recording, held_out_traces, sentinels

pytestmark = pytest.mark.slow  # every test runs the loop, spawning model and statistic workers

TOY = here("examples/toy_binary")
MISFITS = "Where the best model misfits the visible data"


@pytest.fixture
def cfg(tmp_path):
    return replace(load_config(TOY / "config_critic.yaml"), run_dir=tmp_path / "run")


def stub(cfg, **extra):
    return StubAgentBackend({**cfg.agent.options["proposals"], **extra})


def critic_record(cfg, r):
    return read_json(cfg.run_dir / f"rounds/round_{r:03d}/critic/critic.json")


def results(record):
    return {res.name: res for res in CriticReport.from_record(record["report"]).results}


def prompt(cfg, call_id):
    return (cfg.run_dir / "rounds" / call_id / "prompt.md").read_text()


def critic_calls(cfg):
    return [r["call_id"] for r in read_jsonl(cfg.run_dir / "token_usage.jsonl") if r["call_id"].endswith("/critic")]


def test_the_toy_runs_end_to_end_with_the_critic_on(cfg):
    summary = run(cfg)
    assert summary["selected"] == "round_001__slot_0"
    first = critic_record(cfg, 1)
    incumbent = read_json(cfg.run_dir / "rounds/round_001/round_complete.json")["incumbent_before"]
    assert first["status"] == "ok" and first["incumbent"] == incumbent == "seed__bias"
    z = results(first)["stat_z_effect"]
    assert z.significant and abs(z.gap_human_sds) > 3   # the seeds ignore z; people do not
    # The critic saw the incumbent's description and visible data with its replicates.
    critic_prompt = prompt(cfg, "round_001/critic")
    assert "seed__bias" in critic_prompt and "fixed rate" in critic_prompt
    ws = cfg.run_dir / "rounds/round_001/critic/workspace"
    assert len(list((ws / "data/replicates").glob("rep_*.jsonl"))) == 100
    assert (cfg.run_dir / "rounds/round_001/critic/critiques.md").read_text().count("stat_") >= 2
    # Every round-1 proposer prompt carries the misfits, largest first, with their numbers.
    for call_id in ("round_001/slot_0", "round_001/slot_1", "round_001/slot_2", "round_001/slot_2/repair"):
        text = prompt(cfg, call_id)
        section = text[text.index(MISFITS):]
        assert section.index("stat_z_effect") < section.index("stat_yes_rate")
        assert f"{z.gap_human_sds:+.2f}" in section and f"{z.human_value:.4g}" in section
    # Round 2: nothing new from the stub critic, so round 1's statistics carry over and are
    # scored against the new incumbent, which models z.
    second = critic_record(cfg, 2)
    assert second["status"] == "ok" and second["incumbent"] == "round_001__slot_0"
    assert set(results(second)) == {"stat_yes_rate", "stat_z_effect"}
    assert abs(results(second)["stat_z_effect"].gap_human_sds) < abs(z.gap_human_sds)
    assert (cfg.run_dir / "rounds/round_002/critic/workspace/previous_results.json").exists()
    assert critic_calls(cfg) == ["round_001/critic", "round_002/critic"]


def test_with_the_critic_off_there_is_no_critic_stage(cfg):
    off = replace(cfg, critic=replace(cfg.critic, enabled=False))
    backend = Recording(stub(off))
    run(off, backend=backend)
    assert not list(off.run_dir.glob("rounds/*/critic"))
    assert not any(c.endswith("/critic") for c in backend.call_ids)
    assert MISFITS not in prompt(off, "round_001/slot_0")


def critic_and_prompt_texts(cfg):
    """Every file of every critic stage (workspace, prompt, records, replicates) and every
    proposer prompt, as text."""
    for f in sorted(cfg.run_dir.glob("rounds/*/critic/**/*")):
        if f.is_file():
            yield f, f.read_bytes().decode("utf-8", errors="ignore")
    for f in sorted(cfg.run_dir.glob("rounds/*/slot_*/**/prompt.md")):
        yield f, f.read_text()


def test_critic_inputs_records_and_proposer_prompts_hold_no_held_out_data(cfg):
    run(cfg)
    held_out = {name: sentinels(cfg, name) for name in ("hidden", "lockbox")}
    texts = list(critic_and_prompt_texts(cfg))
    assert any(f.name == "rep_0000.jsonl" for f, _ in texts) and any(f.name == "critic.json" for f, _ in texts)
    for path, text in texts:
        for name, split in held_out.items():
            leaked = held_out_traces(text, split)
            assert not leaked, f"{path} holds {name} data: {leaked[:3]}"
    split = read_json(cfg.run_dir / "split.json")["groups"]
    visible = {g for g, s in split.items() if s == "visible"}
    for ws in cfg.run_dir.glob("rounds/*/critic/workspace"):
        assert set(read_table(ws / "data/visible.jsonl")["stimulus"]) == visible
        for rep in (ws / "data/replicates").glob("rep_*.jsonl"):
            assert set(read_table(rep)["stimulus"]) == visible


SENTINEL_TEXT = "HELDOUT-SENTINEL-4471"
SENTINEL_NUMBER = 987654.321


def _sentinel_task(tmp_path):
    """The toy task with two columns no model reads, set only on held-out rows: a string
    sentinel and a numeric one. ``split_col`` fixes the split, so the sentinels sit on the
    hidden and lockbox groups and nowhere else."""
    task = tmp_path / "sentinel_task.py"
    task.write_text(f"""
import importlib.util
spec = importlib.util.spec_from_file_location("toy_base", {str(TOY / "task.py")!r})
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class SentinelToy(base.ToyBinaryTask):
    def load_data(self):
        df = super().load_data()
        stims = sorted(df["stimulus"].unique())
        split = {{s: ("visible" if i < 24 else "hidden" if i < 32 else "lockbox") for i, s in enumerate(stims)}}
        df["split_col"] = df["stimulus"].map(split)
        held_out = df["split_col"] != "visible"
        df["tag"] = ["{SENTINEL_TEXT}" if h else "visible" for h in held_out]
        df["marker"] = [{SENTINEL_NUMBER} if h else 0.0 for h in held_out]
        return df


TASK = SentinelToy()
""")
    return task


def test_a_sentinel_only_in_held_out_data_never_reaches_a_statistic_the_critic_or_a_prompt(cfg, tmp_path):
    stats = tmp_path / "stats"
    stats.mkdir()
    for f in (TOY / "critic_stats").glob("stat_*.py"):
        (stats / f.name).write_bytes(f.read_bytes())
    (stats / "stat_sentinel.py").write_text(
        "DESCRIPTION = 'rows carrying a held-out sentinel'\n"
        "def test_statistic(df):\n"
        f"    text = df['tag'].astype(str).str.contains('SENTINEL').sum()\n"
        f"    return float(text + (df['marker'] != 0).sum())\n")
    sentinel_cfg = replace(cfg, task=_sentinel_task(tmp_path), split=SplitConfig(strategy="column", column="split_col"))
    run(sentinel_cfg, backend=stub(sentinel_cfg, **{"round_001/critic": stats}))
    for r in (1, 2):
        sentinel = results(critic_record(sentinel_cfg, r))["stat_sentinel"]
        assert not sentinel.error
        # Zero on the human data, on every replicate and on every bootstrap resample.
        assert (sentinel.human_value, sentinel.model_mean, sentinel.model_sd, sentinel.human_boot_sd) == (0, 0, 0, 0)
    texts = list(critic_and_prompt_texts(sentinel_cfg))
    assert texts
    for path, text in texts:
        assert SENTINEL_TEXT not in text and "987654" not in text, path


def interrupt(monkeypatch, name, times):
    """Make ``Run.<name>`` stop (as Ctrl-C or a preemption would) its first ``times`` calls."""
    original = getattr(loop.Run, name)
    calls = {"n": 0}

    def interrupted(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= times:
            raise KeyboardInterrupt(f"interrupted in {name}")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(loop.Run, name, interrupted)


def run_until_done(cfg, backend, stops):
    for _ in range(stops):
        with pytest.raises(KeyboardInterrupt):
            run(cfg, backend=backend)
    return run(cfg, backend=backend)


def test_an_interrupted_critic_evaluation_runs_again_once_without_a_second_agent_call(cfg, monkeypatch):
    interrupt(monkeypatch, "_evaluate_critic", times=1)
    backend = Recording(stub(cfg))
    run_until_done(cfg, backend, stops=1)
    record = critic_record(cfg, 1)
    assert record["status"] == "ok" and record["attempts"] == 2
    assert "stat_z_effect" in results(record)
    assert backend.call_ids.count("round_001/critic") == 1
    assert critic_calls(cfg) == ["round_001/critic", "round_002/critic"]   # charged once
    assert not (cfg.run_dir / "rounds/round_001/critic/evaluating.json").exists()


@pytest.mark.parametrize("phase, agent_called", [("_evaluate_critic", True), ("_visible_replicates", False)])
def test_a_critic_stage_interrupted_twice_is_given_up_for_the_round_and_recorded(cfg, monkeypatch, phase,
                                                                                agent_called):
    interrupt(monkeypatch, phase, times=2)
    backend = Recording(stub(cfg))
    summary = run_until_done(cfg, backend, stops=2)
    assert summary["selected"] == "round_001__slot_0"
    record = critic_record(cfg, 1)
    assert record["status"] == "unfinished" and record["attempts"] == 2
    assert "did not finish" in record["reason"]
    assert MISFITS not in prompt(cfg, "round_001/slot_0")
    assert backend.call_ids.count("round_001/critic") == (1 if agent_called else 0)
    assert critic_calls(cfg).count("round_001/critic") == (1 if agent_called else 0)
    assert critic_record(cfg, 2)["status"] == "ok"   # the next round's critic runs as usual
    assert read_json(cfg.run_dir / "rounds/round_001/round_complete.json")["round"] == 1


def test_a_critic_that_writes_too_many_statistics_fails_for_the_round(cfg, tmp_path):
    stats = tmp_path / "many"
    stats.mkdir()
    for i in range(13):
        (stats / f"stat_{i:02d}.py").write_text("DESCRIPTION = 'd'\ndef test_statistic(df):\n    return 0.0\n")
    run(cfg, backend=stub(cfg, **{"round_001/critic": stats}))
    record = critic_record(cfg, 1)
    assert record["status"] == "failed" and "13" in record["reason"]
    assert MISFITS not in prompt(cfg, "round_001/slot_0")


class RemovesItsWorkspace:
    """A critic agent that writes its statistics and then deletes its own workspace."""

    name = "removes-workspace"

    def __init__(self, inner):
        self.inner = inner

    def run(self, call):
        outcome = self.inner.run(call)
        if call.call_id == "round_001/critic":
            shutil.rmtree(call.workspace)
        return outcome


def test_a_critic_that_removes_its_workspace_fails_for_the_round_at_once(cfg):
    summary = run(cfg, backend=RemovesItsWorkspace(stub(cfg)))   # no crash, no resume needed
    assert summary["selected"] == "round_001__slot_0"
    record = critic_record(cfg, 1)
    assert record["status"] == "failed" and record["attempts"] == 1
    assert "not a directory" in record["reason"]
    assert not (cfg.run_dir / "rounds/round_001/critic/evaluating.json").exists()
    assert MISFITS not in prompt(cfg, "round_001/slot_0")


def test_replicates_come_from_the_incumbents_visible_fit_at_its_stored_draws(cfg, monkeypatch):
    jobs = []
    original = loop.run_job

    def spy(job, *args, **kwargs):
        jobs.append(job)
        return original(job, *args, **kwargs)

    monkeypatch.setattr(loop, "run_job", spy)
    loop_run = loop.Run(cfg, stub(cfg))
    loop_run.seed_zoo()
    jobs.clear()
    reps = loop_run._visible_replicates(loop_run.zoo.get("seed__logistic_x"), 1)
    (job,) = jobs
    assert set(job.predict) == {"visible"}
    assert job.draws == loop_run.zoo.get("seed__logistic_x").fit().draws
    assert sum(step.n for step in job.predict["visible"]) == len(loop_run.visible_rows) == reps.shape[1]
    assert job.train is loop_run.data["visible"]
    assert reps.shape[0] == cfg.critic.n_replicates and set(np.unique(reps)) <= {0, 1}
