"""The critic stage in the loop: the toy run with the critic on, held-out integrity, and resume."""

import shutil
from dataclasses import replace

import numpy as np
import pytest
from pyprojroot import here

from auto_psych_harness import loop
from auto_psych_harness.agents import AccountLimit, AgentOutcome, StubAgentBackend
from auto_psych_harness.config import SplitConfig, load_config
from auto_psych_harness.critic import CriticReport
from auto_psych_harness.errors import InfrastructureError
from auto_psych_harness.loop import run
from auto_psych_harness.modelfile import MAX_MODEL_BYTES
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
    assert f"[human] * ({cfg.critic.n_bootstrap} + 1) + [rep] * {cfg.critic.n_replicates}" in critic_prompt   # its timing check uses the run's count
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


def interrupt(monkeypatch, name, times, exc=KeyboardInterrupt):
    """Make ``Run.<name>`` stop (as Ctrl-C or a preemption would, or with ``exc``) its first
    ``times`` calls."""
    original = getattr(loop.Run, name)
    calls = {"n": 0}

    def interrupted(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= times:
            raise exc(f"interrupted in {name}")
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
    # The next round's critic runs as usual: the stub writes nothing for it and round 1 left no
    # statistics to carry over, so it is scored and fails for having none.
    assert critic_record(cfg, 2)["reason"] == "the critic wrote no statistics"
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


def write_stats(directory, **bodies):
    """``stat_<name>.py`` files in ``directory``, each returning ``body`` from ``test_statistic``."""
    directory.mkdir()
    for name, body in bodies.items():
        (directory / f"stat_{name}.py").write_text(
            f"DESCRIPTION = 'd'\ndef test_statistic(df):\n    return {body}\n")
    return directory


def test_a_critic_whose_every_statistic_errors_fails_for_the_round_and_proposers_hear_nothing(cfg, tmp_path):
    # As in a real run: integer arithmetic on a column of strings raises in every statistic.
    stats = write_stats(tmp_path / "broken", digits="float((df['stimulus'].to_numpy() % 10).mean())",
                        boom="1 / 0")
    backend = Recording(stub(cfg, **{"round_001/critic": stats}))
    run(cfg, backend=backend)   # its one repair call writes nothing, so the statistics still fail
    assert backend.call_ids.count("round_001/critic/repair") == 1
    record = critic_record(cfg, 1)
    assert record["status"] == "failed" and record["before_repair"]["status"] == "failed"
    assert record["reason"].startswith("none of the critic's 2 statistics could be computed")
    assert "stat_boom: ZeroDivisionError" in record["reason"]
    errors = {name: res.error for name, res in results(record).items()}   # the report is kept
    assert "TypeError" in errors["stat_digits"] and "ZeroDivisionError" in errors["stat_boom"]
    log = (cfg.run_dir / "run.log").read_text()
    assert "round 001 critic repair agent_status=completed reason=none of the critic's 2 statistics" in log
    assert "round 001 critic failed reason=none of the critic's 2 statistics" in log
    assert "round 001 critic ok" not in log
    assert "Failed statistics" in (cfg.run_dir / "rounds/round_001/critic/critiques.md").read_text()
    for call_id in ("round_001/slot_0", "round_001/slot_1", "round_001/slot_2"):
        assert MISFITS not in prompt(cfg, call_id)


def test_the_next_critic_sees_the_errors_of_a_critique_whose_every_statistic_failed(cfg, tmp_path):
    stats = write_stats(tmp_path / "broken", boom="1 / 0")
    run(cfg, backend=stub(cfg, **{"round_001/critic": stats}))
    ws = cfg.run_dir / "rounds/round_002/critic/workspace"
    previous = CriticReport.from_record(read_json(ws / "previous_results.json"))
    assert [(r.name, r.error.split(":")[0]) for r in previous.results] == [("stat_boom", "ZeroDivisionError")]
    assert not list(ws.glob("stat_*.py"))   # a failed statistic is not carried over


def test_the_configured_per_statistic_time_limit_is_enforced_and_told_to_the_critic(cfg, tmp_path):
    cfg = replace(cfg, critic=replace(cfg.critic, per_stat_timeout_s=0.3))
    stats = write_stats(tmp_path / "slow", slow="__import__('time').sleep(0.01) or 0.0",
                        yes="float(df['choice'].mean())")
    run(cfg, backend=stub(cfg, **{"round_001/critic": stats}))
    record = critic_record(cfg, 1)
    assert results(record)["stat_slow"].error == "statistic exceeded time limit of 0.3 s"
    assert not results(record)["stat_yes"].error
    assert "time limit (`0.3` s" in prompt(cfg, "round_001/critic")


def test_a_critic_with_some_failed_statistics_is_ok_and_the_log_counts_the_failures(cfg, tmp_path):
    stats = write_stats(tmp_path / "some", yes="float(df['choice'].mean())", boom="1 / 0")
    backend = Recording(stub(cfg, **{"round_001/critic": stats}))
    run(cfg, backend=backend)
    assert critic_record(cfg, 1)["status"] == "ok" and "before_repair" not in critic_record(cfg, 1)
    assert not [c for c in backend.call_ids if c.endswith("/repair") and "critic" in c]   # no repair call
    log = (cfg.run_dir / "run.log").read_text()
    assert "round 001 critic ok stats=2 computed=1 failed=1 significant=" in log
    assert "critic repair" not in log


def test_a_critic_that_writes_no_statistics_fails_for_the_round(cfg):
    proposals = {k: v for k, v in cfg.agent.options["proposals"].items() if k != "round_001/critic"}
    backend = Recording(StubAgentBackend(proposals))
    run(cfg, backend=backend)
    assert backend.call_ids.count("round_001/critic/repair") == 1   # which writes nothing either
    record = critic_record(cfg, 1)
    assert record["status"] == "failed" and record["reason"] == "the critic wrote no statistics"
    assert "You wrote no `stat_*.py` file" in prompt(cfg, "round_001/critic/repair")


def test_a_critic_none_of_whose_statistics_computed_is_repaired_once_and_then_ok(cfg, tmp_path):
    broken = write_stats(tmp_path / "broken", boom="1 / 0", slow="__import__('time').sleep(0.05) or 0.0")
    fixed = write_stats(tmp_path / "fixed", boom="float(df['choice'].mean())")
    cfg = replace(cfg, critic=replace(cfg.critic, per_stat_timeout_s=0.5))
    backend = Recording(stub(cfg, **{"round_001/critic": broken, "round_001/critic/repair": fixed}))
    run(cfg, backend=backend)
    calls = {c.call_id: c for c in backend.calls}
    assert backend.call_ids.count("round_001/critic/repair") == 1
    assert calls["round_001/critic/repair"].workspace == calls["round_001/critic"].workspace   # its files stay
    # The repair prompt gives each statistic's error and the rule, then the original prompt.
    repair_prompt = prompt(cfg, "round_001/critic/repair")
    assert "- `stat_boom`: ZeroDivisionError: division by zero" in repair_prompt
    assert "- `stat_slow`: statistic exceeded time limit of 0.5 s" in repair_prompt
    assert repair_prompt.rstrip().endswith(prompt(cfg, "round_001/critic").rstrip())
    record = critic_record(cfg, 1)
    assert record["status"] == "ok" and record["attempts"] == 1
    assert not results(record)["stat_boom"].error and results(record)["stat_slow"].error
    before = record["before_repair"]
    assert before["status"] == "failed" and before["attempts"] == 1
    assert before["reason"].startswith("none of the critic's 2 statistics could be computed")
    assert {r["name"]: r["error"].split(":")[0] for r in before["report"]["results"]} == {
        "stat_boom": "ZeroDivisionError", "stat_slow": "statistic exceeded time limit of 0.5 s"}
    log = (cfg.run_dir / "run.log").read_text()
    assert log.index("round 001 critic repair agent_status=completed reason=none of the critic's 2") < log.index(
        "round 001 critic ok stats=2 computed=1 failed=1")
    assert "round 001 critic failed" not in log
    assert "round_001/critic/repair" in [r["call_id"] for r in read_jsonl(cfg.run_dir / "token_usage.jsonl")]
    assert "stat_boom" in (cfg.run_dir / "rounds/round_001/critic/critiques.md").read_text()
    for call_id in ("round_001/slot_0", "round_001/slot_1", "round_001/slot_2"):
        assert MISFITS in prompt(cfg, call_id)
    cdir = cfg.run_dir / "rounds/round_001/critic"
    assert not list(cdir.rglob("evaluating.json")) and not (cdir / "before_repair.json").exists()


def test_a_critic_that_wrote_no_statistics_can_write_them_in_its_repair(cfg, tmp_path):
    proposals = {k: v for k, v in cfg.agent.options["proposals"].items() if k != "round_001/critic"}
    run(cfg, backend=StubAgentBackend({**proposals, "round_001/critic/repair": TOY / "critic_stats"}))
    record = critic_record(cfg, 1)
    assert record["status"] == "ok" and "stat_z_effect" in results(record)
    assert record["before_repair"]["reason"] == "the critic wrote no statistics"


def test_the_critic_repair_call_is_under_the_budget(cfg, tmp_path):
    from test_spend import PricedStubBackend

    stats = write_stats(tmp_path / "broken", boom="1 / 0")
    cfg = replace(cfg, budget_usd=0.50)
    backend = PricedStubBackend(stub(cfg, **{"round_001/critic": stats}), cost_per_call=0.30)
    # The critic spent $0.30; its repair, estimated at $0.30, would bring the total over $0.50.
    with pytest.raises(InfrastructureError, match="budget"):
        run(cfg, backend=backend)
    assert backend.calls == ["round_001/critic"]
    cdir = cfg.run_dir / "rounds/round_001/critic"
    assert not (cdir / "critic.json").exists() and not (cdir / "repair/agent.json").exists()


def test_an_interrupted_repair_scoring_runs_again_without_rescoring_or_recalling_the_critic(cfg, tmp_path,
                                                                                         monkeypatch):
    broken = write_stats(tmp_path / "broken", boom="1 / 0")
    fixed = write_stats(tmp_path / "fixed", boom="float(df['choice'].mean())")
    original = loop.Run._evaluate_critic
    calls = {"n": 0}

    def second_call_interrupted(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:   # the repair's scoring
            raise KeyboardInterrupt("interrupted while scoring the repair")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(loop.Run, "_evaluate_critic", second_call_interrupted)
    backend = Recording(stub(cfg, **{"round_001/critic": broken, "round_001/critic/repair": fixed}))
    run_until_done(cfg, backend, stops=1)
    assert backend.call_ids.count("round_001/critic") == 1
    assert backend.call_ids.count("round_001/critic/repair") == 1
    record = critic_record(cfg, 1)
    assert record["status"] == "ok" and record["attempts"] == 2
    assert record["before_repair"]["attempts"] == 1   # the first scoring was not run again
    assert "ZeroDivisionError" in record["before_repair"]["report"]["results"][0]["error"]
    assert (cfg.run_dir / "run.log").read_text().count("round 001 critic repair") == 1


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


@pytest.mark.parametrize("outcome", [
    AgentOutcome(status="limit", limit=AccountLimit(waitable=True, resets_at="2026-12-10T22:00:00Z")),
    AgentOutcome(status="error", detail="the CLI crashed"),
], ids=["limit", "error"])
def test_a_critic_agent_limit_or_error_is_infrastructure_and_a_resume_calls_it_again(cfg, outcome):
    with pytest.raises(InfrastructureError, match="round_001/critic"):
        run(cfg, backend=Recording(stub(cfg), outcome_at={"round_001/critic": outcome}))
    cdir = cfg.run_dir / "rounds/round_001/critic"
    assert not (cdir / "agent.json").exists() and not (cdir / "critic.json").exists()
    backend = Recording(stub(cfg))
    run(cfg, backend=backend)
    assert backend.call_ids.count("round_001/critic") == 1
    assert critic_record(cfg, 1)["status"] == "ok"


def _visible_job_fails(original):
    def fails(self, model_path, entry_id, split, **kwargs):
        if split == "visible":
            return {"status": "model_failure", "detail": "BOOM in the incumbent"}
        return original(self, model_path, entry_id, split, **kwargs)
    return fails


def _visible_job_predicts_out_of_range(original):
    def invalid(self, model_path, entry_id, split, **kwargs):
        result = original(self, model_path, entry_id, split, **kwargs)
        if split == "visible":
            result["predictions"]["visible"] = [np.full(np.shape(row), 1.5) for row in result["predictions"]["visible"]]
        return result
    return invalid


@pytest.mark.parametrize("breaks, reason", [
    (_visible_job_fails, "the incumbent failed while predicting the visible trials: BOOM"),
    (_visible_job_predicts_out_of_range, "the incumbent's predictions for the visible trials are invalid"),
], ids=["fails", "invalid"])
def test_an_incumbent_that_cannot_predict_the_visible_trials_fails_the_critic_stage(cfg, monkeypatch, breaks,
                                                                                    reason):
    monkeypatch.setattr(loop.Run, "_run_job", breaks(loop.Run._run_job))
    backend = Recording(stub(cfg))
    summary = run(cfg, backend=backend)
    assert summary["selected"] == "round_001__slot_0"
    for r in (1, 2):
        record = critic_record(cfg, r)
        assert record["status"] == "failed" and record["reason"].startswith(reason)
        assert not (cfg.run_dir / f"rounds/round_{r:03d}/critic/replicates.json").exists()
        assert not (cfg.run_dir / f"rounds/round_{r:03d}/critic/replicating.json").exists()
    assert not any(c.endswith("/critic") for c in backend.call_ids)   # no replicates, no critic call
    for p in cfg.run_dir.glob("rounds/*/slot_*/**/prompt.md"):
        assert MISFITS not in p.read_text(), p


def test_an_unreadable_statistic_file_fails_the_critic_stage(cfg, tmp_path):
    stats = tmp_path / "huge"
    stats.mkdir()
    (stats / "stat_huge.py").write_text("DESCRIPTION = 'd'\n" + "#" * MAX_MODEL_BYTES)
    run(cfg, backend=stub(cfg, **{"round_001/critic": stats}))
    record = critic_record(cfg, 1)
    assert record["status"] == "failed" and record["attempts"] == 1
    assert "stat_huge.py is larger than" in record["reason"]
    assert MISFITS not in prompt(cfg, "round_001/slot_0")


@pytest.mark.parametrize("phase, marker", [("_evaluate_critic", "evaluating.json"),
                                           ("_visible_replicates", "replicating.json")])
def test_an_infrastructure_error_in_a_critic_step_removes_its_marker_and_costs_no_attempt(cfg, monkeypatch,
                                                                                          phase, marker):
    interrupt(monkeypatch, phase, times=1, exc=InfrastructureError)
    with pytest.raises(InfrastructureError, match=phase):
        run(cfg, backend=stub(cfg))
    cdir = cfg.run_dir / "rounds/round_001/critic"
    assert not (cdir / marker).exists() and not (cdir / "critic.json").exists()
    run(cfg, backend=stub(cfg))
    record = critic_record(cfg, 1)
    assert record["status"] == "ok" and record["attempts"] == 1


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
