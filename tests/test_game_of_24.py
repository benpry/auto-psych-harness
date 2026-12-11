"""The Game-of-24 example: its task on the synthetic fixture, the loop end to end with stub agents,
and parity with think-aloud on the real data (skipped when the data are absent)."""

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from pyprojroot import here

from auto_psych_harness.config import load_config
from auto_psych_harness.contracts import get_contract
from auto_psych_harness.families import get_family
from auto_psych_harness.fitting import get_fitter
from auto_psych_harness.ledger import Ledger
from auto_psych_harness.loop import run
from auto_psych_harness.task import copy_task_code, load_task, model_data, reveal_steps

pytest.importorskip("jax")

EXAMPLE = here("examples/game_of_24")
SEEDS = ("bfs", "dfs", "best_first", "backward_subgoal", "plan_until_habit", "value_tree_search", "capacity_limited")
REAL = Path(os.environ.get("GAME24_TRACES") or EXAMPLE / "data" / "traces.jsonl")
REFERENCE = Path(os.environ.get("GAME24_PARITY_REFERENCE") or REAL.parent / "parity_reference.json")
needs_real = pytest.mark.skipif(
    not (REAL.exists() and REFERENCE.exists()),
    reason=f"the real Game-of-24 traces ({REAL}) or think-aloud's parity reference ({REFERENCE}) are absent; "
           "see examples/game_of_24/README.md")


@pytest.fixture(scope="module")
def task():
    return load_task(EXAMPLE / "task_synthetic.py")


@pytest.fixture(scope="module")
def rows(task):
    return task.load_data()


def lib():
    sys.path.insert(0, str(EXAMPLE))
    import g24_history
    import g24_sequence
    return g24_history, g24_sequence


def test_one_row_per_scored_step_with_a_valid_response(task, rows):
    assert list(rows.columns) == ["problem", "trace", "t", "start", "action", "response", "n_steps"]
    assert task.response_derived_columns == ("action", "n_steps")
    traces = [json.loads(line) for line in (EXAMPLE / "synthetic" / "traces.jsonl").read_text().splitlines()]
    assert len(rows) == sum(len(t["steps"]) for t in traces)
    assert (rows.groupby("trace")["t"].apply(lambda t: list(t) == list(range(len(t))))).all()
    data = model_data(task, rows)
    sizes = get_family("sequential_step").prediction_sizes(data.context, len(data))
    assert get_family("sequential_step").valid_responses(data.y, sizes).all()


def test_responses_index_the_observed_action_among_the_candidates_harness_builds(task, rows):
    g24_history, g24_sequence = lib()
    for trace, part in list(rows.groupby("trace"))[:5]:
        snapshot = g24_history.Snapshot(tuple(json.loads(part["start"].iloc[0])), 24)
        for action_json, (index, _) in zip(part["action"], part["response"]):
            action = g24_sequence.decode_action(json.loads(action_json))
            history = g24_history.History.candidates([snapshot], 24)
            assert history.actions[0] == g24_sequence.candidate_actions(snapshot)
            assert history.actions[0][index] == action
            snapshot.observe(action)


def test_an_action_off_the_candidates_gets_the_last_index_and_one_more_lapse_action():
    _, g24_sequence = lib()
    traces = [{"trace": "x", "start": [1, 2, 3, 4], "steps": [
        {"action": {"type": "move", "state": [3, 3, 4]}, "n_legal": 17, "legal": False},
        {"action": {"type": "other", "kind": "unparseable_operation"}, "n_legal": 0, "legal": False},
        {"action": {"type": "explore", "from": [1, 2, 3, 4], "op": [1, "+", 2]}, "n_legal": 18, "legal": True}]}]
    rows = g24_sequence.trace_rows(traces)
    assert list(rows["t"]) == [0, 1] and list(rows["n_steps"]) == [3, 3]
    n_candidates = len(g24_sequence.candidate_actions(g24_history_snapshot((1, 2, 3, 4))))
    assert rows["response"].iloc[0] == (n_candidates, 18)
    assert rows["response"].iloc[1][1] == 18


def g24_history_snapshot(start):
    g24_history, _ = lib()
    return g24_history.Snapshot(start, 24)


def test_a_held_out_context_holds_only_earlier_steps(task, rows):
    held = rows[rows["problem"] == sorted(rows["problem"].unique())[0]].reset_index(drop=True)
    for step in reveal_steps(task, held):
        sequence = step.context["sequence"]
        for k, t in sequence.trials:
            assert len(sequence.traces[k].steps) == t
            assert sequence.traces[k].n_steps is None   # a trace's length would tell how long it goes on


def test_a_context_refuses_a_history_with_a_gap(rows):
    _, g24_sequence = lib()
    trace = rows[rows["trace"] == rows["trace"].iloc[0]]
    with pytest.raises(ValueError, match="lacks steps"):
        g24_sequence.make_context(trace.iloc[[3]].drop(columns=["response", "action", "n_steps"]), trace.iloc[:2])


def test_task_code_is_copied_without_data_or_generators(tmp_path):
    code = copy_task_code(EXAMPLE / "task.py", tmp_path / "code", "sequential_step")
    copied = {p.name for p in code.dir.iterdir()}
    assert {"task.py", "g24_game.py", "g24_library.py", "g24_vectorized.py", "g24_sequence.py", "g24_arrays.py",
            "g24_history.py", "g24_policy.py", "g24_task.py", "g24_heuristics.py", "g24_subgoals.py",
            "g24_params.py"} <= copied
    assert not copied & {"generate_synthetic.py", "export_traces.py", "traces.jsonl"}


def test_the_real_task_points_at_its_data_by_environment(monkeypatch, tmp_path):
    task = load_task(EXAMPLE / "task.py")
    monkeypatch.setenv("GAME24_TRACES", str(tmp_path / "nothing.jsonl"))
    with pytest.raises(FileNotFoundError, match="GAME24_TRACES"):
        task.load_data()


def test_the_real_config_uses_think_alouds_problem_split():
    cfg = yaml.safe_load((EXAMPLE / "config.yaml").read_text())
    assert cfg["split"]["strategy"] == "values" and cfg["split"]["by"] == "problem"
    assert len(cfg["split"]["hidden_values"]) == len(cfg["split"]["lockbox_values"]) == 40


@pytest.mark.slow
def test_the_synthetic_example_runs_end_to_end_with_stub_agents(tmp_path):
    cfg = replace(load_config(EXAMPLE / "config_synthetic.yaml"), run_dir=tmp_path / "run")
    summary = run(cfg)
    ledger = {e["call_id"]: e for e in Ledger(cfg.run_dir / "ledger.jsonl").entries()}
    seeds = [e for e in ledger.values() if e["round"] == 0]
    assert len(seeds) == len(SEEDS) and all(e["outcome"] == "admitted" for e in seeds)
    assert ledger["round_001/slot_0"]["outcome"] == "admitted"
    assert "duplicate of seed__best_first" in ledger["round_001/slot_1"]["reason"]
    assert "largest_number" in ledger["round_001/slot_2"]["reason"]
    lockbox = json.loads((cfg.run_dir / "final" / "lockbox.json").read_text())
    assert summary["selected"] in json.dumps(lockbox)


# ---------------------------------------------------------------------------
# Parity with think-aloud on the real data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real():
    """The real task's splits (think-aloud's problem split at seed 0, from config.yaml), the
    visible ModelData, each held-out split's reveal steps, and think-aloud's reference numbers."""
    old = os.environ.get("GAME24_TRACES")
    os.environ["GAME24_TRACES"] = str(REAL)
    try:
        task = load_task(EXAMPLE / "task.py")
        df = task.load_data()
    finally:
        if old is None:
            os.environ.pop("GAME24_TRACES")
        else:
            os.environ["GAME24_TRACES"] = old
    split = yaml.safe_load((EXAMPLE / "config.yaml").read_text())["split"]
    part = np.where(df["problem"].isin(split["lockbox_values"]), "lockbox",
                    np.where(df["problem"].isin(split["hidden_values"]), "hidden", "visible"))
    rows = {s: df[part == s].reset_index(drop=True) for s in ("visible", "hidden", "lockbox")}
    reference = json.loads(REFERENCE.read_text())
    assert reference["split_seed"] == 0 and reference["lapse"] == get_family("sequential_step").lapse
    return {"task": task, "rows": rows, "visible": model_data(task, rows["visible"]),
            "steps": {s: reveal_steps(task, rows[s]) for s in ("hidden", "lockbox")}, "reference": reference}


def _pointwise(model, params, real):
    """Every trial's log-likelihood as the harness scores it: visible trials from the visible
    context, held-out trials step by step."""
    fam = get_family("sequential_step")
    out = {}
    visible = real["visible"]
    sizes = fam.prediction_sizes(visible.context, len(visible))
    out["visible"] = fam.log_prob(visible.y, fam.check_prediction(model.predict(params, visible.context,
                                                                                len(visible)), sizes), sizes, {})
    for split, steps in real["steps"].items():
        y = real["rows"][split]["response"].to_numpy()
        ll = np.zeros(len(y))
        for step in steps:
            sizes = fam.prediction_sizes(step.context, step.n)
            prediction = fam.check_prediction(model.predict(params, step.context, step.n), sizes)
            ll[step.index] = fam.log_prob(y[step.index], prediction, sizes, {})
        out[split] = ll
    return out


@needs_real
@pytest.mark.slow
@pytest.mark.parametrize("name", SEEDS)
def test_pointwise_log_likelihood_matches_think_aloud_at_its_fitted_parameters(name, real):
    reference = real["reference"]["seeds"][name]
    model = get_contract("sequential_step").validate(EXAMPLE / "seeds" / "sequential_step" / f"{name}.py",
                                                     real["visible"], get_family("sequential_step"))
    got = _pointwise(model, dict(zip(model.param_names, reference["params"])), real)
    worst = 0.0
    for split, ll in got.items():
        rows = real["rows"][split]
        want = np.array([reference["pointwise"][int(tr)][t] for tr, t in zip(rows["trace"], rows["t"])])
        worst = max(worst, float(np.abs(ll - want).max()))
    print(f"\n{name}: {sum(len(v) for v in got.values())} steps, max |harness - think-aloud| = {worst:.3g}")
    assert worst <= 1e-8


# (parameter, held-out score) absolute tolerances. Six seeds (2026-12-10, jax 0.12.1, scipy 1.18.1)
# reach parameters within 1.1e-8 of think-aloud's and held-out scores within 2.4e-6 nats, so the
# default is 1e-6 and 1e-5. capacity_limited fits on a flat ridge (spare_capacity and
# beta_overflow at their bounds): its in-sample fit agrees to 1e-9 nats, but last-bit differences
# in the objective stop L-BFGS-B elsewhere on the ridge, 4e-5 away in log10_op_temperature, and the
# held-out score differs by 0.0126 nats. Under think-aloud's own versions (jax 0.12.0.1, numpy
# 2.4.4, scipy 1.17.1) the gap is 5.2e-10, so the residual is the environment, not the port.
HELD_OUT_TOLERANCE = {"capacity_limited": (1e-4, 0.03)}


@needs_real
@pytest.mark.slow
@pytest.mark.parametrize("name", SEEDS)
def test_held_out_log_likelihood_matches_think_aloud_after_fitting(name, real):
    """Fitted on the same visible traces with the same seed, the harness reaches think-aloud's
    optimum and its held-out score, within the per-seed bounds in ``HELD_OUT_TOLERANCE``."""
    reference = real["reference"]["seeds"][name]["fit"]
    fam = get_family("sequential_step")
    model = get_contract("sequential_step").validate(EXAMPLE / "seeds" / "sequential_step" / f"{name}.py",
                                                     real["visible"], fam)
    fit = get_fitter("jax_mle_screened").fit(model, real["visible"], seed=real["reference"]["fit_seed"])
    params = [fit.params[n] for n in model.param_names]
    hidden = _pointwise(model, fit.params, {**real, "steps": {"hidden": real["steps"]["hidden"]}})["hidden"]
    want = float(np.sum(reference["hidden_per_trace"]))
    gap = float(hidden.sum() - want)
    print(f"\n{name}: params {params} vs {reference['params']}; hidden score {hidden.sum():.10f} vs {want:.10f} "
          f"(gap {gap:.3g}); train {fit.train_loglik:.10f} vs {reference['train']:.10f}")
    params_atol, held_out_atol = HELD_OUT_TOLERANCE.get(name, (1e-6, 1e-5))
    np.testing.assert_allclose(params, reference["params"], rtol=0, atol=params_atol)
    assert abs(fit.train_loglik - reference["train"]) <= 1e-6
    assert abs(gap) <= held_out_atol
