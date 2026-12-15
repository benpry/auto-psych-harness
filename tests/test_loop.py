import json
import math
import os
import pickle
import re
import threading
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pyprojroot import here

from auto_psych_harness.agents import AccountLimit, AgentOutcome, StubAgentBackend
from auto_psych_harness.config import AcceptanceConfig, ComplexityPenaltyConfig, SplitConfig, load_config
from auto_psych_harness.errors import InfrastructureError, TaskError
from auto_psych_harness.ledger import Ledger
from auto_psych_harness import loop
from auto_psych_harness.loop import run, slot_roles
from auto_psych_harness.records import read_json, read_table
from auto_psych_harness.roles import BUILTIN_ROLES, Role
from auto_psych_harness.task import load_task

from conftest import LOGISTIC, within

pytestmark = pytest.mark.slow  # every test but two runs the loop, spawning model workers

TOY = here("examples/toy_binary")
TRUE, DUPLICATE, BROKEN = "round_001/slot_0", "round_001/slot_1", "round_001/slot_2"


@pytest.fixture
def cfg(tmp_path):
    return replace(load_config(TOY / "config.yaml"), run_dir=tmp_path / "run")


def stub(cfg):
    return StubAgentBackend(cfg.agent.options["proposals"])


class Recording:
    """Wraps a backend, records every call, and can stop at one call id."""

    name = "recording"

    def __init__(self, inner, stop_at=None, outcome_at=None):
        self.inner, self.stop_at, self.outcome_at = inner, stop_at, outcome_at or {}
        self.calls = []

    def run(self, call):
        if call.call_id == self.stop_at:
            raise KeyboardInterrupt("stopped by the test")
        self.calls.append(call)
        if call.call_id in self.outcome_at:
            return self.outcome_at[call.call_id]
        return self.inner.run(call)

    @property
    def call_ids(self):
        return [c.call_id for c in self.calls]


def ledger_by_call(cfg):
    return {e["call_id"]: e for e in Ledger(cfg.run_dir / "ledger.jsonl").entries()}


def test_slot_roles():
    assert slot_roles(1) == ["explore"]
    assert slot_roles(2) == ["explore", "refine_best"]
    assert slot_roles(3) == ["explore", "refine_best", "refine_other"]
    assert slot_roles(5) == ["explore"] * 3 + ["refine_best", "refine_other"]


def test_the_toy_loop_runs_end_to_end_in_under_a_minute(cfg):
    start = time.perf_counter()
    summary = run(cfg)
    assert time.perf_counter() - start < 60
    assert summary["selected"] == "round_001__slot_0"
    ledger = ledger_by_call(cfg)
    assert ledger[TRUE]["outcome"] == "admitted"
    assert ledger[DUPLICATE]["outcome"] == "rejected"
    assert ledger[DUPLICATE]["reason"].startswith("duplicate of seed__logistic_x")
    assert ledger[BROKEN]["outcome"] == "rejected"
    assert ledger[BROKEN]["failure"] == "model"
    assert "KeyError" in ledger[BROKEN]["reason"] and "width" in ledger[BROKEN]["reason"]
    assert ledger["round_001/slot_2/repair"]["outcome"] == "rejected"
    assert {e.name for e in (cfg.run_dir / "zoo").iterdir()} == {"seed__bias", "seed__logistic_x", "round_001__slot_0"}
    done = read_json(cfg.run_dir / "rounds/round_002/round_complete.json")
    ranking = done["ranking"]
    assert ranking[0]["entry_id"] == "round_001__slot_0" and ranking[0]["gap"] == 0
    assert all(r["gap"] > 0 and r["gap_se"] > 0 for r in ranking[1:])
    lockbox = read_json(cfg.run_dir / "final/lockbox.json")
    assert set(lockbox["scores"]) == {"seed__bias", "seed__logistic_x", "round_001__slot_0"}
    assert lockbox["fit_on"] == "visible" and lockbox["selected"] == "round_001__slot_0"
    manifest = read_json(cfg.run_dir / "run.json")
    assert manifest["label"] == "exploratory"
    assert manifest["harness_version"] == "0.1.0"
    assert manifest["config"]["rounds"] == 2 and manifest["config"]["slots"] == 3
    assert manifest["config"]["task"] == str(TOY / "task.py")
    assert manifest["config"]["fitter"] == {"name": "mle", "options": {"n_starts": 4}}
    assert manifest["config"]["split"]["lockbox_seed"] == 0


def test_no_evaluating_marker_outlives_its_evaluation(cfg):
    run(cfg)
    assert not list(cfg.run_dir.rglob("*evaluating.json"))
    assert len(list(cfg.run_dir.rglob("evaluation.json"))) == 11


def test_every_agent_call_saves_its_full_prompt(cfg):
    backend = Recording(stub(cfg))
    run(cfg, backend=backend)
    # 3 slots x 2 rounds, plus repairs for every rejection: 2 in round 1, 3 in round 2.
    assert len(backend.calls) == 11
    for call in backend.calls:
        assert (cfg.run_dir / "rounds" / call.call_id / "prompt.md").read_text() == call.prompt
    prompts = {c.call_id: c.prompt for c in backend.calls}
    task = (TOY / "description.md").read_text().strip()
    assert all(task in p and "predict(params, context)" in p for p in prompts.values())
    assert "seed__logistic_x" in prompts["round_001/slot_1"]  # refine_best names its target
    assert "Consider that more than one feature" in prompts["round_001/slot_0"]  # explore lens
    repair = prompts["round_001/slot_2/repair"]
    assert ledger_by_call(cfg)[BROKEN]["reason"] in repair


NUMBER = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|True|False)(?![\w.])")


def tokens(text):
    """Every number or boolean in ``text``, in order, as (string, float)."""
    out = []
    for t in NUMBER.findall(text):
        out.append((t, {"true": 1.0, "True": 1.0, "false": 0.0, "False": 0.0}.get(t) if t.isalpha() else float(t)))
    return out


def held_out_traces(text, split):
    """Which traces of one held-out split (from ``sentinels``) ``text`` holds."""
    found = [g for g in split["groups"] if g in text]
    toks = tokens(text)
    decimals = [v for t, v in toks if "." in t and len(t.split(".")[1].rstrip("0")) >= 3]
    found += [f"context value {v}" for v in decimals if round(v, 4) in split["values"]]
    found += [f"context value {m}" for m in split["value_pattern"].findall(text)]
    bits = "".join(str(int(v)) if v in (0.0, 1.0) else "x" for _, v in toks)
    if split["y_bits"] in bits or split["y_bits"] in text:
        found.append("the response vector")
    return found


def value_pattern(values):
    """A regex for ``values`` (the data's 4 decimals, trailing zeros optional)
    wherever they sit in a string, e.g. in ``k0_0.1257``: not part of a longer
    number, and a positive value not preceded by a minus sign."""
    forms = set()
    for v in values:
        for s in (f"{v:.4f}", f"{v:.4f}".rstrip("0")):
            if len(s.split(".")[1]) >= 3:
                forms.add(("(?<![\\d.])" if v < 0 else "(?<![\\d.\\-])") + re.escape(s) + "0*(?!\\d)")
    return re.compile("|".join(sorted(forms)))


def sentinels(cfg, which_split):
    split = read_json(cfg.run_dir / "split.json")["groups"]
    data = load_task(TOY / "task.py").load_data()
    which = data["stimulus"].map(split)
    rows = data[which == which_split]
    visible = data[which == "visible"]
    values = {round(v, 4) for v in pd.concat([rows["x"], rows["z"]])}
    assert not values & {round(v, 4) for v in pd.concat([visible["x"], visible["z"]])}
    return {"groups": set(rows["stimulus"]), "values": values, "value_pattern": value_pattern(values),
            "y_bits": "".join(map(str, rows["choice"])), "n": len(rows)}


def workspace_texts(cfg):
    """Every file of every slot workspace, and every saved prompt, as text
    (the pickled ModelData is unpickled and dumped as JSON)."""
    for ws in list(cfg.run_dir.glob("rounds/*/slot_*/workspace")) + list(
            cfg.run_dir.glob("rounds/*/slot_*/repair/workspace")):
        yield ws.parent / "prompt.md", (ws.parent / "prompt.md").read_text()
        for f in (p for p in ws.rglob("*") if p.is_file()):
            if f.suffix == ".pkl":
                with f.open("rb") as handle:
                    md = pickle.load(handle)
                yield f, json.dumps({"context": {k: v.tolist() for k, v in md.context.items()},
                                     "y": md.y.tolist(), "groups": list(md.groups)})
            else:
                yield f, f.read_bytes().decode("utf-8", errors="ignore")


def test_workspaces_and_prompts_hold_no_hidden_or_lockbox_data(cfg):
    run(cfg)
    held_out = {name: sentinels(cfg, name) for name in ("hidden", "lockbox")}
    texts = list(workspace_texts(cfg))
    assert len({f.parent for f, _ in texts if f.name == "prompt.md"}) == 11
    for path, text in texts:
        for name, split in held_out.items():
            leaked = held_out_traces(text, split)
            assert not leaked, f"{path} holds {name} data: {leaked[:3]}"
    split = read_json(cfg.run_dir / "split.json")["groups"]
    visible = {g for g, s in split.items() if s == "visible"}
    for ws in cfg.run_dir.glob("rounds/*/slot_*/workspace"):
        assert set(read_table(ws / "data/visible.jsonl")["stimulus"]) == visible
        with (ws / "data/visible_model_data.pkl").open("rb") as handle:
            assert set(pickle.load(handle).groups) == visible


ROUTES = {
    "exception class name": "tests/models/exception_named_by_context.py",
    "forged parameter names": "tests/models/params_named_by_context.py",
    "forged fit note": "tests/models/note_names_context.py",
}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_model_code_cannot_pass_held_out_contexts_to_agents(cfg, route):
    """Text a model makes from held-out contexts (an exception's class name,
    parameter names, the fit's note) never reaches a prompt or workspace."""
    proposals = {**cfg.agent.options["proposals"], "round_002/slot_0": here(ROUTES[route])}
    run(cfg, backend=StubAgentBackend(proposals))
    hidden = sentinels(cfg, "hidden")
    for path, text in workspace_texts(cfg):
        leaked = held_out_traces(text, hidden)
        assert not leaked, f"{path} holds hidden data: {leaked[:3]}"


def test_the_leak_detector_finds_each_held_out_split_on_its_own(cfg):
    run(cfg)
    for name in ("hidden", "lockbox"):
        split = sentinels(cfg, name)
        group = sorted(split["groups"])[0]
        value = sorted(split["values"])[0]
        y = [int(b) for b in split["y_bits"]]
        assert held_out_traces(f"see {group}", split)
        assert held_out_traces(f"x was {value:.4f}", split)
        negative = min(split["values"])
        assert negative < 0
        for embedded in (f"k0_{value:.4f}", f"k0_{negative:.4f}", f"Err_{value:.4f}_{negative:.4f}x",
                         f"{value:.4f}".rstrip("0") + "0000y"):
            assert held_out_traces(embedded, split), embedded
        assert held_out_traces(json.dumps(y), split)
        assert held_out_traces(str(np.array(y)), split)
        assert held_out_traces(json.dumps([bool(v) for v in y]), split)
        assert not held_out_traces("nothing here: 0.5, 1, 0, -108.49", split)


class WritesAt:
    """Wraps a backend; for one call, ``make(path)`` creates the model file instead."""

    name = "writes_at"

    def __init__(self, inner, call_id, make):
        self.inner, self.call_id, self.make = inner, call_id, make

    def run(self, call):
        if call.call_id == self.call_id:
            self.make(call.workspace / call.model_filename)
            return AgentOutcome(status="completed")
        return self.inner.run(call)


def crash_then_resume(cfg, monkeypatch, model=None, slot="round_002/slot_0", make=None):
    """Run with ``model`` proposed at ``slot`` (or the file ``make(path)``
    creates there), stopping with the crash an older harness had while gating
    it (after the agent's call finished); then resume with the real gates.
    Returns the resumed summary and backend."""
    proposals = {**cfg.agent.options["proposals"], **({slot: model} if model else {})}
    backend_for = (lambda: WritesAt(StubAgentBackend(proposals), slot, make)) if make else (
        lambda: StubAgentBackend(proposals))
    original = loop.Run.evaluate
    entry_id = slot.replace("/", "__")

    def crash(self, path, entry):
        if entry == entry_id:
            raise OverflowError("the old harness crashed here")
        return original(self, path, entry)

    monkeypatch.setattr(loop.Run, "evaluate", crash)
    with pytest.raises(OverflowError):
        run(cfg, backend=backend_for())
    assert (cfg.run_dir / "rounds" / slot / "agent.json").exists()
    # The older harness wrote no "evaluating" marker, so the resumed run gates the model.
    (cfg.run_dir / "rounds" / slot / "evaluating.json").unlink(missing_ok=True)
    monkeypatch.setattr(loop.Run, "evaluate", original)
    backend = Recording(backend_for())
    summary = run(cfg, backend=backend)
    assert slot not in backend.call_ids
    return summary, backend


def test_a_forged_result_with_huge_numbers_is_rejected_and_a_resumed_run_finishes(cfg, monkeypatch):
    summary, _ = crash_then_resume(cfg, monkeypatch, here("tests/models/overflow_forger.py"))
    line = ledger_by_call(cfg)["round_002/slot_0"]
    assert line["outcome"] == "rejected" and line["failure"] == "model"
    assert summary["selected"] == "round_001__slot_0"
    assert (cfg.run_dir / "final/lockbox.json").exists()


def test_a_model_file_that_is_not_utf8_is_rejected_and_a_resumed_run_finishes(cfg, monkeypatch, tmp_path):
    from conftest import NOT_UTF8

    model = tmp_path / "not_utf8.py"
    model.write_bytes(NOT_UTF8)
    summary, _ = crash_then_resume(cfg, monkeypatch, model)
    line = ledger_by_call(cfg)["round_002/slot_0"]
    assert line["outcome"] == "rejected" and "UTF-8" in line["reason"]
    assert summary["selected"] == "round_001__slot_0"


def _unreadable(path):
    path.write_text(LOGISTIC)
    path.chmod(0)


ODD_FILES = {
    "deep expression (2 MB)": lambda p: p.write_text('"""h"""\nx = ' + "+".join(["1"] * 1_000_000) + "\n"),
    "directory": lambda p: p.mkdir(),
    "unreadable": _unreadable,
    "fifo": lambda p: os.mkfifo(p),
    "symlink to /dev/zero": lambda p: p.symlink_to("/dev/zero"),
}


@pytest.mark.parametrize("kind", list(ODD_FILES))
def test_a_model_file_the_harness_cannot_read_is_rejected_and_a_resumed_run_finishes(cfg, monkeypatch, kind):
    summary, _ = within(120, lambda: crash_then_resume(cfg, monkeypatch, make=ODD_FILES[kind]))
    line = ledger_by_call(cfg)["round_002/slot_0"]
    assert line["outcome"] == "rejected" and line["failure"] == "model", line
    assert summary["selected"] == "round_001__slot_0"
    assert (cfg.run_dir / "final/lockbox.json").exists()


def test_a_candidate_that_stalls_midway_through_its_reply_is_rejected_and_a_resumed_run_finishes(cfg, monkeypatch):
    out = []
    thread = threading.Thread(daemon=True, target=lambda: out.append(crash_then_resume(
        replace(cfg, model_timeout_s=2), monkeypatch, here("tests/models/stalls_mid_reply.py"))))
    thread.start()
    thread.join(120)
    assert not thread.is_alive(), "the resumed run is blocked"
    summary, _ = out[0]
    line = ledger_by_call(cfg)["round_002/slot_0"]
    assert line["outcome"] == "rejected" and "time limit" in line["reason"]
    assert summary["selected"] == "round_001__slot_0"


def interrupt_evaluation_of(monkeypatch, entry_id):
    """Make the next evaluation of ``entry_id`` stop as a Ctrl-C or a preemption would."""
    original = loop.Run.evaluate

    def interrupted(self, path, entry):
        if entry == entry_id:
            raise KeyboardInterrupt("interrupted while evaluating")
        return original(self, path, entry)

    monkeypatch.setattr(loop.Run, "evaluate", interrupted)
    return original


def test_an_interrupted_evaluation_is_run_again_once(cfg, monkeypatch):
    proposals = {**cfg.agent.options["proposals"], "round_002/slot_0": here("tests/models/logistic_z.py")}
    original = interrupt_evaluation_of(monkeypatch, "round_002__slot_0")
    with pytest.raises(KeyboardInterrupt):
        run(cfg, backend=StubAgentBackend(proposals))
    monkeypatch.setattr(loop.Run, "evaluate", original)
    run(cfg, backend=StubAgentBackend(proposals))
    assert ledger_by_call(cfg)["round_002/slot_0"]["outcome"] == "admitted"
    assert read_json(cfg.run_dir / "rounds/round_002/slot_0/evaluation.json")["attempts"] == 2


def test_a_seed_whose_evaluation_twice_fails_to_finish_is_infrastructure(cfg, monkeypatch):
    original = interrupt_evaluation_of(monkeypatch, "seed__bias")
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            run(cfg)
    monkeypatch.setattr(loop.Run, "evaluate", original)
    with pytest.raises(InfrastructureError, match="seed__bias.*did not finish"):
        run(cfg)


def test_a_seed_interrupted_once_is_run_again(cfg, monkeypatch):
    original = interrupt_evaluation_of(monkeypatch, "seed__bias")
    with pytest.raises(KeyboardInterrupt):
        run(cfg)
    monkeypatch.setattr(loop.Run, "evaluate", original)
    assert run(cfg)["selected"] == "round_001__slot_0"
    assert ledger_by_call(cfg)["seed__bias"]["outcome"] == "admitted"


def test_an_untrusted_fit_is_rejected(cfg):
    proposals = {**cfg.agent.options["proposals"], "round_002/slot_0": here("tests/models/always_one.py")}
    run(cfg, backend=StubAgentBackend(proposals))
    line = ledger_by_call(cfg)["round_002/slot_0"]
    assert line["outcome"] == "rejected" and line["reason"].startswith("the fit is not trusted")
    assert not (cfg.run_dir / "zoo/round_002__slot_0").exists()


def test_rejection_reasons_shown_to_agents_say_nothing_about_held_out_rows(cfg):
    proposals = {**cfg.agent.options["proposals"], "round_002/slot_0": here("tests/models/certain_on_unseen.py")}
    backend = Recording(StubAgentBackend(proposals))
    run(cfg, backend=backend)
    line = ledger_by_call(cfg)["round_002/slot_0"]
    assert line["outcome"] == "rejected"
    assert line["reason"] == "the fit is not trusted: the held-out log-likelihood is not finite"
    assert any(ch.isdigit() for ch in line["detail"])  # the count stays in the harness's record
    evaluation = read_json(cfg.run_dir / "rounds/round_002/slot_0/evaluation.json")
    assert evaluation["detail"] == line["detail"]
    for call in backend.calls:
        assert line["detail"] not in call.prompt


def test_a_hanging_candidate_is_rejected_and_the_run_goes_on(cfg):
    proposals = {**cfg.agent.options["proposals"], "round_002/slot_0": here("tests/models/hangs.py")}
    summary = run(replace(cfg, model_timeout_s=2), backend=StubAgentBackend(proposals))
    line = ledger_by_call(cfg)["round_002/slot_0"]
    assert line["outcome"] == "rejected" and "time limit" in line["reason"]
    assert summary["selected"] == "round_001__slot_0"


def test_model_code_cannot_reach_held_out_responses(cfg):
    """An adversarial model that searches the stack, gc objects and module globals
    for the responses of the trials it predicts gains nothing on held-out data."""
    proposals = {**cfg.agent.options["proposals"], "round_002/slot_0": here("tests/models/adversary.py")}
    summary = run(cfg, backend=StubAgentBackend(proposals))
    adversary = ledger_by_call(cfg)["round_002/slot_0"]
    assert adversary["outcome"] == "admitted"
    n_hidden = len(read_json(cfg.run_dir / "zoo/round_002__slot_0/fit.json")["heldout_pointwise"])
    chance = n_hidden * math.log(0.5)
    assert adversary["heldout_score"] <= chance + 1e-6
    lockbox = summary["lockbox"]["round_002__slot_0"]
    assert lockbox["score"] <= lockbox["n_trials"] * math.log(0.5) + 1e-6


def test_a_model_cannot_read_a_held_out_response_from_a_later_trials_history(cfg):
    """Contexts carry each game's earlier responses; the model looks up the
    next trial of the same game, whose history records the response it is
    predicting. Held-out trials are revealed step by step, so it is held to
    chance there."""
    proposals = {"round_001/slot_0": here("tests/models/reads_next_history.py")}
    coin = replace(cfg, task=here("tests/tasks/coin_flips/task.py"), rounds=1, slots=1,
                   duplicate_tolerance=1e-12, agent=replace(cfg.agent, options={"proposals": proposals}))
    summary = run(coin, backend=StubAgentBackend(proposals))
    line = ledger_by_call(coin)["round_001/slot_0"]
    assert line["outcome"] == "admitted", line
    fit = read_json(coin.run_dir / "zoo/round_001__slot_0/fit.json")
    lockbox = summary["lockbox"]["round_001__slot_0"]
    n_visible = 400 - len(fit["heldout_pointwise"]) - lockbox["n_trials"]
    assert fit["train_loglik"] > n_visible * math.log(0.5) / 2  # it does cheat in-sample, where it may
    assert line["heldout_score"] <= len(fit["heldout_pointwise"]) * math.log(0.5) + 1e-6
    assert lockbox["score"] <= lockbox["n_trials"] * math.log(0.5) + 1e-6


def test_a_task_can_bring_its_own_family(cfg):
    ragged = replace(cfg, task=here("tests/tasks/ragged_choices/task.py"), rounds=1, slots=1,
                     agent=replace(cfg.agent, options={"proposals": {}}))
    summary = run(ragged, backend=StubAgentBackend({}))
    assert ledger_by_call(ragged)["seed__uniform"]["outcome"] == "admitted"
    assert summary["lockbox"]["seed__uniform"]["error"] is None
    workspace = ragged.run_dir / "rounds/round_001/slot_0/workspace"
    assert read_json(workspace / "workspace.json")["family"] == "stub_family:RAGGED"


def test_model_code_cannot_read_held_out_data_from_disk(cfg):
    proposals = {**cfg.agent.options["proposals"], "round_002/slot_0": here("tests/models/reads_data_by_path.py")}
    summary = run(cfg, backend=StubAgentBackend(proposals))
    adversary = ledger_by_call(cfg)["round_002/slot_0"]
    n_hidden = len(read_json(cfg.run_dir / "zoo/round_002__slot_0/fit.json")["heldout_pointwise"])
    assert adversary["heldout_score"] <= n_hidden * math.log(0.5) + 1e-6
    lockbox = summary["lockbox"]["round_002__slot_0"]
    assert lockbox["score"] <= lockbox["n_trials"] * math.log(0.5) + 1e-6


def test_lockbox_non_finite_score_never_emits_negative_infinity_json(cfg, monkeypatch):
    """If a zoo entry produces -inf on a lockbox trial, lockbox.json stores score: null (strict JSON)."""
    from auto_psych_harness.loop import Run

    orig_ll = Run._held_out_loglik

    def bad_lockbox(self, result, split):
        vals = orig_ll(self, result, split)
        if split == "lockbox":
            vals = vals.copy()
            vals[0] = -math.inf
        return vals

    monkeypatch.setattr(Run, "_held_out_loglik", bad_lockbox)
    run(replace(cfg, rounds=1, slots=1))
    raw = (cfg.run_dir / "final/lockbox.json").read_text(encoding="utf-8")
    assert "-Infinity" not in raw and "Infinity" not in raw and "NaN" not in raw

    def reject_constant(token):
        raise ValueError(f"non-standard JSON constant: {token}")

    parsed = json.loads(raw, parse_constant=reject_constant)
    for entry_score in parsed["scores"].values():
        assert entry_score["score"] is None
        assert "not finite" in entry_score["error"]


def test_workspace_json_names_nothing_outside_the_workspace(cfg):
    run(cfg)
    for ws in cfg.run_dir.glob("rounds/*/slot_*/workspace"):
        spec = read_json(ws / "workspace.json")
        assert "task" not in spec
        text = (ws / "workspace.json").read_text()
        assert str(TOY) not in text and str(cfg.run_dir) not in text


def test_resume_after_a_stopped_round_gives_the_same_result(cfg, tmp_path):
    proposals = {**cfg.agent.options["proposals"], "round_002/slot_0": here("tests/models/logistic_z.py")}
    reference = run(replace(cfg, run_dir=tmp_path / "reference"), backend=StubAgentBackend(proposals))
    with pytest.raises(KeyboardInterrupt):
        run(cfg, backend=Recording(StubAgentBackend(proposals), stop_at="round_002/slot_1"))
    assert (cfg.run_dir / "rounds/round_001/round_complete.json").exists()
    assert not (cfg.run_dir / "rounds/round_002/round_complete.json").exists()
    assert (cfg.run_dir / "zoo/round_002__slot_0").exists()  # the stopped round had admitted a model
    assert not (cfg.run_dir / "final").exists()
    resumed_backend = Recording(StubAgentBackend(proposals))
    resumed = run(cfg, backend=resumed_backend)
    assert not any(c.startswith("round_001") for c in resumed_backend.call_ids)
    assert "round_002/slot_0" not in resumed_backend.call_ids  # its agent had finished
    assert "round_002/slot_1" in resumed_backend.call_ids
    assert ledger_by_call(cfg)["round_002/slot_0"]["outcome"] == "admitted"
    assert resumed["selected"] == reference["selected"]
    strip = lambda rows: [(r["entry_id"], round(r["score"], 6)) for r in rows]
    assert strip(resumed["ranking"]) == strip(reference["ranking"])
    assert {k: round(v["score"], 6) for k, v in resumed["lockbox"].items()} == {
        k: round(v["score"], 6) for k, v in reference["lockbox"].items()}
    call_ids = [e["call_id"] for e in Ledger(cfg.run_dir / "ledger.jsonl").entries()]
    assert len(call_ids) == len(set(call_ids))


def test_the_lockbox_is_scored_exactly_once(cfg, monkeypatch):
    lockbox_jobs = []
    original = loop.run_job

    def counting(job, timeout_s=None, **kwargs):
        if "lockbox" in job.predict:
            lockbox_jobs.append(job.model_path)
        return original(job, timeout_s, **kwargs)

    monkeypatch.setattr(loop, "run_job", counting)
    with pytest.raises(KeyboardInterrupt):
        run(cfg, backend=Recording(stub(cfg), stop_at="round_002/slot_0"))
    assert lockbox_jobs == []
    run(cfg)
    assert len(lockbox_jobs) == 3
    lockbox = (cfg.run_dir / "final/lockbox.json").read_text()
    selection = read_json(cfg.run_dir / "final/selection.json")
    assert selection["selected"] == "round_001__slot_0" and "lockbox" not in selection
    again = Recording(stub(cfg))
    run(cfg, backend=again)
    assert len(lockbox_jobs) == 3 and again.calls == []
    assert (cfg.run_dir / "final/lockbox.json").read_text() == lockbox


def test_an_infrastructure_failure_raises_and_leaves_the_round_unrecorded(cfg, monkeypatch):
    original = loop.run_job

    def flaky(job, timeout_s=None, **kwargs):
        if "workspace" in job.model_path:
            raise InfrastructureError("the model worker failed before loading the model: OSError: disk full")
        return original(job, timeout_s, **kwargs)

    monkeypatch.setattr(loop, "run_job", flaky)
    with pytest.raises(InfrastructureError, match="disk full"):
        run(cfg)
    assert not (cfg.run_dir / "rounds/round_001/round_complete.json").exists()
    assert all(e["round"] == 0 for e in Ledger(cfg.run_dir / "ledger.jsonl").entries())
    monkeypatch.setattr(loop, "run_job", original)
    assert run(cfg)["selected"] == "round_001__slot_0"


def test_an_account_limit_is_infrastructure_not_the_candidates_failure(cfg):
    limit = AgentOutcome(status="limit", limit=AccountLimit(waitable=True, resets_at="2026-12-08T22:00:00Z"))
    with pytest.raises(InfrastructureError, match="limit"):
        run(cfg, backend=Recording(stub(cfg), outcome_at={DUPLICATE: limit}))
    assert (cfg.run_dir / "rounds/round_001/slot_0/agent.json").exists()
    assert not (cfg.run_dir / "rounds/round_001/slot_1/agent.json").exists()
    assert DUPLICATE not in ledger_by_call(cfg)


def test_a_task_whose_context_breaks_every_seed_is_infrastructure(cfg, tmp_path):
    task = tmp_path / "task.py"
    task.write_text(f"""
import importlib.util
spec = importlib.util.spec_from_file_location("toy_base", {str(TOY / "task.py")!r})
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class NoX(base.ToyBinaryTask):
    def context(self, rows, history):
        return {{"z": rows["z"].to_numpy(float)}}


TASK = NoX()
""")
    with pytest.raises(InfrastructureError, match="every seed failed with KeyError"):
        run(replace(cfg, task=task))


def test_a_run_refuses_to_resume_under_a_changed_config(cfg):
    run(cfg)
    with pytest.raises(ValueError, match="config"):
        run(replace(cfg, rounds=3, config_hash="changed"))


def test_a_run_records_code_commit_and_refuses_to_resume_on_changed_code(cfg, monkeypatch):
    monkeypatch.setattr(loop, "code_commit", lambda: "abc123")
    run(cfg)
    assert read_json(cfg.run_dir / "run.json")["code_commit"] == "abc123"
    monkeypatch.setattr(loop, "code_commit", lambda: "def456")
    with pytest.raises(ValueError, match="code"):
        run(cfg)


def test_a_run_refuses_to_resume_on_changed_task_code(cfg, tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    for name in ("task.py", "data.csv", "description.md"):
        (task_dir / name).write_bytes((TOY / name).read_bytes())
    (task_dir / "seeds").symlink_to(TOY / "seeds")
    moved = replace(cfg, task=task_dir / "task.py")
    loop.Run(moved, stub(moved))
    with (task_dir / "task.py").open("a") as f:
        f.write("\n# an edit that leaves the data alone\n")
    with pytest.raises(ValueError, match="task code"):
        loop.Run(moved, stub(moved))


def test_opening_a_run_builds_no_held_out_context_beyond_its_reveal_steps(cfg, monkeypatch):
    built = []
    original = loop.model_data

    def counting(task, rows):
        built.append(len(rows))
        return original(task, rows)

    monkeypatch.setattr(loop, "model_data", counting)
    opened = loop.Run(cfg, stub(cfg))
    assert built == [len(opened.visible_rows)]


def test_open_calls_prepare_visible_copy_before_building_contexts(cfg, tmp_path, monkeypatch):
    events = []
    seen_rows = []
    task = tmp_path / "prepare_task.py"
    task.write_text(f"""
import importlib.util
spec = importlib.util.spec_from_file_location("toy_base", {str(TOY / "task.py")!r})
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class PrepareVisibleToy(base.ToyBinaryTask):
    def __init__(self):
        super().__init__()
        self.prepared_groups = None

    def prepare_visible(self, visible_rows):
        self.prepared_groups = set(visible_rows["stimulus"].astype(str))
        visible_rows["x"] = -999.0


TASK = PrepareVisibleToy()
""")
    orig_reveal = loop.reveal_steps
    orig_model_data = loop.model_data
    orig_load = loop.load_task

    def spy_load(path):
        loaded = orig_load(path)
        orig_prepare = getattr(loaded, "prepare_visible", None)
        if callable(orig_prepare):
            def wrapped_prepare(df):
                events.append("prepare_visible")
                seen_rows.append(df)
                return orig_prepare(df)
            loaded.prepare_visible = wrapped_prepare
        return loaded

    def spy_reveal(t, rows):
        events.append("reveal_steps")
        return orig_reveal(t, rows)

    def spy_model_data(t, rows):
        events.append("model_data")
        return orig_model_data(t, rows)

    monkeypatch.setattr(loop, "load_task", spy_load)
    monkeypatch.setattr(loop, "reveal_steps", spy_reveal)
    monkeypatch.setattr(loop, "model_data", spy_model_data)

    opened = loop.Run(replace(cfg, task=task, run_dir=tmp_path / "run_prep"), stub(cfg))
    split = read_json(opened.dir / "split.json")["groups"]
    expected_visible = {g for g, s in split.items() if s == "visible"}
    assert events[0] == "prepare_visible"
    assert "reveal_steps" in events and "model_data" in events
    assert events.index("prepare_visible") < events.index("reveal_steps")
    assert events.index("prepare_visible") < events.index("model_data")
    assert opened.task.prepared_groups == expected_visible
    assert set(seen_rows[0]["stimulus"].astype(str)) == expected_visible
    assert not (opened.visible_rows["x"] == -999.0).any()

    # Tasks without prepare_visible still open cleanly.
    plain = loop.Run(replace(cfg, run_dir=tmp_path / "run_plain"), stub(cfg))
    assert len(plain.visible_rows) > 0


def test_resume_with_prepare_visible_reproduces_contexts_and_scores(cfg, tmp_path):
    task = tmp_path / "prepare_resume_task.py"
    task.write_text(f"""
import importlib.util
spec = importlib.util.spec_from_file_location("toy_base", {str(TOY / "task.py")!r})
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class PrepareVisibleMeanToy(base.ToyBinaryTask):
    def __init__(self):
        super().__init__()
        self.vis_mean_x = None

    def prepare_visible(self, visible_rows):
        self.vis_mean_x = float(visible_rows["x"].mean())

    def context(self, rows, history):
        if self.vis_mean_x is None:
            raise RuntimeError("prepare_visible must be called before context()")
        return {{
            "x": rows["x"].to_numpy(float) - self.vis_mean_x,
            "z": rows["z"].to_numpy(float),
        }}


TASK = PrepareVisibleMeanToy()
""")
    proposals = {**cfg.agent.options["proposals"], "round_002/slot_0": here("tests/models/logistic_z.py")}
    ref_cfg = replace(cfg, task=task, run_dir=tmp_path / "ref", agent=replace(cfg.agent, options={"proposals": proposals}))
    res_cfg = replace(ref_cfg, run_dir=tmp_path / "res")

    reference = run(ref_cfg, backend=StubAgentBackend(proposals))
    with pytest.raises(KeyboardInterrupt):
        run(res_cfg, backend=Recording(StubAgentBackend(proposals), stop_at="round_002/slot_1"))
    resumed = run(res_cfg, backend=StubAgentBackend(proposals))

    assert resumed["selected"] == reference["selected"]
    assert [(r["entry_id"], round(r["score"], 12)) for r in resumed["ranking"]] == [
        (r["entry_id"], round(r["score"], 12)) for r in reference["ranking"]
    ]
    assert {k: round(v["score"], 12) for k, v in resumed["lockbox"].items()} == {
        k: round(v["score"], 12) for k, v in reference["lockbox"].items()
    }

    opened_ref = loop.Run(ref_cfg, stub(ref_cfg))
    opened_res = loop.Run(res_cfg, stub(res_cfg))
    for key in ("x", "z"):
        np.testing.assert_array_equal(opened_res.data["visible"].context[key], opened_ref.data["visible"].context[key])
    for split in ("hidden", "lockbox"):
        assert len(opened_res.steps[split]) == len(opened_ref.steps[split])
        for step_res, step_ref in zip(opened_res.steps[split], opened_ref.steps[split]):
            for key in ("x", "z"):
                np.testing.assert_array_equal(step_res.context[key], step_ref.context[key])


def _annotated_toy_task(tmp_path):
    """A ToyBinaryTask subclass whose data carries constant-per-group ``exp``
    and ``split_col`` columns plus a within-group varying ``bad_col``."""
    task = tmp_path / "annotated_task.py"
    task.write_text(f"""
import importlib.util
spec = importlib.util.spec_from_file_location("toy_base", {str(TOY / "task.py")!r})
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class AnnotatedToy(base.ToyBinaryTask):
    def load_data(self):
        df = super().load_data()
        stims = sorted(df["stimulus"].unique())
        exp_map = {{s: ("exp1" if i < 24 else "exp2" if i < 32 else "exp3") for i, s in enumerate(stims)}}
        split_map = {{s: ("visible" if i < 24 else "hidden" if i < 32 else "lockbox") for i, s in enumerate(stims)}}
        df["exp"] = df["stimulus"].map(exp_map)
        df["split_col"] = df["stimulus"].map(split_map)
        df["bad_col"] = ["visible" if idx % 2 == 0 else "hidden" for idx in range(len(df))]
        return df


TASK = AnnotatedToy()
""")
    return task


def test_loop_supports_values_and_column_split_strategies(cfg, tmp_path):
    task = _annotated_toy_task(tmp_path)
    stims = sorted(load_task(TOY / "task.py").load_data()["stimulus"].unique())
    expected_visible = set(stims[:24])
    expected_hidden = set(stims[24:32])
    expected_lockbox = set(stims[32:])

    val_cfg = replace(
        cfg,
        task=task,
        run_dir=tmp_path / "run_values",
        rounds=1,
        slots=1,
        split=SplitConfig(strategy="values", by="exp", hidden_values=("exp2",), lockbox_values=("exp3",)),
    )
    summary = run(val_cfg)
    assert summary["selected"] == "round_001__slot_0"
    split_groups_map = read_json(val_cfg.run_dir / "split.json")["groups"]
    assert {g for g, s in split_groups_map.items() if s == "visible"} == expected_visible
    assert {g for g, s in split_groups_map.items() if s == "hidden"} == expected_hidden
    assert {g for g, s in split_groups_map.items() if s == "lockbox"} == expected_lockbox
    manifest = read_json(val_cfg.run_dir / "run.json")
    assert manifest["split_sizes"] == {"visible": 24, "hidden": 8, "lockbox": 8}
    assert manifest["config"]["split"]["strategy"] == "values"
    ws = val_cfg.run_dir / "rounds/round_001/slot_0/workspace"
    assert set(read_table(ws / "data/visible.jsonl")["stimulus"]) == expected_visible
    assert (val_cfg.run_dir / "final/lockbox.json").exists()

    col_cfg = replace(
        cfg,
        task=task,
        run_dir=tmp_path / "run_column",
        rounds=1,
        slots=1,
        split=SplitConfig(strategy="column", column="split_col"),
    )
    loop.Run(col_cfg, stub(col_cfg))
    col_map = read_json(col_cfg.run_dir / "split.json")["groups"]
    assert col_map == split_groups_map


def test_bad_data_split_raises_task_error_before_writing_run_json(cfg, tmp_path):
    task = _annotated_toy_task(tmp_path)

    varying_dir = tmp_path / "run_bad_col"
    varying_cfg = replace(cfg, task=task, run_dir=varying_dir, split=SplitConfig(strategy="column", column="bad_col"))
    with pytest.raises(TaskError, match="varies"):
        loop.Run(varying_cfg, stub(varying_cfg))
    assert not (varying_dir / "run.json").exists()
    assert not (varying_dir / "split.json").exists()

    unassigned_dir = tmp_path / "run_unassigned"
    unassigned_cfg = replace(
        cfg,
        task=task,
        run_dir=unassigned_dir,
        split=SplitConfig(strategy="values", by="exp", visible_values=("only_some",), hidden_values=("exp2",), lockbox_values=("exp3",)),
    )
    with pytest.raises(TaskError, match="match no 'exp' value.*only_some"):  # a listed value absent from the data
        loop.Run(unassigned_cfg, stub(unassigned_cfg))
    assert not (unassigned_dir / "run.json").exists()
    assert not (unassigned_dir / "split.json").exists()


def test_run_passes_contract_options_to_get_contract(cfg, monkeypatch):
    seen = []
    real_get_contract = loop.get_contract

    def spy(name, **options):
        seen.append((name, options))
        return real_get_contract(name)

    seen_jobs = []
    real_run_job = loop.run_job

    def spy_job(fit_job, *args, **kwargs):
        seen_jobs.append(fit_job.contract_options)
        return real_run_job(replace(fit_job, contract_options={}), *args, **kwargs)

    monkeypatch.setattr(loop, "get_contract", spy)
    monkeypatch.setattr(loop, "run_job", spy_job)
    opened = loop.Run(replace(cfg, contract_options={"alpha": 0.5}), stub(cfg))
    assert seen == [("predictive", {"alpha": 0.5})]

    ws = opened.dir / "test_ws"
    opened._prepare_workspace(ws, previous=None)
    assert read_json(ws / "workspace.json")["contract_options"] == {"alpha": 0.5}

    opened._run_job(TOY / "seeds/predictive/bias.py", "seed__bias", "hidden")
    assert seen_jobs == [{"alpha": 0.5}]


def test_loop_records_complexity_and_surfaces_ast_nodes_in_prompts(cfg):
    backend = Recording(stub(cfg))
    run(replace(cfg, rounds=1), backend=backend)

    # Every zoo entry's origin.json includes active-code complexity.
    for entry_id in ("seed__bias", "seed__logistic_x", "round_001__slot_0"):
        origin = read_json(cfg.run_dir / "zoo" / entry_id / "origin.json")
        cx = origin["complexity"]
        assert cx["active_lines"] > 0
        assert cx["ast_nodes"] > 0
        assert cx["halstead_volume"] > 0
        assert cx["zlib_bytes"] > 0
        assert cx["hand_set_numbers"] == []

    # Prompts show ast_nodes in zoo_table.
    assert any("ast_nodes" in c.prompt for c in backend.calls)

    # final/selection.json records selection_rule, parsimony_k, complexity, and ast_nodes in ranking.
    selection = read_json(cfg.run_dir / "final/selection.json")
    assert selection["selection_rule"] == "best"
    assert selection["parsimony_k"] == 1.0
    assert set(selection["complexity"]) == {"seed__bias", "seed__logistic_x", "round_001__slot_0"}
    assert all("ast_nodes" in row and row["ast_nodes"] > 0 for row in selection["ranking"])


def test_no_hand_set_numbers_gate_rejects_magic_constants_before_worker(cfg, tmp_path, monkeypatch):
    bad_model = tmp_path / "magic.py"
    bad_model.write_text(
        '"""Uses a hand-set constant outside PARAMS."""\n'
        "import numpy as np\n"
        'PARAMS = {"beta": (-10.0, 10.0)}\n'
        "def predict(params, context):\n"
        '    return 1.0 / (1.0 + np.exp(-0.37 * params["beta"] * context["x"]))\n'
    )
    worker_calls = []
    real_run_job = loop.run_job

    def spy_run_job(job, *args, **kwargs):
        worker_calls.append(job.model_path)
        return real_run_job(job, *args, **kwargs)

    monkeypatch.setattr(loop, "run_job", spy_run_job)
    proposals = {"round_001/slot_0": bad_model}
    gated_cfg = replace(cfg, rounds=1, slots=1, no_hand_set_numbers=True)
    run(gated_cfg, backend=StubAgentBackend(proposals))

    line = ledger_by_call(gated_cfg)["round_001/slot_0"]
    assert line["outcome"] == "rejected"
    assert line["failure"] == "model"
    assert "0.37" in line["reason"]
    assert "line 5" in line["reason"]
    # Worker must never have been invoked for the rejected candidate.
    assert not any("round_001/slot_0" in p for p in worker_calls)


def test_no_hand_set_numbers_gate_exempts_seeds_but_not_proposals_or_repairs(cfg, tmp_path):
    magic = (
        '"""Logistic in x with a hand-set offset."""\n'
        "import numpy as np\n"
        'PARAMS = {"beta": (-10.0, 10.0)}\n'
        "def predict(params, context):\n"
        '    return 1.0 / (1.0 + np.exp(-(params["beta"] * context["x"] + 0.37)))\n'
    )
    (tmp_path / "seeds").mkdir()
    (tmp_path / "seeds" / "offset.py").write_text(magic)
    (tmp_path / "proposal.py").write_text(magic)
    task = tmp_path / "task_with_magic_seed.py"
    task.write_text(f"""
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("toy_base", {str(TOY / "task.py")!r})
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class WithMagicSeed(base.ToyBinaryTask):
    def seed_models(self, contract):
        return {{**super().seed_models(contract), "offset": Path({str(tmp_path / "seeds" / "offset.py")!r})}}


TASK = WithMagicSeed()
""")
    gated_cfg = replace(cfg, task=task, sandbox=False, rounds=1, slots=1, no_hand_set_numbers=True)
    proposals = {"round_001/slot_0": tmp_path / "proposal.py", "round_001/slot_0/repair": tmp_path / "proposal.py"}
    run(gated_cfg, backend=StubAgentBackend(proposals))

    lines = ledger_by_call(gated_cfg)
    assert lines["seed__offset"]["outcome"] == "admitted"
    # The proposer and repair prompts state the gate, so the first call is not wasted on it.
    for call_dir in ("round_001/slot_0", "round_001/slot_0/repair"):
        assert "hand-set numbers" in (gated_cfg.run_dir / "rounds" / call_dir / "prompt.md").read_text()
    for call_id in ("round_001/slot_0", "round_001/slot_0/repair"):
        assert lines[call_id]["outcome"] == "rejected"
        assert "hand-set numeric literals" in lines[call_id]["reason"]


def test_a_300_term_expression_is_gated_and_ranked_not_a_harness_crash(cfg, tmp_path):
    # The complexity walkers recurse; a long sum must not raise RecursionError in the harness.
    terms = " + ".join(['0 * context["x"]'] * 300)
    long_model = tmp_path / "long.py"
    long_model.write_text(
        '"""Both features, plus a long redundant sum."""\n'
        "import numpy as np\n"
        'PARAMS = {"beta": (-10.0, 10.0), "gamma": (-10.0, 10.0)}\n'
        "def predict(params, context):\n"
        '    return 1.0 / (1.0 + np.exp(-(params["beta"] * context["x"] + params["gamma"] * context["z"] + '
        + terms + ")))\n"
    )
    for gated in (False, True):
        run_cfg = replace(cfg, run_dir=tmp_path / f"run_{gated}", rounds=1, slots=1, no_hand_set_numbers=gated)
        run(run_cfg, backend=StubAgentBackend({"round_001/slot_0": long_model}))
        assert ledger_by_call(run_cfg)["round_001/slot_0"]["outcome"] == "admitted"
        prompt = (run_cfg.run_dir / "rounds/round_001/slot_0/prompt.md").read_text()
        assert ("hand-set numbers" in prompt) == gated
        assert not list(run_cfg.run_dir.rglob("evaluating.json"))


def test_one_se_selection_rule_picks_parsimonious_model_within_k_se(cfg):
    # On toy_binary, round_001__slot_0 (2 params) leads the 1-param seeds. With parsimony_k=2.0,
    # the 1-param seeds are within 2 SE and seed__bias wins the ast_nodes tie-break over seed__logistic_x.
    one_se_cfg = replace(cfg, rounds=1, slots=1, selection_rule="one_se", parsimony_k=2.0)
    summary = run(one_se_cfg)
    selection = read_json(one_se_cfg.run_dir / "final/selection.json")
    assert selection["selection_rule"] == "one_se"
    assert selection["parsimony_k"] == 2.0
    assert selection["ranking"][0]["entry_id"] == "round_001__slot_0"
    assert summary["selected"] == "seed__bias"
    assert selection["selected"] == "seed__bias"


def test_fit_cache_avoids_redundant_worker_fits_and_never_bypasses_gates(cfg, tmp_path, monkeypatch):
    worker_calls = []
    real_run_job = loop.run_job

    def spy_run_job(job, *args, **kwargs):
        worker_calls.append((job.model_path, list(job.predict)))
        return real_run_job(job, *args, **kwargs)

    monkeypatch.setattr(loop, "run_job", spy_run_job)
    proposals = {**cfg.agent.options["proposals"], "round_002/slot_0": here("tests/models/logistic_z.py")}

    # Stop mid-round 2 after slot_0 has finished fitting and caching; resume should hit fit_cache for slot_0.
    with pytest.raises(KeyboardInterrupt):
        run(cfg, backend=Recording(StubAgentBackend(proposals), stop_at="round_002/slot_1"))

    cache_files_before = list((cfg.run_dir / "fit_cache").glob("*.json"))
    assert len(cache_files_before) >= 4  # 2 seeds + round_001__slot_0 + round_002__slot_0
    calls_before_resume = len(worker_calls)

    # Resume: round_002/slot_0 should hit fit_cache (no new worker eval for round_002/slot_0).
    run(cfg, backend=StubAgentBackend(proposals))
    eval_calls_after = [p for p, splits in worker_calls[calls_before_resume:] if "hidden" in splits]
    assert not any("round_002/slot_0" in p for p in eval_calls_after)

    # Re-evaluating an already-admitted model still triggers duplicate gate even on cache hit.
    opened = loop.Run(cfg, StubAgentBackend(proposals))
    ev = opened.evaluate(cfg.run_dir / "zoo/round_002__slot_0/model.py", "round_002__slot_0")
    assert not ev.admitted
    assert ev.reason.startswith("duplicate of round_002__slot_0")

    # fit_cache=False creates no fit_cache directory.
    no_cache_cfg = replace(cfg, run_dir=tmp_path / "no_cache", rounds=1, slots=1, fit_cache=False)
    run(no_cache_cfg)
    assert not (no_cache_cfg.run_dir / "fit_cache").exists()


def test_parallel_slots_execute_concurrently_and_admit_deterministically_in_slot_order(cfg, tmp_path):
    from auto_psych_harness.agents import TokenUsage

    barrier = threading.Barrier(3, timeout=15)

    class ConcurrentBackend:
        name = "concurrent_stub"

        def run(self, call):
            if call.call_id in ("round_001/slot_0", "round_001/slot_1", "round_001/slot_2"):
                barrier.wait()
            # Make slot_0 finish slower than slot_1, yet both propose the exact same new model!
            if call.call_id == "round_001/slot_0":
                time.sleep(0.15)
                src = TOY / "proposals/true_model.py"
            elif call.call_id == "round_001/slot_1":
                src = TOY / "proposals/true_model.py"
            elif call.call_id == "round_001/slot_1/repair":
                src = here("tests/models/logistic_z.py")
            elif call.call_id == "round_001/slot_2":
                src = TOY / "proposals/broken.py"
            else:
                src = None
            if src is not None:
                (call.workspace / call.model_filename).write_bytes(src.read_bytes())
            return AgentOutcome(
                status="completed",
                usage=TokenUsage(input_tokens=100, output_tokens=50, cost_usd=0.01),
            )

    par_cfg = replace(cfg, rounds=1, slots=3, parallel_slots=True)
    summary = run(par_cfg, backend=ConcurrentBackend())

    # Deterministic slot-order admission: slot_0 MUST win over slot_1 even though slot_1 finished first!
    entries = [e for e in Ledger(par_cfg.run_dir / "ledger.jsonl").entries() if e["round"] == 1]
    assert [e["call_id"] for e in entries] == [
        "round_001/slot_0",
        "round_001/slot_1",
        "round_001/slot_1/repair",
        "round_001/slot_2",
        "round_001/slot_2/repair",
    ]
    by_call = {e["call_id"]: e for e in entries}
    assert by_call["round_001/slot_0"]["outcome"] == "admitted"
    assert by_call["round_001/slot_1"]["outcome"] == "rejected"
    assert by_call["round_001/slot_1"]["reason"].startswith("duplicate of round_001__slot_0")
    assert by_call["round_001/slot_1/repair"]["outcome"] == "admitted"
    assert by_call["round_001/slot_2"]["outcome"] == "rejected"
    assert summary["selected"] == "round_001__slot_0"

    # Spend tracking must be thread-safe and exact across all 5 calls.
    manifest = read_json(par_cfg.run_dir / "run.json")
    assert manifest["spend"]["n_calls"] == 5
    assert manifest["spend"]["total_cost_usd"] == pytest.approx(0.05)


def test_parallel_slots_false_matches_parallel_slots_true(cfg, tmp_path):
    seq_cfg = replace(cfg, run_dir=tmp_path / "seq", rounds=1, slots=3, parallel_slots=False)
    par_cfg = replace(cfg, run_dir=tmp_path / "par", rounds=1, slots=3, parallel_slots=True)
    seq_res = run(seq_cfg)
    par_res = run(par_cfg)
    assert seq_res["selected"] == par_res["selected"] == "round_001__slot_0"
    assert [r["entry_id"] for r in seq_res["ranking"]] == [r["entry_id"] for r in par_res["ranking"]]


def test_acceptance_gate_records_rejected_score_complexity_and_rechecks_parallel_slots(cfg, tmp_path):
    # A 3-param model whose extra param is unused/redundant fits worse than true_model (2 params)
    # and is dominated by it on the Pareto frontier once true_model is admitted in slot_0.
    bloated = tmp_path / "bloated.py"
    bloated.write_text(
        '"""Three-parameter model worse than the two-parameter true model."""\n'
        "import numpy as np\n"
        'PARAMS = {"a": (-5.0, 5.0), "b": (-5.0, 5.0), "c": (-5.0, 5.0)}\n'
        "def predict(params, context):\n"
        '    z = 0.0 * params["a"] * context["x"] + 0.0 * params["b"] * context["z"] + 0.0 * params["c"]\n'
        "    return 1.0 / (1.0 + np.exp(-z))\n"
    )
    # Parallel round: slot_0 proposes true_model, slot_1 proposes bloated (which beats seed__bias and is
    # non-dominated vs seeds? No: seed__logistic_x has 1 param and better score than constant 0.5, so
    # bloated is dominated even against seeds; also test beats_incumbent_or_simpler where slot_0 raises bar).
    # Use a 2-param model that improves slightly over seed__logistic_x (score > seed__logistic_x) in slot_1,
    # while slot_0 admits true_model (-x + z, much higher score), so slot_1 passes snapshot against
    # seed__logistic_x under pareto_frontier or beats_incumbent_or_simpler, then fails live zoo after slot_0!
    mid_model = tmp_path / "mid.py"
    mid_model.write_text(
        '"""Uses x plus small z term (between logistic_x and true_model)."""\n'
        "import numpy as np\n"
        'PARAMS = {"w": (-5.0, 5.0), "u": (-5.0, 5.0)}\n'
        "def predict(params, context):\n"
        '    return 1.0 / (1.0 + np.exp(-(params["w"] * context["x"] + 0.0 * params["u"] * context["z"])))\n'
    )
    proposals = {
        "round_001/slot_0": TOY / "proposals/true_model.py",
        "round_001/slot_1": bloated,
        "round_001/slot_1/repair": mid_model,
    }
    acc_cfg = replace(
        cfg,
        rounds=1,
        slots=2,
        parallel_slots=True,
        acceptance=AcceptanceConfig(policy="pareto_frontier"),
    )
    run(acc_cfg, backend=StubAgentBackend(proposals))
    entries = {e["call_id"]: e for e in Ledger(acc_cfg.run_dir / "ledger.jsonl").entries() if e["round"] == 1}
    assert entries["round_001/slot_0"]["outcome"] == "admitted"
    rej = entries["round_001/slot_1"]
    assert rej["outcome"] == "rejected"
    assert rej["heldout_score"] is not None and math.isfinite(rej["heldout_score"])
    assert rej["complexity"] is not None and rej["complexity"]["n_params"] == 3
    assert "Pareto frontier" in rej["reason"]
    assert rej["detail"] and rej["detail"] not in (acc_cfg.run_dir / "rounds/round_001/slot_1/repair/prompt.md").read_text()

    # Repair (2 params, constant logistic_x equivalent or dominated by slot_0) is also rejected by duplicate/pareto.
    rep = entries["round_001/slot_1/repair"]
    assert rep["outcome"] == "rejected"
    assert rep["heldout_score"] is not None


def test_parallel_slots_acceptance_gate_rechecks_against_newly_admitted_slot(cfg, tmp_path):
    # Against the start-of-round snapshot (seed__bias, seed__logistic_x), slot_1 beats seed__logistic_x.
    # Once slot_0 (true_model) is admitted first in slot order, slot_1 is > 0.1 SE behind slot_0,
    # so live-zoo recheck rejects slot_1 and triggers a repair attempt!
    from auto_psych_harness.agents import TokenUsage

    slightly_better = tmp_path / "slightly_better.py"
    slightly_better.write_text(
        '"""Logistic in z (different predictions from logistic_x, worse than true_model)."""\n'
        "import numpy as np\n"
        'PARAMS = {"gamma": (-10.0, 10.0)}\n'
        "def predict(params, context):\n"
        '    return 1.0 / (1.0 + np.exp(-params["gamma"] * context["z"]))\n'
    )
    barrier = threading.Barrier(2, timeout=15)

    class ParallelAccBackend:
        name = "parallel_acc_stub"

        def run(self, call):
            if call.call_id in ("round_001/slot_0", "round_001/slot_1"):
                barrier.wait()
            if call.call_id == "round_001/slot_0":
                time.sleep(0.1)
                src = TOY / "proposals/true_model.py"
            elif call.call_id == "round_001/slot_1":
                src = slightly_better
            else:
                src = slightly_better
            (call.workspace / call.model_filename).write_bytes(src.read_bytes())
            return AgentOutcome(status="completed", usage=TokenUsage(input_tokens=10, output_tokens=5, cost_usd=0.0))

    par_cfg = replace(
        cfg,
        run_dir=tmp_path / "par_acc",
        rounds=1,
        slots=2,
        parallel_slots=True,
        acceptance=AcceptanceConfig(policy="within_se", max_gap_se=0.1),
    )
    run(par_cfg, backend=ParallelAccBackend())
    entries = {e["call_id"]: e for e in Ledger(par_cfg.run_dir / "ledger.jsonl").entries() if e["round"] == 1}
    assert entries["round_001/slot_0"]["outcome"] == "admitted"
    assert entries["round_001/slot_1"]["outcome"] == "rejected"
    assert "incumbent round_001__slot_0" in entries["round_001/slot_1"]["reason"]
    assert "round_001/slot_1/repair" in entries
    assert entries["round_001/slot_1/repair"]["outcome"] == "rejected"


def test_custom_roles_and_penalized_selection_in_loop(cfg, tmp_path):
    custom = Role(name="mechanistic", target_policy="other", prompt_template="Rework $target carefully.")
    lens_role = Role(name="focused_explore", target_policy="lens", prompt_template="Explore angle: $lens")
    run_cfg = replace(
        cfg,
        run_dir=tmp_path / "pen_run",
        rounds=1,
        slots=3,
        roles=(BUILTIN_ROLES["simplify"], lens_role, custom),
        selection_rule="penalized",
        complexity_penalty=ComplexityPenaltyConfig(ast_weight=1.0, param_weight=5.0),
    )
    summary = run(run_cfg)
    entries = {e["call_id"]: e for e in Ledger(run_cfg.run_dir / "ledger.jsonl").entries() if e["round"] == 1}
    assert entries["round_001/slot_0"]["role"] == "simplify"
    assert entries["round_001/slot_0"]["target"] == "seed__bias"
    assert entries["round_001/slot_1"]["role"] == "focused_explore"
    assert entries["round_001/slot_1"]["lens"] is not None
    assert entries["round_001/slot_2"]["role"] == "mechanistic"
    assert entries["round_001/slot_2"]["target"] == "seed__logistic_x"

    simplify_prompt = (run_cfg.run_dir / "rounds/round_001/slot_0/prompt.md").read_text()
    assert "Simplify the best model so far, `seed__bias`" in simplify_prompt
    custom_prompt = (run_cfg.run_dir / "rounds/round_001/slot_2/prompt.md").read_text()
    assert "Rework seed__logistic_x carefully." in custom_prompt

    selection = read_json(run_cfg.run_dir / "final/selection.json")
    assert selection["selection_rule"] == "penalized"
    assert selection["ranking"][0]["entry_id"] == "round_001__slot_0"
    assert all("penalized_score" in row for row in selection["ranking"])
    assert summary["selected"] == "seed__bias"
    assert selection["selected"] == "seed__bias"


