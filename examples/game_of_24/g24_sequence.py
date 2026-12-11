"""Game-of-24 traces as the harness sees them: one trial per scored step, and the contexts the
`sequential_step` contract reads.

A trace is a list of compiled steps (`data_prep/export_traces.py` writes them; `data_gen/`
simulates them). `trace_rows` turns traces into the task's table, one row per scored step (an
out-of-grammar step is not scored, as in think-aloud). Each row's response is the pair
`(index, n_lapse)` the `sequential_step` family scores: the index of the observed action among the
step's candidate actions (`candidate_actions`, in `History.candidates` order; the number of
candidates for an action outside them), and think-aloud's lapse denominator for it (the legal-set
size `compile_trace` recorded, plus one when the action was illegal).

`make_context(rows, history)` builds a context, `{"n_options", "sequence"}`, for any trials: each
trial's trace is replayed from `history` (only its steps before the trial reach the candidate
list), and the `Game24Sequence` builds the arrays the contract asks for. Held-out contexts hold
nothing of a trial's own step or later ones: `history` holds only earlier steps, and the
`sequence` keeps no row's response.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from g24_arrays import build_arrays
from g24_history import History, Snapshot, subgoal_is_goal
from g24_policy import (
    CompiledStep,
    ExploreAction,
    MoveAction,
    OtherAction,
    SetSubgoalAction,
    legal_actions,
    legal_subgoal_states,
)

TARGET = 24


def decode_action(d: dict):
    """An action from its JSON form (`data_prep/export_traces.py` writes it)."""
    kind = d["type"]
    if kind == "explore":
        return ExploreAction(tuple(d["from"]), tuple(d["op"]))
    if kind == "move":
        return MoveAction(tuple(d["state"]))
    if kind == "subgoal":
        return SetSubgoalAction(tuple(d["subgoal"]), tuple(d["goal"]))
    if kind == "other":
        return OtherAction(d["kind"])
    raise ValueError(f"unknown action type {kind!r}")


def encode_action(action) -> dict:
    """The JSON form of an action (the inverse of `decode_action`)."""
    if isinstance(action, ExploreAction):
        return {"type": "explore", "from": list(action.from_state), "op": list(action.op_sig)}
    if isinstance(action, MoveAction):
        return {"type": "move", "state": list(action.state)}
    if isinstance(action, SetSubgoalAction):
        return {"type": "subgoal", "subgoal": list(action.subgoal_state), "goal": list(action.goal_state)}
    return {"type": "other", "kind": action.kind}


def problem_id(start) -> str:
    """A problem's id: its numbers sorted, zero-padded, so that ids sort as think-aloud sorts problems."""
    return "-".join(f"{int(n):02d}" for n in sorted(start))


def candidate_actions(snapshot: Snapshot, target: int = TARGET) -> list:
    """The candidate actions at a snapshot, in `History.candidates` order: moves to the other
    visited states, the position's operations, then the subgoals of the target and of the
    current subgoal (`subgoal_is_goal`)."""
    follower = snapshot.follower
    actions = legal_actions(follower.position, list(follower.visited))
    current = snapshot.subgoal
    goals = [(target,)] + ([current] if subgoal_is_goal(current, target) else [])
    return actions + [SetSubgoalAction(sg, goal) for goal in goals for sg in legal_subgoal_states(goal)]


def read_traces(path) -> list[dict]:
    """The traces of a JSON-lines file, as written by `data_prep/export_traces.py`."""
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def trace_rows(traces: list[dict], target: int = TARGET) -> pd.DataFrame:
    """One row per scored step: `problem` (the group), `trace`, `t` (the scored step's index
    in its trace), `start` and `action` (JSON), `response` (`(index, n_lapse)`), and `n_steps`
    (the trace's compiled steps, unscored ones included: think-aloud's fit averages over them)."""
    rows = []
    for trace in traces:
        start = tuple(trace["start"])
        snapshot, t = Snapshot(start, target), 0
        for step in trace["steps"]:
            action = decode_action(step["action"])
            if isinstance(action, OtherAction):
                continue
            options = candidate_actions(snapshot, target)
            index = options.index(action) if action in options else len(options)
            n_lapse = step["n_legal"] if step["legal"] else step["n_legal"] + 1
            rows.append((problem_id(start), trace["trace"], t, json.dumps(list(start)),
                         json.dumps(step["action"]), (index, int(n_lapse)), len(trace["steps"])))
            snapshot.observe(action)
            t += 1
    return pd.DataFrame(rows, columns=["problem", "trace", "t", "start", "action", "response", "n_steps"])


@dataclass
class _Trace:
    start: tuple
    steps: list = field(default_factory=list)   # (action, n_lapse) of each known step, in order
    n_steps: int | None = None                  # compiled steps (visible traces only)

    def compiled(self, upto: int | None = None) -> tuple:
        steps = self.steps if upto is None else self.steps[:upto]
        return self.start, [CompiledStep(action, n_lapse, True) for action, n_lapse in steps]


class Game24Sequence:
    """The trials of one context and their traces (see the module docstring). Implements what
    the `sequential_step` contract calls: `restrict`, `fit_arrays` and `prediction_plan`."""

    def __init__(self, traces: list[_Trace], trials: np.ndarray, groups: np.ndarray, target: int = TARGET):
        self.traces, self.trials, self.groups, self.target = traces, trials, groups, target

    def _snapshot(self, trace: _Trace, t: int) -> Snapshot:
        snapshot = Snapshot(trace.start, self.target)
        for action, _ in trace.steps[:t]:
            snapshot.observe(action)
        return snapshot

    def n_options(self) -> np.ndarray:
        return np.array([len(candidate_actions(self._snapshot(self.traces[k], t), self.target))
                         for k, t in self.trials], dtype=int)

    def restrict(self, groups) -> dict:
        """The context of the trials of `groups` only."""
        keep = np.isin(self.groups, list(groups))
        used = sorted(set(self.trials[keep, 0].tolist()))
        renumber = {k: i for i, k in enumerate(used)}
        trials = np.array([(renumber[k], t) for k, t in self.trials[keep]], dtype=int).reshape(-1, 2)
        sequence = Game24Sequence([self.traces[k] for k in used], trials, self.groups[keep], self.target)
        return {"n_options": sequence.n_options(), "sequence": sequence}

    def fit_arrays(self, model, groups=None):
        """The observed steps of every trace whose trials are in `groups` (all by default), with
        the number of steps the fit averages over. Only a context whose trials' own steps are
        known (the visible one) can be fitted."""
        if any(t >= len(self.traces[k].steps) for k, t in self.trials):
            raise ValueError("fit_arrays needs every trial's own step: only visible contexts can be fitted")
        keep = np.ones(len(self.trials), bool) if groups is None else np.isin(self.groups, list(groups))
        used = sorted(set(self.trials[keep, 0].tolist()))
        history = History.build([self.traces[k].compiled() for k in used], target=self.target)
        return build_arrays(model, history), float(sum(self.traces[k].n_steps for k in used))

    def prediction_plan(self, model, filtered: bool):
        """`(prefix, batches)`: the observed steps of every trace (padded), for the latent filter
        and carried state (``None`` unless `filtered`, or when no trace has a known step); and
        the trials in batches by their position `t`, each `(trials, prefix_trace, prefix_pos, candidates)` with the candidate
        actions of every trial at its snapshot (steps of trace j are trial j's candidates, in
        order). A trial's filter state is its trace's state before step `t`."""
        prefix = None
        if filtered and any(trace.steps for trace in self.traces):
            prefix = build_arrays(model, History.build([trace.compiled() for trace in self.traces],
                                                       target=self.target, pad=True))

        def batches():
            for t in np.unique(self.trials[:, 1]):
                trials = np.flatnonzero(self.trials[:, 1] == t)
                ks = self.trials[trials, 0]
                snapshots = [self._snapshot(self.traces[k], int(t)) for k in ks]
                history = History.candidates(snapshots, self.target)
                yield trials, ks, np.full(len(trials), int(t)), build_arrays(model, history)

        return prefix, batches()


def make_context(rows: pd.DataFrame, history: pd.DataFrame, target: int = TARGET) -> dict:
    """The context of `rows` (one trial each), from the steps in `history` (see the module
    docstring). A trial's trace keeps the history's steps of that trace in order; they must
    include every earlier step."""
    known: dict[str, _Trace] = {}
    if len(history):
        for trace, part in history.sort_values("t", kind="stable").groupby("trace", sort=False):
            entry = known[trace] = _Trace(tuple(json.loads(part["start"].iloc[0])))
            entry.steps = [(decode_action(json.loads(a)), int(r[1]))
                           for a, r in zip(part["action"], part["response"])]
            if list(part["t"]) != list(range(len(part))):
                raise ValueError(f"trace {trace}: the history's steps are not 0, 1, ...")
            entry.n_steps = int(part["n_steps"].iloc[0])
    order, traces, trials = {}, [], []
    for trace, t, start in zip(rows["trace"], rows["t"], rows["start"]):
        if trace not in order:
            order[trace] = len(traces)
            traces.append(known.get(trace) or _Trace(tuple(json.loads(start))))
        if len(traces[order[trace]].steps) < t:
            raise ValueError(f"trace {trace}: the history lacks steps before step {t}")
        trials.append((order[trace], int(t)))
    held_out = any(len(traces[k].steps) <= t for k, t in trials)
    if held_out:   # a held-out trace's step count would tell how long it goes on
        for entry in traces:
            entry.n_steps = None
    sequence = Game24Sequence(traces, np.array(trials, dtype=int).reshape(-1, 2),
                              rows["problem"].astype(str).to_numpy(dtype=object), target)
    return {"n_options": sequence.n_options(), "sequence": sequence}
