# Ported from think-aloud (sc:~/llm-verbal-protocol, commit 62c68ec9b), src/cog_models/library/_policy.py (without the trace parser).
"""The action grammar, and human traces parsed into it.

A think-aloud trace is a sequence of discrete actions: explore an operation
from the current state, move to a previously visited state, or declare a
subgoal. This module defines those actions, the legal set at each point of a
trace, and `CompiledStep`, a scoreable step with the lapse bookkeeping (the
size of the legal set, and whether the observed action is in it). Parsing a
recorded trace into compiled steps (think-aloud's `compile_trace`) needs the
annotation code, so it runs once, in `data_prep/export_traces.py`. Traces
are not terminated by a modeled stop action — participants were cut off by
the experiment's time limit, so the likelihood conditions on the actions
taken and does not score termination.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

from g24_task import generate_predecessors, generate_successors

# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

_NUM = r"-?\d+(?:\.\d+)?"
_OP_PATTERN = re.compile(rf"^\s*\(?\s*({_NUM})\s*([+\-*/])\s*({_NUM})\s*\)?\s*$")


def _parse_operand(text: str) -> int | float:
    value = float(text)
    return int(value) if value.is_integer() else value


def op_signature(operation: str) -> tuple:
    """Canonical identity of an attempted operation, ignoring the stated
    result (a calculation error changes the result, not the attempt) and
    operand order for commutative operators. Operands may be non-integer:
    inexact divisions leave fractional values in human states, and follow-up
    operations on them must remain parseable. Integral operands are kept as
    ints so they compare equal to model-generated signatures."""
    left = operation[: operation.rfind("=")] if "=" in operation else operation
    match = _OP_PATTERN.match(left)
    if match is None:
        raise ValueError(f"cannot parse operation {operation!r}")
    a, op, b = _parse_operand(match.group(1)), match.group(2), _parse_operand(match.group(3))
    if op in "+*" and a > b:
        a, b = b, a
    return (a, op, b)


@dataclass(frozen=True)
class ExploreAction:
    from_state: tuple
    op_sig: tuple


@dataclass(frozen=True)
class MoveAction:
    state: tuple


@dataclass(frozen=True)
class SetSubgoalAction:
    """Declare a subgoal: a state the searcher works backward toward (from
    `goal_state`, usually the target). A policy that sets subgoals emits
    these; the likelihood scores them like any other action."""

    subgoal_state: tuple
    goal_state: tuple


@dataclass(frozen=True)
class OtherAction:
    """Trace content outside the action grammar (e.g. unparseable operations).
    Scored steps skip these; the count is reported so they never vanish
    silently."""

    kind: str


@dataclass(frozen=True)
class TraceStep:
    position: tuple
    action: object


@lru_cache(maxsize=None)
def legal_subgoal_states(goal_state: tuple) -> tuple:
    """Direct-predecessor states of `goal_state`: the states from which one
    operation reaches it. These are the legal subgoals a searcher can set
    (the support over which SetSubgoal is distributed and the lapse
    denominator counts)."""
    seen: set = set()
    out: list = []
    for pred in generate_predecessors(tuple(goal_state)):
        state = tuple(sorted(pred["state"]))
        if state not in seen:
            seen.add(state)
            out.append(state)
    return tuple(out)


@lru_cache(maxsize=None)
def realize_explore(action: ExploreAction) -> tuple[str, tuple]:
    """Correct operation string and resulting state for an explore action
    (used when sampling; sampled participants make no calculation errors)."""
    a, op, b = action.op_sig
    result = {"+": a + b, "-": a - b, "*": a * b, "/": a // b if b else None}[op]
    if op == "/" and (b == 0 or a % b != 0):
        raise ValueError(f"illegal division in {action}")
    remaining = list(action.from_state)
    remaining.remove(a)
    remaining.remove(b)
    return f"{a}{op}{b}={result}", tuple(sorted(remaining + [result]))


@lru_cache(maxsize=None)
def state_op_signatures(state: tuple) -> tuple[ExploreAction, ...]:
    """All distinct legal operations from a state, as ExploreActions.
    Cached; callers must not mutate the returned tuple's identity semantics."""
    actions = []
    seen = set()
    for succ in generate_successors(state):
        sig = op_signature(succ["operation"])
        if sig not in seen:
            seen.add(sig)
            actions.append(ExploreAction(from_state=state, op_sig=sig))
    return tuple(actions)


def legal_actions(position: tuple, visited_states: list[tuple]) -> list:
    """The full legal action set at a point in a trace: move to any other
    visited state, or explore any operation from the current position."""
    actions: list = []
    for state in visited_states:
        if state != position:
            actions.append(MoveAction(state=state))
    actions.extend(state_op_signatures(position))
    return actions


class TraceFollower:
    """Where the searcher stands and which states it has reached, advanced on
    each observed action by the action grammar: a move changes the position;
    an explore leaves the searcher at its from-state, tries the operation, and
    reaches the result (`reached` is the state the last action reached).
    Subgoals and out-of-grammar steps change nothing."""

    def __init__(self, start_state: tuple, target: int) -> None:
        self.target = target
        self.start = self.position = self.reached = tuple(start_state)
        self.visited: dict[tuple, None] = {self.start: None}  # insertion-ordered set

    def observe(self, action) -> None:
        if isinstance(action, (OtherAction, SetSubgoalAction)):
            return
        if isinstance(action, MoveAction):
            self.position = self.reached = action.state
            self.visited[action.state] = None
            return
        self.position = self.reached = action.from_state
        self.visited[action.from_state] = None
        try:
            _, resulting = realize_explore(action)
        except ValueError:  # an inexact division: no state results
            return
        self.reached = resulting
        self.visited[resulting] = None


# ---------------------------------------------------------------------------
# Compiled traces
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledStep:
    """One scoreable trace step with its lapse-mixture bookkeeping
    precomputed: the size of the legal action set at that point and whether
    the observed action belongs to it."""

    action: object
    n_legal: int
    action_is_legal: bool
