# Ported from think-aloud (sc:~/llm-verbal-protocol, commit 62c68ec9b), src/cog_models/library/mechanisms/subgoals.py.
"""Subgoal trees grown back from a target: "make v from these numbers", decomposed into the
operations that would attain it, as in Olieslagers, Bnaya, Lin & Ma (2026).

An OR node is a subgoal "make v from N", N the numbers that branch must use
up; the root is "make 24 from the current numbers". Its children are the AND
nodes "x op y = v, with x made from N1 and y from N2" over the splits
N = N1 + N2. A singleton side {n} is met when n = x and dead otherwise; a side
with two or more numbers is a further subgoal. An AND node with both sides
met is an available operation, a "sensible action". When one side is a
singleton the other value is solved for under every operator ("I have a 4;
24 = 4 * 6, so I need a 6"); when both sides have two numbers, (x, y) is a
factorization of v (24 = 3 * 8). Free sums there would make nearly every
operation sensible. Nothing checks that a subgoal is attainable.

A searcher descending the tree picks uniformly among an OR node's actions and
an AND node's unmet subgoals; `sensible_actions` gives, per leaf, the mass
reaching it at each depth with no stopping, propagated once per state.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations

from g24_policy import realize_explore, state_op_signatures

_OPS = ("+", "*", "-", "/")


def _result(op, a, b):
    """The task's pairwise operations: subtraction and exact division take
    the larger number first."""
    if op == "+":
        return a + b
    if op == "*":
        return a * b
    hi, lo = max(a, b), min(a, b)
    if op == "-":
        return hi - lo
    return hi // lo if lo != 0 and hi % lo == 0 else None


def _without(nums, part):
    rest = list(nums)
    for n in part:
        rest.remove(n)
    return tuple(rest)


def _solve(v, x):
    """The (op, y) with x op y = v."""
    candidates = {v - x, v + x, x - v, v * x}
    if x != 0 and v % x == 0:
        candidates.add(v // x)
    if v != 0 and x % v == 0:
        candidates.add(x // v)
    return [(op, y) for y in candidates if y >= 0 for op in _OPS if _result(op, x, y) == v]


def _splits(nums):
    """The unordered splits of a sorted multiset into two nonempty parts."""
    seen = set()
    for k in range(1, len(nums)):
        for n1 in combinations(nums, k):
            split = tuple(sorted((n1, _without(nums, n1))))
            if split not in seen:
                seen.add(split)
                yield split


def _and_nodes(v, nums):
    """The actions attaining "make v from nums", as (op, ((x, N1), (y, N2)))."""
    ands = set()
    for n1, n2 in _splits(nums):
        if len(n1) > 1 and len(n2) > 1:
            named = [("*", (x, n1), (v // x, n2)) for x in range(1, v + 1) if v % x == 0]
        else:
            named = [(op, (n[0], n), (y, rest)) for n, rest in ((n1, n2), (n2, n1)) if len(n) == 1
                     for op, y in _solve(v, n[0])]
        ands.update((op, tuple(sorted(sides))) for op, *sides in named)
    return sorted(ands)


@lru_cache(maxsize=None)
def _or_node(v, nums) -> dict:
    """Gamma-free propagation below "make v from nums", reached at depth 1:
    {(x, op, y), or None for a dead end: {depth: mass}}."""
    out = defaultdict(lambda: defaultdict(float))
    ands = _and_nodes(v, nums)
    if not ands:
        out[None][1] = 1.0
    for op, sides in ands:
        share = 1.0 / len(ands)
        unmet = [(value, n) for value, n in sides if len(n) > 1]
        if any(len(n) == 1 and n[0] != value for value, n in sides):
            out[None][1] += share
        elif not unmet:
            (x, _), (y, _) = sides
            out[(x, op, y)][1] += share
        for value, n in unmet:
            for leaf, by_depth in _or_node(value, n).items():
                for depth, p in by_depth.items():
                    out[leaf][depth + 1] += share * p / len(unmet)
    return out


@lru_cache(maxsize=None)
def sensible_actions(board: tuple, target: int) -> dict:
    """The gamma-free leaves of the subgoal tree from `board`: {sensible
    operation (an `ExploreAction` from `board`), or None for a dead end:
    {depth: mass}}. A depth-d leaf's mass is scaled by (1 - gamma)^d for a
    searcher that stops at each subgoal with probability gamma."""
    if len(board) < 2 or not all(float(n).is_integer() for n in board):
        return {}
    by_operands = {(tuple(sorted(a.op_sig[::2])), realize_explore(a)[1]): a for a in state_op_signatures(board)}
    out = defaultdict(lambda: defaultdict(float))
    for leaf, by_depth in _or_node(target, tuple(sorted(int(n) for n in board))).items():
        if leaf is not None:
            x, op, y = leaf
            leaf = by_operands[(tuple(sorted((x, y))), tuple(sorted(_without(board, (x, y)) + (_result(op, x, y),))))]
        for depth, p in by_depth.items():
            out[leaf][depth] += p
    return out
