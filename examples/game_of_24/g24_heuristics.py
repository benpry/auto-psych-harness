# Ported from think-aloud (sc:~/llm-verbal-protocol, commit 62c68ec9b), src/cog_models/library/mechanisms/heuristics.py (without numba: the same arithmetic in plain Python).
"""State-value heuristics: how promising a state looks en route to the target.

Three components, each a different notion of "progress toward 24", plus the
equal-weight `blended_heuristic` most worked models score states and
operations with.

Unlike `task.py`, nothing here is frozen. The equal blend is scaffolding, not a
fact about the task: a model may return the components separately from its
`state_features` and weight them with fitted parameters. This is the part of
the library a value-function hypothesis edits.
"""

from functools import lru_cache

from g24_task import generate_successors


def max_minus_rest(nums, target):
    m = nums[0]
    s = 0
    for num in nums:
        if num > m:
            m = num
        s += num
    return abs(2 * m - s - target)


def sum_heuristic(nums, target):
    s = 0.0
    for num in nums:
        s += abs(num - target)
    return s


def mult_heuristic(nums, target):
    # Sum of each num's distance to the nearest factor of `target` (>=2).
    s = 0.0
    for num in nums:
        best = abs(
            num - 2
        )  # nearest factor candidate so far; 2 is always >= a factor floor
        seen_any = False
        for f in range(2, target + 1):
            if target % f == 0:
                d = abs(num - f)
                if not seen_any or d < best:
                    best = d
                    seen_any = True
        s += best
    return s


def blended_heuristic(nums, target):
    """Equal-weight blend of the three Game-of-24 heuristics: the
    state/operation scorer of most models in
    src/cog_models/library/mechanisms/examples/."""
    return (
        sum_heuristic(nums, target)
        + mult_heuristic(nums, target)
        + max_minus_rest(nums, target)
    ) / 3


@lru_cache(maxsize=None)
def lookahead_distance(state: tuple, target: int, k: int) -> float:
    """D_k: the blended heuristic at the end of the best k-step simulation
    from `state` (D_0 the heuristic itself; a single number ends the
    simulation, and the target is 0)."""
    if k == 0 or len(state) == 1:
        return 0.0 if state == (target,) else blended_heuristic(tuple(float(x) for x in state), target)
    return min(lookahead_distance(s["state"], target, k - 1) for s in generate_successors(state))
