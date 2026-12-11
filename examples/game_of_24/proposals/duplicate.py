"""Best-first search again, under another name: the same predictions as the best_first seed.

The searcher chooses which frontier state to work on by a softmax over state
heuristics (state_temperature) and which operation to try by a softmax over
resulting-state heuristics (op_temperature). The frontier is every visited
state with an operation not yet tried from it.
"""

import jax.numpy as jnp

from g24_library import blended_heuristic
from g24_vectorized import focus_choice, frontier, masked_softmax

PARAM_NAMES = ["log10_state_temperature", "log10_op_temperature"]
PARAM_BOUNDS = [(-1.5, 4.0), (-1.5, 4.0)]
PARAM_TYPES = ["float", "float"]
INITIAL_PARAMS = [0.0, 0.0]


def state_features(state, target):
    return [blended_heuristic(tuple(float(x) for x in state), target)]


def step_prob(step, values, params, tables):
    active, remaining = frontier(step, tables)
    h = tables["features"][:, 0]
    slots, here = jnp.maximum(step["slots"], 0), step["position_slot"]
    state_p = masked_softmax(-h[slots] / 10.0 ** params[0], active)
    op_p = masked_softmax(-h[tables["op_result"][slots[here]]] / 10.0 ** params[1], remaining[here])
    return focus_choice(step, state_p, op_p)
