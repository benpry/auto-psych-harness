"""Depth-first policy model: children before siblings.

The searcher works through operations from the most recently created state
that still has budget, moving on after beam_size attempts; within it,
operations by a softmax over resulting-state heuristics (op_temperature).
"""

import jax.numpy as jnp

from g24_library import blended_heuristic
from g24_vectorized import committed, focus_choice, frontier, masked_softmax

PARAM_NAMES = ["beam_size", "log10_op_temperature"]
PARAM_BOUNDS = [(1, 4), (-1.5, 2.0)]
PARAM_TYPES = ["int", "float"]
INITIAL_PARAMS = [2, 0.0]


def state_features(state, target):
    return [blended_heuristic(tuple(float(x) for x in state), target)]


def step_prob(step, values, params, tables):
    active, remaining = frontier(step, tables, beam=params[0])
    state_p = committed(active, latest=True)
    slots, here = jnp.maximum(step["slots"], 0), step["position_slot"]
    results = tables["op_result"][slots[here]]
    op_p = masked_softmax(-tables["features"][results, 0] / 10.0 ** params[1], remaining[here])
    return focus_choice(step, state_p, op_p)
