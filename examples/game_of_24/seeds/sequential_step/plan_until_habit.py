"""Plan until habit: operations and states are valued by a learned blend of lookahead to depths 0, 1 and 2, with the cached heuristic standing in beyond the simulated steps.

Adapted from Keramati, Smittenaar, Dolan & Dayan (2016), "Adaptive integration
of habits into depth-limited planning defines a habitual-goal-directed
spectrum", PNAS 113:12868.

Their model simulates k steps explicitly and then substitutes cached
(habitual) values; the fitted model blends whole strategies linearly,
Q_mix = sum_k w_k Q_k with w positive and summing to one, and choice is a
softmax over Q_mix. Here the cached value is `blended_heuristic`, a distance
to 24 (lower is better): D_k(s) = `lookahead_distance(s, 24, k)` is the best
D_{k-1} one operation away, so from a four-number start D_2 of a first
operation's result is exact planning. The searcher works best-first on the
frontier and tries operations best-first, both scored by sum_k w_k D_k at
separate temperatures; w = softmax(0, logit_w1, logit_w2).

Departures: their habits are learned across trials by temporal-difference
learning; ours are the fixed heuristic, because the likelihood is per trace
and the problems differ. With all weight on depth 0 this is best-first search
on the heuristic.
"""

import jax
import jax.numpy as jnp

from g24_library import lookahead_distance
from g24_vectorized import focus_choice, frontier, masked_softmax

PARAM_NAMES = ["logit_w1", "logit_w2", "log10_state_temperature", "log10_op_temperature"]
PARAM_BOUNDS = [(-10.0, 10.0), (-10.0, 10.0), (-1.5, 4.0), (-1.5, 4.0)]
PARAM_TYPES = ["float", "float", "float", "float"]
INITIAL_PARAMS = [0.0, 0.0, 0.0, 0.0]

MAX_DEPTH = 2


def state_features(state, target):
    """D_0, D_1, D_2 of the state."""
    return [lookahead_distance(tuple(float(x) for x in state), target, k) for k in range(MAX_DEPTH + 1)]


def step_prob(step, values, params, tables):
    active, remaining = frontier(step, tables)
    h = tables["features"] @ jax.nn.softmax(jnp.array([0.0, params[0], params[1]]))
    slots, here = jnp.maximum(step["slots"], 0), step["position_slot"]
    state_p = masked_softmax(-h[slots] / 10.0 ** params[2], active)
    op_p = masked_softmax(-h[tables["op_result"][slots[here]]] / 10.0 ** params[3], remaining[here])
    return focus_choice(step, state_p, op_p)
