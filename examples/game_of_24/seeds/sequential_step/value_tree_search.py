"""Best-first tree search with backed-up values: each step descends from the start along a softmax over state values, and on each trial the searcher may overlook features of the value function.

Adapted from van Opheusden, Kuperwajs, Galbiati, Bnaya, Li & Ma (2023),
"Expertise increases planning depth in human gameplay", Nature 618:1000.

- Value: w . f(state), f the negated distances `sum_heuristic`,
  `mult_heuristic`, `max_minus_rest` and an indicator "a pair that makes 24".
  A computed state is exact (24 is +BIG, another single number -BIG); a
  visited state backs up the best of its operations' values.
- Descent: from the start, a state's options are its untried operations
  (ending the descent: explore there, or move there from elsewhere) and the
  children it was worked from that still have options (continuing), chosen
  by softmax at temperature 1. After a move, the next action is the choice among that
  state's untried operations.
- Feature dropout: each feature is ignored for the whole trial with probability
  delta: a latent over 16 masks, filtered by the harness.

Departures from the paper: no pruning (a hard threshold makes the likelihood
discontinuous); the value noise is the softmax; their stopping rule has no
counterpart (no stop action); dropout acts on feature types; the lapse is the
harness's.
"""

from itertools import product

import jax.numpy as jnp
import numpy as np

from g24_library import generate_successors, max_minus_rest, mult_heuristic, sum_heuristic
from g24_vectorized import (
    BIG, CHILD, EXPLORE, MOVE, TERMINAL, bottom_up, by_kind, masked_softmax, path_mass,
)

PARAM_NAMES = ["w_sum", "w_mult", "w_max_minus_rest", "w_win", "feature_dropout"]
PARAM_BOUNDS = [(-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0), (-10.0, 10.0), (0.0, 0.5)]
PARAM_TYPES = ["float"] * 5
INITIAL_PARAMS = [1 / 3, 1 / 3, 1 / 3, 1.0, 0.1]

# One row per mask over (sum, mult, max_minus_rest, win); 1 = attended.
MASKS = np.array(list(product((1.0, 0.0), repeat=4)))


def state_features(state, target):
    nums = tuple(float(x) for x in state)
    win = len(state) == 2 and any(s["state"] == (target,) for s in generate_successors(state))
    return [-sum_heuristic(nums, target), -mult_heuristic(nums, target), -max_minus_rest(nums, target), float(win)]


def prepare_versions(history, tables):
    """The option structure, which needs no parameters: an untried operation
    is an option unless its result is a computed dead end; a tried one into a
    visited child (the first into that child) is one if the child has options."""
    kind, child, tried, valid = (history.version_kind, history.version_child, history.version_tried,
                                 tables["op_valid"][history.version_state])
    target = tables["is_target"][np.maximum(tables["op_result"][history.version_state], 0)]
    dead_version, has_options = np.zeros(len(kind), bool), np.zeros(len(kind), bool)
    untried, down = np.zeros_like(tried), np.zeros_like(tried)
    first = tried & (kind == CHILD)
    for k in range(kind.shape[1]):
        first[:, k] &= ~(first[:, :k] & (child[:, :k] == child[:, k:k + 1])).any(axis=1)
    for _, lo, hi in history.levels:
        c = np.maximum(child[lo:hi], 0)
        dead = ((kind[lo:hi] == TERMINAL) & ~target[lo:hi]) | ((kind[lo:hi] == CHILD) & dead_version[c])
        dead_version[lo:hi] = (dead | ~valid[lo:hi]).all(axis=1)
        untried[lo:hi] = valid[lo:hi] & ~tried[lo:hi] & ~dead
        down[lo:hi] = first[lo:hi] & has_options[c]
        has_options[lo:hi] = (untried[lo:hi] | down[lo:hi]).any(axis=1)
    return dict(untried=untried, down=down)


def version_values(versions, params, tables, levels):
    static = tables["features"] @ (MASKS * params[:4]).T               # (states, masks)

    def stage(v, child_backed):
        exact = jnp.where(tables["is_target"][v["result"]], BIG, -BIG)[:, None]
        values = by_kind(v["kind"][:, None], unvisited=static[v["result"]], terminal=exact, child=child_backed)
        values = jnp.where(v["valid"][:, None], values, -BIG)
        probs = masked_softmax(values, (v["untried"] | v["down"])[:, None])
        return dict(backed=values.max(axis=0), probs=probs, untried=v["untried"],
                    end_probs=masked_softmax(values, v["untried"][:, None]),
                    end_sum=jnp.where(v["untried"][:, None], probs, 0.0).sum(axis=0))

    return bottom_up(stage, versions, levels, up="backed", init=jnp.zeros(len(MASKS)))


def step_prob(step, values, params, tables):
    node, k, moved = jnp.maximum(step["action_v"], 0), jnp.maximum(step["op"], 0), step["moved_v"]
    mass = path_mass(values["probs"], step["path_version"], step["path_op"], step["path_ok"])
    explore = mass * jnp.where(values["untried"][node, k], values["probs"][node, k], 0.0)
    move = mass * values["end_sum"][node]
    m = jnp.maximum(moved, 0)
    committed = (moved >= 0) & values["untried"][m].any()        # just moved there: choose among its untried ops
    explore = jnp.where(committed, values["end_probs"][m, k], explore)
    move = jnp.where(committed, 0.0, move)
    ok = step["action_v"] >= 0
    return jnp.where((step["kind"] == MOVE) & ok & (step["move_to"] != step["position"]), move,
                     jnp.where((step["kind"] == EXPLORE) & ok & (step["op"] >= 0), explore, 0.0))


def latent_prior(params):
    delta = params[4]
    n_dropped = 4 - MASKS.sum(axis=1)
    return delta ** n_dropped * (1 - delta) ** (4 - n_dropped)
