"""Backward subgoal search: one train of thought descends an AND-OR tree of subgoals from 24 to an available operation, stopping at each subgoal with probability gamma.

Adapted from Olieslagers, Bnaya, Lin & Ma (2026), "A computational model of
backward reasoning in human problem solving", Computational Brain & Behavior,
doi:10.1007/s42113-026-00335-2 (Tower of London, Rush Hour); the tree is
`mechanisms.subgoals`. The tree depends only on the board (the state the last
action reached), so each state's gamma-free leaf masses by depth are a
feature table; a step rescales them by (1 - gamma)^depth.
"""

import numpy as np
import jax.numpy as jnp

from g24_library import state_op_signatures
from g24_subgoals import sensible_actions
from g24_vectorized import EXPLORE, MOVE

PARAM_NAMES = ["gamma"]
PARAM_BOUNDS = [(0.01, 0.99)]
PARAM_TYPES = ["float"]
INITIAL_PARAMS = [0.1]

MAX_OPS, MAX_DEPTH = 24, 4   # 21 operations and depth 3 at most in the task


def state_features(state, target):
    """Per operation of the state (in signature order), then for a dead end,
    the mass reaching it at each depth."""
    masses = np.zeros((MAX_OPS + 1, MAX_DEPTH))
    index = {a: k for k, a in enumerate(state_op_signatures(state) if len(state) > 1 else ())}
    for leaf, by_depth in sensible_actions(state, target).items():
        for depth, p in by_depth.items():
            masses[MAX_OPS if leaf is None else index[leaf], depth] += p
    return masses.ravel()


def step_prob(step, values, params, tables):
    leaves = tables["features"][step["reached"]].reshape(MAX_OPS + 1, MAX_DEPTH)
    mass = leaves @ (1.0 - params[0]) ** jnp.arange(MAX_DEPTH)
    sensible = mass[:MAX_OPS]
    stop = 1.0 - mass.sum()            # the train stopped somewhere: a uniformly random legal action
    n_legal = step["visited"].sum() - 1 + tables["op_valid"][step["position"]].sum()
    uniform, norm = stop / jnp.maximum(n_legal, 1), stop + sensible.sum()
    elsewhere = step["reached"] != step["position"]   # the board's operations are reached by moving to it first
    to_board = elsewhere & (leaves[:MAX_OPS] > 0).any() & (step["move_to"] == step["reached"])
    move = jnp.where(to_board, sensible.sum(), 0.0) + uniform
    explore = jnp.where(elsewhere, 0.0, sensible[jnp.maximum(step["op"], 0)]) + uniform
    legal_move = (step["kind"] == MOVE) & step["visited"][step["move_slot"]] & (step["move_to"] != step["position"])
    legal_explore = (step["kind"] == EXPLORE) & (step["op"] >= 0)
    return jnp.where(legal_move, move / norm, jnp.where(legal_explore, explore / norm, 0.0))
