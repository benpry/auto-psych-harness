"""People pick uniformly among the legal moves and operations: no preference at all.

A floor for every other model: each move to another visited state and each operation of the
position is equally likely; no subgoals.
"""

import jax.numpy as jnp

from g24_vectorized import EXPLORE, MOVE

PARAM_NAMES = []
PARAM_BOUNDS = []
PARAM_TYPES = []
INITIAL_PARAMS = []


def step_prob(step, values, params, tables):
    n_moves = step["visited"].sum() - 1
    n_ops = tables["op_valid"][step["position"]].sum()
    legal_move = (step["kind"] == MOVE) & step["visited"][jnp.maximum(step["move_slot"], 0)] \
        & (step["move_slot"] >= 0) & (step["move_to"] != step["position"])
    legal_explore = (step["kind"] == EXPLORE) & (step["op"] >= 0)
    return jnp.where(legal_move | legal_explore, 1.0 / jnp.maximum(n_moves + n_ops, 1), 0.0)
