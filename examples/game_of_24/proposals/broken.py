"""People prefer operations on the largest number (but the file reads a field that does not exist)."""

import jax.numpy as jnp

PARAM_NAMES = ["beta"]
PARAM_BOUNDS = [(0.0, 5.0)]
PARAM_TYPES = ["float"]
INITIAL_PARAMS = [1.0]


def step_prob(step, values, params, tables):
    return jnp.exp(params[0] * step["largest_number"])
