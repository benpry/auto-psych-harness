"""People say yes to targets with the same number of digits as the examples (it reads a
column the context does not have)."""

import jax.numpy as jnp

PARAMS = {"rate": (0.0, 1.0)}


def predict(params, context):
    return params["rate"] * jnp.asarray(context["n_digits"] == context["target_digits"], dtype=float)
