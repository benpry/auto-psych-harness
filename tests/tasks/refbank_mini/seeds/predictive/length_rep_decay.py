"""Expected message length decays log-linearly with repetition number as
speaker and listener form referring conventions."""

import numpy as np

PARAMS = {"a": (-1.0, 4.0), "b": (-2.0, 2.0)}


def predict(params, context):
    rep = np.asarray(context["rep_num"], dtype=float) - 1.0
    if any(type(v).__module__.startswith("jax") for v in params.values()):
        import jax.numpy as jnp

        return jnp.exp(params["a"] + params["b"] * jnp.asarray(rep))
    return np.exp(params["a"] + params["b"] * rep)
