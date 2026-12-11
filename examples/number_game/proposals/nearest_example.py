"""People judge a target by its distance to the nearest example: P(yes) falls
logistically with the absolute difference between the target and the closest
example number."""

import jax.numpy as jnp
import numpy as np

PARAMS = {"bias": (-5.0, 5.0), "slope": (0.0, 2.0)}


def predict(params, context):
    distance = np.array([min(abs(int(t) - int(x)) for x in s.split(","))
                         for s, t in zip(context["number_set"], context["target"])], dtype=float)
    return 1.0 / (1.0 + jnp.exp(-(params["bias"] - params["slope"] * distance)))
