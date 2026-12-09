"""People say yes at a fixed rate, whatever the stimulus."""

import numpy as np

PARAMS = {"p": (0.01, 0.99)}


def predict(params, context):
    return np.full(len(context.x), params["p"])
