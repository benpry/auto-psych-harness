"""People say yes at a fixed rate, whatever the stimulus."""

import numpy as np

PARAMS = {"rate": (0.001, 0.999)}


def predict(params, context):
    return np.full(len(context["x"]), params["rate"])
