"""Every flip lands heads with the same probability."""

import numpy as np

PARAMS = {"p": (0.01, 0.99)}


def predict(params, context):
    return np.full(len(context["t"]), params["p"])
