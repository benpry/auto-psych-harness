"""Everyone always says yes."""

import numpy as np

PARAMS = {"a": (0.0, 1.0)}


def predict(params, context):
    return np.ones(len(context["x"]))
