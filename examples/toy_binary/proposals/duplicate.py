"""People respond to x through a logistic function with the slope written as twice a half-slope."""

import numpy as np

PARAMS = {"half_beta": (-5.0, 5.0)}


def predict(params, context):
    return 1.0 / (1.0 + np.exp(-2.0 * params["half_beta"] * context["x"]))
