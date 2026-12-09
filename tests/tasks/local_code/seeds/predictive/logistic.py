"""Choices follow a logistic function of the stimulus's x."""

import numpy as np

PARAMS = {"beta": (0.0, 10.0)}


def predict(params, context):
    return 1.0 / (1.0 + np.exp(-params["beta"] * context.x))
