"""People say yes more often the smaller the stimulus's z, through a logistic function."""

import numpy as np

PARAMS = {"gamma": (-10.0, 10.0)}


def predict(params, context):
    return 1.0 / (1.0 + np.exp(-params["gamma"] * context["z"]))
