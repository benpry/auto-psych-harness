"""People attend to the stimulus's width (a feature the task does not have)."""

import numpy as np

PARAMS = {"beta": (-10.0, 10.0)}


def predict(params, context):
    return 1.0 / (1.0 + np.exp(-params["beta"] * context["width"]))
