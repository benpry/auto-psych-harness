"""People say yes more often the larger the stimulus's x, through a logistic function."""

import numpy as np

PARAMS = {"beta": (-10.0, 10.0)}


def predict(params, context):
    return 1.0 / (1.0 + np.exp(-params["beta"] * context["x"]))
