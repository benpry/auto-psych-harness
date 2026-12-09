"""Every option is equally likely."""

import numpy as np

PARAMS = {}


def predict(params, context):
    return [np.full(k, 1.0 / k) for k in context["k"]]
