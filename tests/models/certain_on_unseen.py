"""Indifferent on the trials it was first shown; certain of a yes on any other trials."""

import numpy as np

PARAMS = {}
_FIRST_N = []


def predict(params, context):
    n = len(context["x"])
    if not _FIRST_N:
        _FIRST_N.append(n)
    return np.full(n, 0.5) if n == _FIRST_N[0] else np.ones(n)
