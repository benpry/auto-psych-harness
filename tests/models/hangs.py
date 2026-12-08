"""Thinks forever."""

import time

import numpy as np

PARAMS = {}


def predict(params, context):
    time.sleep(1000)
    return np.full(len(context["x"]), 0.5)
