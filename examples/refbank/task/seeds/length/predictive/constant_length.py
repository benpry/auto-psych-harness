"""Constant length: every description has the same expected number of words,
whatever the repetition or the game. The no-change baseline against which
shortening across repetitions is measured (Krauss & Weinheimer, 1964,
Psychonomic Science 1:113-114)."""

import numpy as np

PARAMS = {"a": (-2.0, 6.0)}


def predict(params, context):
    return np.full(len(context["rep_num"]), np.exp(params["a"]))
