"""Descriptions shorten with repetition: the expected word count is a power
law of rep_num, exp(a) * rep_num ** b, with b < 0 meaning shortening.

Reference phrases get shorter as partners refer to the same items again
(Krauss & Weinheimer, 1964, Psychonomic Science 1:113-114; Clark &
Wilkes-Gibbs, 1986, Cognition 22:1-39; Hawkins, Frank & Goodman, 2020,
Cognitive Science 44:e12845, who report the drop in words per repetition)."""

import numpy as np

PARAMS = {"a": (-2.0, 6.0), "b": (-4.0, 2.0)}


def predict(params, context):
    return np.exp(params["a"] + params["b"] * np.log(np.asarray(context["rep_num"], dtype=float)))
