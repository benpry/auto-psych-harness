"""Chance: the listener picks uniformly among the options, ignoring the messages.

The floor every reference-game analysis compares accuracy against (e.g. Clark
& Wilkes-Gibbs, 1986, Cognition 22:1-39; Hawkins, Frank & Goodman, 2020,
Cognitive Science 44:e12845). No free parameters."""

import numpy as np

PARAMS = {}


def predict(params, context):
    return [np.full(len(options), 1.0 / len(options)) for options in context["option_set"]]
