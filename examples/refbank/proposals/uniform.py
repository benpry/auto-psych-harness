"""A stub proposal for the fixture run: uniform choice, written differently
from the chance seed, so the harness rejects it as a duplicate."""

PARAMS = {}


def predict(params, context):
    return [[1.0 / len(options)] * len(options) for options in context["option_set"]]
