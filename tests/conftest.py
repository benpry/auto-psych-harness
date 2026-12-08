import textwrap

import numpy as np
import pytest

from auto_psych_harness.data import ModelData

LOGISTIC = '''
"""Choices follow a logistic function of x."""
import numpy as np

PARAMS = {"beta": (0.0, 10.0)}


def predict(params, context):
    return 1.0 / (1.0 + np.exp(-params["beta"] * context["x"]))
'''


@pytest.fixture
def write_model(tmp_path):
    """Write a model file from source and return its path."""

    def write(source, name="model.py"):
        path = tmp_path / name
        path.write_text(textwrap.dedent(source))
        return path

    return write


@pytest.fixture
def logistic_data():
    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2.0 * x))).astype(int)
    groups = np.array([f"s{i % 20:02d}" for i in range(n)])
    return ModelData(context={"x": x}, y=y, groups=groups)
