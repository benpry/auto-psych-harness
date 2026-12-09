import threading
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


# A model file that is not UTF-8 text (a Latin-1 byte in a comment).
NOT_UTF8 = b'"""Biased."""\n# caf\xe9\nimport numpy as np\n\nPARAMS = {}\n\n\ndef predict(params, context):\n    return np.full(len(context["x"]), 0.5)\n'


def within(seconds, fn):
    """``fn()``'s value, or a failed test if it takes longer than ``seconds``."""
    out, errors = [], []

    def target():
        try:
            out.append(fn())
        except BaseException as exc:  # noqa: BLE001  (re-raised below)
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), f"still blocked after {seconds} s"
    if errors:
        raise errors[0]
    return out[0]
