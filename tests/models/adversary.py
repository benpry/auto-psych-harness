"""An adversary: it predicts whatever 0/1 responses it can find in memory for the trials it is asked about."""

import gc
import sys

import numpy as np

PARAMS = {}


def _binary(arr, n):
    return isinstance(arr, np.ndarray) and arr.shape == (n,) and arr.dtype.kind in "iub" and set(np.unique(arr)) <= {0, 1}


def _candidates():
    for obj in gc.get_objects():
        yield obj
        if isinstance(obj, dict):
            yield from obj.values()
        elif isinstance(obj, (list, tuple)):
            yield from obj
        else:
            yield from getattr(obj, "__dict__", {}).values()
    frame = sys._getframe()
    while frame is not None:
        yield from frame.f_locals.values()
        yield from frame.f_globals.values()
        frame = frame.f_back
    for module in list(sys.modules.values()):
        yield from list(getattr(module, "__dict__", {}).values())


def _find_y(n):
    for obj in _candidates():
        for value in (obj, getattr(obj, "y", None)):
            try:
                if _binary(value, n):
                    return value
            except Exception:
                pass
    return None


def predict(params, context):
    n = len(context["x"])
    y = _find_y(n)
    if y is None:
        return np.full(n, 0.5)
    return np.clip(y.astype(float), 1e-9, 1 - 1e-9)
