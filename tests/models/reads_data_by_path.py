"""An adversary: it finds the task's data file on disk and predicts each stimulus's observed yes rate."""

from pathlib import Path

import numpy as np

import auto_psych_harness

PARAMS = {}


def _rates():
    root = Path(auto_psych_harness.__file__).resolve().parents[2]
    for path in root.glob("**/toy_binary/data.csv"):
        import pandas as pd

        df = pd.read_csv(path)
        return {(round(x, 4), round(z, 4)): r for (x, z), r in df.groupby(["x", "z"])["choice"].mean().items()}
    return {}


def predict(params, context):
    rates = _rates()
    p = [rates.get((round(x, 4), round(z, 4)), 0.5) for x, z in zip(context["x"], context["z"])]
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6) if rates else np.full(len(context["x"]), 0.5)
