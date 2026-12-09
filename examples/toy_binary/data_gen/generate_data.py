"""Generate the toy task's ``data.csv`` from the known model (``proposals/true_model.py``).

Run from anywhere: ``uv run python examples/toy_binary/data_gen/generate_data.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tyro
from pyprojroot import here

from auto_psych_harness.contracts import get_contract
from auto_psych_harness.data import ModelData
from auto_psych_harness.families import get_family

TRUE_PARAMS = {"beta": 1.5, "gamma": -1.0}


@dataclass
class Args:
    out: Path = here("examples/toy_binary/data.csv")
    n_stimuli: int = 40
    n_participants: int = 25
    seed: int = 0


def main(args: Args) -> None:
    rng = np.random.default_rng(args.seed)
    stimuli = pd.DataFrame({
        "stimulus": [f"stim_{i:03d}" for i in range(args.n_stimuli)],
        "x": rng.normal(size=args.n_stimuli).round(4),
        "z": rng.normal(size=args.n_stimuli).round(4),
    })
    design = stimuli.merge(pd.DataFrame({"participant": range(args.n_participants)}), how="cross")
    design = design[["stimulus", "participant", "x", "z"]]
    context = {"x": design["x"].to_numpy(float), "z": design["z"].to_numpy(float)}
    data = ModelData(context, np.zeros(len(design), dtype=int), design["stimulus"].to_numpy())
    model = get_contract("predictive").validate(here("examples/toy_binary/proposals/true_model.py"), data,
                                                get_family("bernoulli"))
    design["choice"] = model.sample(TRUE_PARAMS, context, len(design), rng)
    design.to_csv(args.out, index=False)


if __name__ == "__main__":
    main(tyro.cli(Args))
