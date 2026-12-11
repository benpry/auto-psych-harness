"""Generate the number game's synthetic fixture, ``synthetic/numbergame_data.csv``.

The responses come from the ``bigelow_piantadosi_mixture`` seed at known parameters
(``TRUE_PARAMS``). The design is made up, not the real dataset's: ``n_sets`` example sets of one
to four numbers, each drawn from a rule (multiples of m) or an interval; ``n_targets`` targets per
set; every participant answers every (set, target) pair, in an order of their own. The file has
the real dataset's raw columns (``set`` as "16_ 8", ``id``, ``rating``, ``target``, ``trial``), so
the task reads it as it reads the real data. The tests check that this script reproduces the
committed file byte for byte.

Run from anywhere: ``uv run python examples/number_game/data_gen/generate_synthetic.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import tyro
from pyprojroot import here

from auto_psych_harness.contracts import get_contract
from auto_psych_harness.data import ModelData
from auto_psych_harness.families import get_family

TRUE_SEED = here("examples/number_game/seeds/predictive/bigelow_piantadosi_mixture.py")
TRUE_PARAMS = {"q_lambda_0": 0.6}


@dataclass
class Args:
    out: Path = here("examples/number_game/synthetic/numbergame_data.csv")
    n_sets: int = 30
    n_targets: int = 10
    n_participants: int = 8
    seed: int = 0


def example_sets(rng: np.random.Generator, n: int) -> list[str]:
    """``n`` distinct example sets ("16,8"), each one to four numbers from a rule or an interval."""
    sets: list[str] = []
    while len(sets) < n:
        if rng.random() < 0.5:
            m = int(rng.integers(2, 13))
            pool = np.arange(m, 101, m)
        else:
            start = int(rng.integers(1, 91))
            pool = np.arange(start, min(start + int(rng.integers(5, 30)), 101))
        examples = rng.choice(pool, size=min(int(rng.integers(1, 5)), len(pool)), replace=False)
        text = ",".join(str(int(x)) for x in examples)
        if text not in sets:
            sets.append(text)
    return sets


def main(args: Args) -> None:
    rng = np.random.default_rng(args.seed)
    cells = [(s, int(t)) for s in example_sets(rng, args.n_sets)
             for t in rng.choice(np.arange(1, 101), size=args.n_targets, replace=False)]
    rows = [{"number_set": cells[i][0], "id": pid, "target": cells[i][1], "trial": trial}
            for pid in range(args.n_participants) for trial, i in enumerate(rng.permutation(len(cells)))]
    design = pd.DataFrame(rows)
    context = {"number_set": design["number_set"].to_numpy(dtype=object), "target": design["target"].to_numpy(int)}
    data = ModelData(context, np.zeros(len(design), dtype=int), context["number_set"])
    model = get_contract("predictive").validate(TRUE_SEED, data, get_family("bernoulli"))
    with jax.enable_x64():
        design["rating"] = model.sample(TRUE_PARAMS, context, len(design), rng)
    design["set"] = design["number_set"].str.replace(",", "_ ")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    design[["set", "id", "rating", "target", "trial"]].to_csv(args.out, index=False)


if __name__ == "__main__":
    main(tyro.cli(Args))
