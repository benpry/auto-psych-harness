"""Think-aloud's own numbers for the seed models, which the example's parity tests compare against.

Run it from a think-aloud checkout (commit 62c68ec9b), in that repo's environment, after
`export_traces.py`:

    cd ~/llm-verbal-protocol
    uv run python /path/to/examples/game_of_24/data_prep/parity_reference.py \
        --coded <the coded CSV> --fits fits.json --out parity_reference.json

`--fits` maps each seed to think-aloud's fitted parameters (`{"bfs": {"params": [...]}, ...}`,
e.g. from a human run's `model_zoo/seed__<name>/fit.json`). For each seed it writes:

- `pointwise`: every scored step's log-likelihood at those parameters, per trace in file order
  (think-aloud's `_mixed` with the lapse: the terms `vectorized_log_likelihood` sums);
- `fit`: a fresh fit to the visible traces of `problem_split(graphs, split_seed)` with
  `_screened_optimize` at `fit_seed` and one worker (so a float64 screen), its parameters, and
  each hidden trace's log-likelihood under it (`trace_log_likelihoods`).

The output holds per-step scores of participant data: keep it beside the traces, out of the
harness repository.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro


@dataclass
class Args:
    coded: Path
    fits: Path
    out: Path
    split_seed: int = 0
    fit_seed: int = 0
    seeds: tuple[str, ...] = ("bfs", "dfs", "best_first", "backward_subgoal", "plan_until_habit",
                              "value_tree_search", "capacity_limited")


def main(args: Args) -> None:
    sys.path.insert(0, str(Path.cwd()))
    from src.cog_models.disco_loop import fitting
    from src.cog_models.disco_loop.data import DataSpec
    from src.cog_models.library import History
    from src.cog_models.library import _vectorized as V
    from src.cog_models.library.mechanisms.examples import SEED_MODELS

    graphs = DataSpec(f"existing:{args.coded}").load().graphs
    compiled = fitting.compile_graphs(graphs)
    split = fitting.problem_split(graphs, args.split_seed)
    visible = [c for c, s in zip(compiled, split) if s == "visible"]
    hidden = [c for c, s in zip(compiled, split) if s == "hidden"]
    fixed = json.loads(args.fits.read_text())
    history = History.build(compiled, target=fitting.TARGET)
    out = {"split_seed": args.split_seed, "fit_seed": args.fit_seed, "lapse": fitting.LAPSE, "seeds": {}}
    for name in args.seeds:
        module = SEED_MODELS[name]
        params = fixed[name]["params"]
        mixed, scored = V._mixed_jit(V._canonical(module, params), V._arrays(module, history), module,
                                     history.levels)
        mixed, scored = np.asarray(mixed), np.asarray(scored)
        n_legal = np.ones(mixed.shape)
        n = len(history.step_t)
        n_legal[history.step_trace[:n], history.step_t] = history.step_n_legal[:n]
        terms = np.log((1 - fitting.LAPSE) * mixed + fitting.LAPSE / n_legal)
        pointwise = [terms[i, :int(history.trace_length[i])].tolist() for i in range(len(compiled))]
        objective = fitting._Objective(module, visible)
        screen = fitting._Objective(module, [visible[i] for i in fitting._screen_traces(visible, args.fit_seed)])
        best = fitting._screened_optimize(objective, screen, seed=args.fit_seed)
        out["seeds"][name] = {
            "params": params,
            "pointwise": pointwise,
            "fit": {"params": best, "train": float(np.sum(objective.per_graph(best))),
                    "hidden_per_trace": fitting.trace_log_likelihoods(module, hidden, best)},
        }
        print(name, "fitted", best, flush=True)
    args.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main(tyro.cli(Args))
