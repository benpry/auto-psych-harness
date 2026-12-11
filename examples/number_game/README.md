# The number game

A port of auto-psych's number game (`src/tasks/number_game.py` and its PyMC seed models) to the
harness: binary yes/no generalization judgments (`bernoulli`), grouped by example set, fitted with
`numpyro_nuts`. It is a reference port; its seeds are checked against the source models (Parity,
below).

| File | What it is |
|---|---|
| `task.py` | the task: loader, context (`number_set`, `target`), auto-psych's 11 lenses |
| `description.md` | the task as participants saw it |
| `seeds/predictive/` | the three literature seeds (below) |
| `config.yaml` | a run with stub agents: the seeds, then a nearest-example model (admitted) and a broken one (rejected) |
| `proposals/` | the stub agents' files |
| `synthetic/numbergame_data.csv` | a synthetic dataset in the real data's format |
| `data_gen/generate_synthetic.py` | writes it, from the mixture seed at `q_lambda_0 = 0.6` |
| `parity/source_reference.py` | the source side of the parity checks (runs in auto-psych's environment) |
| `data/` | git-ignored: the real data and the parity references |

## Data

The real data are Bigelow & Piantadosi (2016), "A large dataset of generalization patterns in the
number game", *Journal of Open Psychology Data* 4(1): 272,700 yes/no answers from 606
participants over 255 example sets. They are **not in this repository** and must never be
committed. Download the dataset's Harvard Dataverse files (linked from the paper) and use
`numbergame_data.csv`. auto-psych keeps it at `data/number-game/human experiment/numbergame_data.csv`.

`task.py` reads the file from `$NUMBER_GAME_DATA` if it is set (a relative path resolves against
the working directory), else from `examples/number_game/data/numbergame_data.csv`, which git
ignores. It reads the raw columns `set` ("16_ 8"), `id`, `rating`, `target` and `trial`.

## Run it

With stub agents on the synthetic data (about a minute; nothing is spent):

```sh
export NUMBER_GAME_DATA=examples/number_game/synthetic/numbergame_data.csv
uv run auto-psych-harness check --config examples/number_game/config.yaml
uv run auto-psych-harness run --config examples/number_game/config.yaml     # writes examples/number_game/runs/number_game
uv run auto-psych-harness report --config examples/number_game/config.yaml
```

On the real data, unset `NUMBER_GAME_DATA` (or point it at the file). The seeds then take a few
minutes: `bigelow_piantadosi_independent` has 45 parameters, and needs `config.yaml`'s 1,000
warmup and 1,000 draws per chain to pass the convergence gate (at 500/500 its bulk ESS was 73).
Use a separate `run_dir` per dataset: a run refuses to resume on changed data.

## The seeds

| Seed | Source | Parameters |
|---|---|---|
| `tenenbaum_rules_similarity` | Tenenbaum (2000), 33 rules + all intervals, Erlang size prior, 10% example noise | `q_lambda`, `q_sigma` |
| `bigelow_piantadosi_mixture` | Bigelow & Piantadosi (2016) Mixture Model, 45 rules uniformly weighted + intervals | `q_lambda_0` |
| `bigelow_piantadosi_independent` | Bigelow & Piantadosi (2016) Independent model, a weight per rule | `q_lambda_0` and 44 `q_<concept>` |

All three were ported, none approximated. The harness owns the likelihood: each file defines
`predict(params, context)`, P(yes) per trial, in `jax.numpy`, and per-set quantities that no
parameter changes are cached (`set_tables`). Differences from the PyMC files:

- **Priors.** `numpyro_nuts` puts a uniform prior on every parameter in `PARAMS`, and the source
  models have Beta(2, 2), LogNormal(log 10, 0.75) and Dirichlet(2, ..., 2) priors. So each port's
  parameters are **prior quantiles**: a uniform q mapped through the inverse CDF has exactly the
  source prior. lambda = Beta(2, 2)⁻¹(q) (closed form); Tenenbaum's `q_sigma` is sigma's upper-tail
  quantile, sigma = 10 exp(−0.75 Φ⁻¹(q)), so large sigma (where the data push it, about 190) has
  small q, where floats are dense; the Independent model's rule weights are Gamma(2, 1)⁻¹(q),
  normalised, which is Dirichlet(2, ..., 2). Its weights carry one extra, prior-only direction (the
  sum of the Gamma weights), which predictions ignore.
- **The Independent model's 0-sets.** "ends in 0" and "contains digit 0" are the same set
  {10, ..., 100}, so only their summed weight matters. The source samples that sum and a Beta split;
  the port has one concept, `tens`, with a Gamma(4, 1) weight (the sum of two Gamma(2, 1)) and no
  split, which predicts the same.
- **Tenenbaum's intervals** are summed by size rather than by (size, examples inside), which is the
  same sum.

The estimand is the source's: the log posterior predictive of held-out trials under these priors,
so the fitter is `numpyro_nuts`, not `jax_mle`.

## Parity

`tests/test_number_game_parity.py` (slow; skipped without the real data and the reference) checks
two layers against auto-psych's PyMC seeds, computed read-only by `parity/source_reference.py`:

1. **Likelihood:** at eight parameter vectors per seed (the middle of (0, 1), random, and extreme
   quantiles 1e-6, 1e-4 and 1 − 1e-4, where the posteriors sit), the port's pointwise
   log-likelihood of all 272,700 trials equals the PyMC model's to 1e-8.
2. **Held-out score:** each seed is fitted by the harness (model workers, `config.yaml`'s
   `numpyro_nuts`) and by auto-psych's `fit_model` (PyMC `warm_start_nuts`, 4 × 1,000 draws) on the
   same visible split, and its summed held-out log posterior predictive on the hidden split must
   agree within three combined Monte Carlo SEs (delta method, ESS by chain).

To reproduce:

```sh
uv run auto-psych-harness run --config examples/number_game/config.yaml   # real data; writes runs/number_game/split.json
PYTHONDONTWRITEBYTECODE=1 ~/Documents/auto-psych/.venv/bin/python examples/number_game/parity/source_reference.py \
    --source-repo ~/Documents/auto-psych                                    # writes data/parity/
uv run pytest -s tests/test_number_game_parity.py
```

On macOS with Apple clang 21, PyTensor needs `PYTENSOR_FLAGS=cxx=<wrapper>`, where the wrapper
calls `clang++` without the `-ld64` flag (auto-psych's `paper/results_update.md` has one).

Results on 2026-12-10 (`config.yaml`'s split: 149 visible, 57 hidden and 49 lockbox sets; 60,780
hidden trials). Layer 1: the largest pointwise difference was 1.1e-9 (3 seeds × 8 parameter
vectors × 272,700 trials). Layer 2, summed held-out log posterior predictive ± Monte Carlo SE:

| Seed | Harness (200 draws) | auto-psych PyMC (4,000 draws) | Difference (in combined SEs) | auto-psych, 200 of its draws |
|---|---|---|---|---|
| `bigelow_piantadosi_independent` | −35,214.91 ± 8.35 | −35,201.45 ± 2.11 | −13.46 (1.6) | −35,192.24 ± 8.95 |
| `bigelow_piantadosi_mixture` | −39,751.10 ± 0.22 | −39,750.91 ± 0.08 | −0.19 (0.8) | −39,750.76 ± 0.20 |
| `tenenbaum_rules_similarity` | −39,978.59 ± 0.33 | −39,978.41 ± 0.08 | −0.18 (0.5) | −39,978.83 ± 0.33 |

The harness's 200 predictive draws dominate the SE; the last column shows that 200 of the
source's own draws scatter as much.
