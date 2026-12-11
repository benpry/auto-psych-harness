"""Parity of the number game's ported seeds with auto-psych's PyMC seeds, on the real data.

Two layers (``examples/number_game/README.md``, "Parity"):

1. **Likelihood.** At fixed parameter values, each port's pointwise log-likelihood on every real
   trial equals the PyMC model's to 1e-8.
2. **Held-out score.** Each seed's summed held-out log posterior predictive on the harness's
   hidden split, fitted by the harness (``numpyro_nuts``, model workers), agrees with the source's
   (PyMC NUTS on the same visible trials, all 4,000 draws) within three combined Monte Carlo
   standard errors. The harness scores with 200 draws, so its SE dominates (about 9 nats for the
   45-parameter seed). The source's score from 200 of its draws, thinned as the harness thins, is
   reported beside it (``layer2_report.json``).

The source side is computed by ``examples/number_game/parity/source_reference.py``, run with the
auto-psych checkout's own environment; it writes ``examples/number_game/data/parity/``. These tests
skip without the real data or that reference, neither of which is committed.
"""

import hashlib
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from pyprojroot import here
from scipy.special import logsumexp

from auto_psych_harness.config import load_config
from auto_psych_harness.contracts import get_contract
from auto_psych_harness.families import get_family
from auto_psych_harness.fitting import get_fitter
from auto_psych_harness.loop import Run
from auto_psych_harness.records import read_json
from auto_psych_harness.task import load_task, model_data

EXAMPLE = here("examples/number_game")
PARITY = EXAMPLE / "data" / "parity"
SEEDS = ("bigelow_piantadosi_independent", "bigelow_piantadosi_mixture", "tenenbaum_rules_similarity")
TASK = load_task(EXAMPLE / "task.py")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not TASK.data_path().is_file() or not PARITY.is_dir(),
        reason="needs the real number game data (examples/number_game/data/numbergame_data.csv or "
               "$NUMBER_GAME_DATA) and the source reference from parity/source_reference.py in "
               "examples/number_game/data/parity/; see examples/number_game/README.md",
    ),
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def real():
    df = TASK.load_data()
    return df, model_data(TASK, df)


@pytest.mark.parametrize("seed", SEEDS)
def test_layer_1_pointwise_loglik_matches_the_pymc_seed(real, seed):
    ref = np.load(PARITY / f"layer1_{seed}.npz")
    assert str(ref["data_sha256"]) == sha256(TASK.data_path()), "the reference was computed on other data"
    df, data = real
    family = get_family("bernoulli")
    model = get_contract("predictive").validate(TASK.seed_models("predictive")[seed], data, family)
    fitter = get_fitter("numpyro_nuts")
    assert ref["loglik"].shape[1] == len(df)
    # The posteriors sit at extreme quantiles (q_sigma near 4e-5, rule weights near 0), so the
    # reference must cover them, not just the middle of (0, 1).
    assert ref["q"].min() <= 1e-6 and ref["q"].max() >= 1 - 1e-4
    for q, expected in zip(ref["q"], ref["loglik"]):
        params = dict(zip(ref["q_names"].tolist(), map(float, q)))
        ll = family.log_prob(data.y, fitter.predict(model, params, data.context, len(df)), np.ones(len(df), int), {})
        worst = float(np.max(np.abs(ll - expected)))
        print(f"{seed}: max |pointwise loglik difference| = {worst:.2e} over {len(df)} trials")
        assert worst < 1e-8


def mcse_of_lpd(loglik_by_draw, n_chains):
    """Monte Carlo SE of sum_i log mean_s p(y_i | theta_s), by the delta method: the sum's error
    is about the mean over draws of Z_s = sum_i p(y_i | theta_s) / pbar_i, so its SE is
    sd(Z) / sqrt(ESS(Z)), with draws grouped by chain for the ESS."""
    from numpyro.diagnostics import effective_sample_size

    lpd = logsumexp(loglik_by_draw, axis=0) - math.log(len(loglik_by_draw))
    z = np.exp(loglik_by_draw - lpd).sum(axis=1)
    ess = float(effective_sample_size(z.reshape(n_chains, -1)))
    return float(np.std(z, ddof=1) / math.sqrt(min(ess, len(z))))


def test_layer_2_heldout_scores_match_the_pymc_seeds(real, tmp_path):
    df, _ = real
    cfg = replace(load_config(EXAMPLE / "config.yaml"), run_dir=tmp_path / "run")
    loop = Run(cfg, None)
    loop.seed_zoo()
    groups = read_json(cfg.run_dir / "split.json")["groups"]
    hidden_sets = sorted(g for g, s in groups.items() if s == "hidden")
    hidden = df[df["number_set"].isin(hidden_sets)]
    family = get_family("bernoulli")
    fitter = get_fitter("numpyro_nuts", **cfg.fitter.options)
    n_chains = fitter.num_chains
    report = {}
    for seed in SEEDS:
        ref = json.loads((PARITY / f"layer2_{seed}.json").read_text())
        assert ref["data_sha256"] == sha256(TASK.data_path()), "the reference was computed on other data"
        assert ref["hidden_groups"] == hidden_sets, "the reference used another split"
        fit = loop.zoo.get(f"seed__{seed}").fit()
        assert fit.trusted, fit.reason
        hidden_data = model_data(TASK, hidden)
        model = get_contract("predictive").validate(TASK.seed_models("predictive")[seed], hidden_data, family)
        draws = [dict(zip(fit.draws, values)) for values in zip(*fit.draws.values())]
        loglik = np.stack([family.log_prob(hidden_data.y, fitter.predict(model, d, hidden_data.context, len(hidden)),
                                           np.ones(len(hidden), int), {}) for d in draws])
        lpd = float(np.sum(logsumexp(loglik, axis=0) - math.log(len(draws))))
        assert lpd == pytest.approx(fit.score, abs=1e-6), "the worker's score differs from the draws' score"
        assert ref["predictive_draws"] == len(draws)
        se = math.hypot(mcse_of_lpd(loglik, n_chains), ref["mcse"])
        report[seed] = {"harness": fit.score, "harness_mcse": mcse_of_lpd(loglik, n_chains), "draws": len(draws),
                        "source": ref["heldout_lpd"], "source_mcse": ref["mcse"],
                        "difference": fit.score - ref["heldout_lpd"], "combined_se": se,
                        "source_same_draws": ref["heldout_lpd_thinned"], "source_same_draws_mcse": ref["mcse_thinned"],
                        "n_hidden_trials": len(hidden)}
        print(seed, json.dumps(report[seed]))
    (PARITY / "layer2_report.json").write_text(json.dumps(report, indent=2))
    for seed, row in report.items():
        assert abs(row["difference"]) <= 3 * row["combined_se"], (seed, row)
