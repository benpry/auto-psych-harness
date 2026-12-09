"""Tests for NumPyroNUTSFitter: recovery, posterior-mean predictions, and convergence gates."""

import numpy as np
import pytest

from auto_psych_harness.contracts import get_contract
from auto_psych_harness.data import ModelData
from auto_psych_harness.families import SequentialAction, get_family
from auto_psych_harness.fitting import (
    MCMC_ESCALATED_TARGET_ACCEPT,
    MCMCConvergenceDiagnostics,
    NumPyroNUTSFitter,
    get_fitter,
    is_mcmc_near_miss,
    mcmc_convergence_problems,
    mcmc_diagnostics,
)

JAX_LOGISTIC = '''
"""Logistic choice model in JAX."""
import jax.numpy as jnp

PARAMS = {"beta": (0.0, 10.0)}


def predict(params, context):
    return 1.0 / (1.0 + jnp.exp(-params["beta"] * jnp.asarray(context["x"])))
'''

JAX_CATEGORICAL = '''
"""Vectorized softmax over variable-length options in JAX."""
import jax
import jax.numpy as jnp
import numpy as np

PARAMS = {"beta": (0.0, 6.0)}


def predict(params, context):
    utils = context["utilities"]
    sizes = [len(u) for u in utils]
    seg = np.repeat(np.arange(len(sizes)), sizes)
    flat_u = jnp.asarray(np.concatenate(utils))
    logits = params["beta"] * flat_u
    max_per = jax.ops.segment_max(logits, seg, num_segments=len(sizes))
    exps = jnp.exp(logits - max_per[seg])
    denom = jax.ops.segment_sum(exps, seg, num_segments=len(sizes))
    return exps / denom[seg]
'''

JAX_COUNT = '''
"""Log-linear count model in JAX."""
import jax.numpy as jnp

PARAMS = {"a": (-2.0, 3.0), "b": (-2.0, 2.0)}


def predict(params, context):
    return jnp.exp(params["a"] + params["b"] * jnp.asarray(context["x"]))
'''


def _load(write_model, src, data, family, name="model.py"):
    return get_contract("predictive").validate(write_model(src, name), data, family)


# -- convergence diagnostics & near-miss gates (fast unit tests) -----------


def test_mcmc_convergence_gate_thresholds():
    ok = MCMCConvergenceDiagnostics(n_params=2, n_draws=1000, n_divergent=1, max_r_hat=1.02, min_bulk_ess=250.0)
    assert mcmc_convergence_problems(ok) == []

    # Divergences > 0.1%
    div = MCMCConvergenceDiagnostics(n_params=2, n_draws=1000, n_divergent=2, max_r_hat=1.01, min_bulk_ess=400.0)
    assert any("divergent" in p for p in mcmc_convergence_problems(div))
    assert is_mcmc_near_miss(div)

    # Missing divergence stat
    no_div = MCMCConvergenceDiagnostics(n_params=1, n_draws=500, n_divergent=None, max_r_hat=1.01, min_bulk_ess=300.0)
    assert any("divergence" in p for p in mcmc_convergence_problems(no_div))
    assert not is_mcmc_near_miss(no_div)

    # R-hat > 1.05 (near miss <= 1.2 vs severe > 1.2)
    rh_near = MCMCConvergenceDiagnostics(n_params=1, n_draws=500, n_divergent=0, max_r_hat=1.12, min_bulk_ess=150.0)
    assert any("R-hat" in p for p in mcmc_convergence_problems(rh_near))
    assert is_mcmc_near_miss(rh_near)

    rh_bad = MCMCConvergenceDiagnostics(n_params=1, n_draws=500, n_divergent=0, max_r_hat=1.35, min_bulk_ess=150.0)
    assert any("R-hat" in p for p in mcmc_convergence_problems(rh_bad))
    assert not is_mcmc_near_miss(rh_bad)

    # Single chain (NaN R-hat)
    rh_nan = MCMCConvergenceDiagnostics(n_params=1, n_draws=500, n_divergent=0, max_r_hat=float("nan"), min_bulk_ess=300.0)
    assert any("R-hat" in p for p in mcmc_convergence_problems(rh_nan))
    assert not is_mcmc_near_miss(rh_nan)

    # Low bulk ESS (< 100; near miss >= 20 vs severe < 20)
    ess_near = MCMCConvergenceDiagnostics(n_params=1, n_draws=500, n_divergent=0, max_r_hat=1.02, min_bulk_ess=60.0)
    assert any("ESS" in p for p in mcmc_convergence_problems(ess_near))
    assert is_mcmc_near_miss(ess_near)

    ess_bad = MCMCConvergenceDiagnostics(n_params=1, n_draws=500, n_divergent=0, max_r_hat=1.02, min_bulk_ess=10.0)
    assert any("ESS" in p for p in mcmc_convergence_problems(ess_bad))
    assert not is_mcmc_near_miss(ess_bad)

    # Severe divergences (> 2%)
    div_bad = MCMCConvergenceDiagnostics(n_params=1, n_draws=1000, n_divergent=30, max_r_hat=1.01, min_bulk_ess=300.0)
    assert not is_mcmc_near_miss(div_bad)


def test_mcmc_diagnostics_computes_rhat_and_ess_from_chains():
    rng = np.random.default_rng(0)
    well_mixed = {"beta": rng.normal(2.0, 0.1, size=(2, 400))}
    diag = mcmc_diagnostics(well_mixed, np.zeros((2, 400), dtype=bool))
    assert diag.max_r_hat < 1.05 and diag.min_bulk_ess > 100 and diag.n_divergent == 0
    assert mcmc_convergence_problems(diag) == []

    # Two chains stuck in different modes -> high R-hat
    split_modes = {"beta": np.vstack([rng.normal(1.0, 0.05, 200), rng.normal(5.0, 0.05, 200)])}
    bad = mcmc_diagnostics(split_modes, np.zeros((2, 200), dtype=bool))
    assert bad.max_r_hat > 1.5
    assert mcmc_convergence_problems(bad)

    # Single chain -> NaN R-hat
    one_chain = {"beta": rng.normal(2.0, 0.1, size=(1, 400))}
    single = mcmc_diagnostics(one_chain, np.zeros((1, 400), dtype=bool))
    assert np.isnan(single.max_r_hat)
    assert any("R-hat" in p for p in mcmc_convergence_problems(single))


def test_near_miss_triggers_single_refit_at_escalated_target_accept(monkeypatch, write_model, logistic_data):
    model = _load(write_model, JAX_LOGISTIC, logistic_data, get_family("bernoulli"))
    rng = np.random.default_rng(0)
    good_samples = {"beta": rng.normal(2.0, 0.1, size=(2, 200))}
    calls = []

    def fake_run_nuts(self, model_, train_, *, seed, target_accept_prob):
        calls.append((seed, target_accept_prob))
        if len(calls) == 1:
            # Near miss: 0.5% divergences (2 / 400), good R-hat and ESS
            div = np.zeros((2, 200), dtype=bool)
            div[0, :2] = True
            return good_samples, div
        return good_samples, np.zeros((2, 200), dtype=bool)

    monkeypatch.setattr(NumPyroNUTSFitter, "_run_nuts", fake_run_nuts)
    fitter = NumPyroNUTSFitter(num_warmup=50, num_samples=200, num_chains=2, target_accept_prob=0.85)
    fit = fitter.fit(model, logistic_data, seed=42)

    assert len(calls) == 2
    assert calls[0] == (42, 0.85)
    assert calls[1][0] != 42  # distinct derived seed
    assert calls[1][1] == MCMC_ESCALATED_TARGET_ACCEPT
    assert fit.converged and fit.note == ""


def test_severe_failure_or_already_high_target_accept_does_not_refit(monkeypatch, write_model, logistic_data):
    model = _load(write_model, JAX_LOGISTIC, logistic_data, get_family("bernoulli"))
    rng = np.random.default_rng(0)

    # Case 1: severe failure (10% divergences) -> no refit
    calls = []

    def fake_severe(self, model_, train_, *, seed, target_accept_prob):
        calls.append((seed, target_accept_prob))
        div = np.zeros((2, 200), dtype=bool)
        div[0, :40] = True
        return {"beta": rng.normal(2.0, 0.1, size=(2, 200))}, div

    monkeypatch.setattr(NumPyroNUTSFitter, "_run_nuts", fake_severe)
    fit = NumPyroNUTSFitter(num_warmup=50, num_samples=200, num_chains=2, target_accept_prob=0.85).fit(
        model, logistic_data, seed=0
    )
    assert len(calls) == 1 and not fit.converged and "divergent" in fit.note

    # Case 2: near miss but already at target_accept_prob=0.95 -> no refit
    calls.clear()

    def fake_near(self, model_, train_, *, seed, target_accept_prob):
        calls.append((seed, target_accept_prob))
        div = np.zeros((2, 200), dtype=bool)
        div[0, :2] = True
        return {"beta": rng.normal(2.0, 0.1, size=(2, 200))}, div

    monkeypatch.setattr(NumPyroNUTSFitter, "_run_nuts", fake_near)
    fit2 = NumPyroNUTSFitter(num_warmup=50, num_samples=200, num_chains=2, target_accept_prob=0.95).fit(
        model, logistic_data, seed=0
    )
    assert len(calls) == 1 and not fit2.converged


# -- end-to-end NumPyro NUTS fits -----------------------------------------


def test_numpyro_nuts_recovers_bernoulli_and_returns_posterior_mean_predictions(write_model, logistic_data):
    model = _load(write_model, JAX_LOGISTIC, logistic_data, get_family("bernoulli"))
    fitter = get_fitter("numpyro_nuts", num_warmup=200, num_samples=250, num_chains=2)
    fit = fitter.fit(model, logistic_data, seed=0)

    assert fit.converged and fit.note == "" and np.isfinite(fit.train_loglik)
    assert abs(fit.params["beta"] - 2.0) < 0.6

    # Posterior-mean prediction on held-out x differs slightly from plug-in at posterior mean (Jensen's inequality)
    test_x = np.array([-2.0, -0.5, 0.5, 2.0])
    post_pred = fitter.predict(model, fit.params, {"x": test_x}, len(test_x))
    plugin_pred = model.predict(fit.params, {"x": test_x}, len(test_x))
    assert post_pred.shape == (4,) and np.all((post_pred > 0) & (post_pred < 1))
    assert not np.allclose(post_pred, plugin_pred, atol=1e-7)
    # Specifically, for sigmoid(beta * x) with beta > 0 and x > 0 (concave), E[f(beta)] < f(E[beta])
    assert post_pred[-1] < plugin_pred[-1]

    # Fresh fitter without cached draws falls back cleanly to evaluating at explicit point params
    fresh = get_fitter("numpyro_nuts")
    np.testing.assert_allclose(fresh.predict(model, {"beta": 1.5}, {"x": test_x}, len(test_x)),
                               1.0 / (1.0 + np.exp(-1.5 * test_x)))

    # Determinism given seed
    fit_again = get_fitter("numpyro_nuts", num_warmup=200, num_samples=250, num_chains=2).fit(model, logistic_data, seed=0)
    assert fit_again == fit


def test_numpyro_nuts_recovers_poisson(write_model):
    rng = np.random.default_rng(12)
    n = 250
    x = rng.normal(size=n)
    ctx = {"x": x}
    fam = get_family("poisson")
    model = _load(write_model, JAX_COUNT, ModelData(ctx, np.zeros(n, dtype=int), np.array(["g"] * n)), fam, "pois.py")
    y = model.sample({"a": 1.0, "b": -0.5}, ctx, n, rng)
    fit = get_fitter("numpyro_nuts", num_warmup=200, num_samples=250, num_chains=2).fit(
        model, ModelData(ctx, y, np.array(["g"] * n)), seed=0
    )
    assert fit.converged
    assert abs(fit.params["a"] - 1.0) < 0.2
    assert abs(fit.params["b"] - (-0.5)) < 0.2


def test_numpyro_nuts_recovers_categorical_varying_and_negative_binomial(write_model):
    rng = np.random.default_rng(10)

    # categorical_varying
    n_cat = 200
    sizes = rng.integers(2, 5, size=n_cat)
    utilities = [rng.normal(size=int(k)) for k in sizes]
    cat_ctx = {"option_sizes": sizes, "utilities": utilities}
    cat_fam = get_family("categorical_varying")
    cat_model = _load(write_model, JAX_CATEGORICAL, ModelData(cat_ctx, np.zeros(n_cat, dtype=int), np.array(["g"] * n_cat)), cat_fam, "cat.py")
    y_cat = cat_model.sample({"beta": 2.0}, cat_ctx, n_cat, rng)
    cat_fitter = get_fitter("numpyro_nuts", num_warmup=200, num_samples=250, num_chains=2)
    fit_cat = cat_fitter.fit(cat_model, ModelData(cat_ctx, y_cat, np.array(["g"] * n_cat)), seed=0)
    assert fit_cat.converged and abs(fit_cat.params["beta"] - 2.0) < 0.5
    pred_cat = cat_fitter.predict(cat_model, fit_cat.params, cat_ctx, n_cat)
    assert pred_cat.shape == (int(sizes.sum()),)
    cat_fam.check_prediction(pred_cat, sizes)

    # negative_binomial (recovers model params AND dispersion nuisance param!)
    n_nb = 300
    x = rng.normal(size=n_nb)
    nb_ctx = {"x": x}
    nb_fam = get_family("negative_binomial")
    nb_model = _load(write_model, JAX_COUNT, ModelData(nb_ctx, np.zeros(n_nb, dtype=int), np.array(["g"] * n_nb)), nb_fam, "nb.py")
    y_nb = nb_model.sample({"a": 1.2, "b": 0.5, "dispersion": 2.5}, nb_ctx, n_nb, rng)
    nb_fitter = get_fitter("numpyro_nuts", num_warmup=250, num_samples=300, num_chains=2)
    fit_nb = nb_fitter.fit(nb_model, ModelData(nb_ctx, y_nb, np.array(["g"] * n_nb)), seed=0)
    assert fit_nb.converged
    assert abs(fit_nb.params["a"] - 1.2) < 0.25
    assert abs(fit_nb.params["b"] - 0.5) < 0.25
    assert abs(fit_nb.params["dispersion"] - 2.5) < 1.0


def test_numpyro_nuts_handles_empty_params_and_sequential_action(write_model, logistic_data):
    # Empty params
    const_src = '"""Constant."""\nimport jax.numpy as jnp\nPARAMS = {}\ndef predict(params, context):\n    return jnp.full(len(context["x"]), 0.5)\n'
    m0 = _load(write_model, const_src, logistic_data, get_family("bernoulli"), "const.py")
    f0 = get_fitter("numpyro_nuts", num_warmup=50, num_samples=50, num_chains=2)
    fit0 = f0.fit(m0, logistic_data, seed=0)
    assert fit0.params == {} and fit0.converged
    np.testing.assert_allclose(f0.predict(m0, {}, {"x": np.zeros(3)}, 3), np.full(3, 0.5))

    # Sequential action with lapse
    rng = np.random.default_rng(11)
    n = 200
    sizes = rng.integers(2, 5, size=n)
    utilities = [rng.normal(size=int(k)) for k in sizes]
    ctx = {"n_legal": sizes, "utilities": utilities}
    fam = SequentialAction(lapse=0.05)
    m_seq = _load(write_model, JAX_CATEGORICAL, ModelData(ctx, np.zeros(n, dtype=int), np.array(["g"] * n)), fam, "seq.py")
    y = m_seq.sample({"beta": 2.2}, ctx, n, rng)
    fit_seq = get_fitter("numpyro_nuts", num_warmup=200, num_samples=250, num_chains=2).fit(
        m_seq, ModelData(ctx, y, np.array(["g"] * n)), seed=0
    )
    assert fit_seq.converged and abs(fit_seq.params["beta"] - 2.2) < 0.5
