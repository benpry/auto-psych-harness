"""Tests for JaxMLEFitter: exact-gradient L-BFGS-B parity, recovery, and pointwise LL checks."""

import numpy as np
import pytest
from scipy.special import gammaln

from auto_psych_harness.contracts import get_contract
from auto_psych_harness.data import ModelData
from auto_psych_harness.families import SequentialAction, get_family
from auto_psych_harness.fitting import get_fitter

JAX_LOGISTIC = '''
"""Two-feature logistic choice model in JAX."""
import jax.numpy as jnp

PARAMS = {"w1": (-5.0, 5.0), "w2": (-5.0, 5.0)}


def predict(params, context):
    eta = params["w1"] * jnp.asarray(context["x1"]) + params["w2"] * jnp.asarray(context["x2"])
    return 1.0 / (1.0 + jnp.exp(-eta))
'''

JAX_CATEGORICAL = '''
"""Softmax over per-trial variable-length utility vectors in JAX."""
import jax
import jax.numpy as jnp

PARAMS = {"beta": (0.0, 6.0)}


def predict(params, context):
    return [jax.nn.softmax(params["beta"] * jnp.asarray(u)) for u in context["utilities"]]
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


def test_jax_mle_matches_mle_on_toy_binary(write_model):
    rng = np.random.default_rng(0)
    n = 600
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-(1.8 * x1 - 0.9 * x2)))
    y = (rng.random(n) < p).astype(int)
    data = ModelData({"x1": x1, "x2": x2}, y, np.array([f"g{i % 20}" for i in range(n)]))
    model = _load(write_model, JAX_LOGISTIC, data, get_family("bernoulli"))

    fit_mle = get_fitter("mle", n_starts=4).fit(model, data, seed=0)
    fit_jax = get_fitter("jax_mle", n_starts=4).fit(model, data, seed=0)

    assert fit_jax.converged and fit_jax.note == ""
    assert fit_jax.train_loglik == pytest.approx(fit_mle.train_loglik, rel=1e-5, abs=1e-5)
    for k in ("w1", "w2"):
        assert fit_jax.params[k] == pytest.approx(fit_mle.params[k], abs=1e-3)
    assert abs(fit_jax.params["w1"] - 1.8) < 0.35
    assert abs(fit_jax.params["w2"] - (-0.9)) < 0.35


def test_jax_mle_matches_mle_on_categorical_varying_and_pointwise_parity(write_model):
    rng = np.random.default_rng(1)
    n = 300
    sizes = rng.integers(2, 5, size=n)
    utilities = [rng.normal(size=int(k)) for k in sizes]
    ctx = {"option_sizes": sizes, "utilities": utilities}
    fam = get_family("categorical_varying")
    dummy = ModelData(ctx, np.zeros(n, dtype=int), np.array(["g"] * n))
    model = _load(write_model, JAX_CATEGORICAL, dummy, fam)
    y = model.sample({"beta": 2.0}, ctx, n, rng)
    data = ModelData(ctx, y, np.array(["g"] * n))

    fit_mle = get_fitter("mle", n_starts=3).fit(model, data, seed=0)
    fit_jax = get_fitter("jax_mle", n_starts=3).fit(model, data, seed=0)

    assert fit_jax.converged
    assert fit_jax.train_loglik == pytest.approx(fit_mle.train_loglik, rel=1e-5, abs=1e-5)
    assert fit_jax.params["beta"] == pytest.approx(fit_mle.params["beta"], abs=1e-3)
    assert abs(fit_jax.params["beta"] - 2.0) < 0.35

    # Explicit pointwise log-likelihood parity against reference softmax math (auto-psych/rsa convention)
    beta = fit_jax.params["beta"]
    ref_ll = np.array([
        beta * u[yi] - np.log(np.sum(np.exp(beta * u)))
        for u, yi in zip(utilities, y)
    ])
    np.testing.assert_allclose(model.pointwise_loglik(fit_jax.params, data), ref_ll, rtol=1e-6)


def test_jax_mle_matches_mle_on_poisson_and_negative_binomial(write_model):
    rng = np.random.default_rng(2)
    n = 800
    x = rng.normal(size=n)
    ctx = {"x": x}
    dummy = ModelData(ctx, np.zeros(n, dtype=int), np.array(["g"] * n))

    # Poisson
    pois_fam = get_family("poisson")
    pois_model = _load(write_model, JAX_COUNT, dummy, pois_fam, "pois.py")
    y_p = pois_model.sample({"a": 1.1, "b": 0.6}, ctx, n, rng)
    pois_data = ModelData(ctx, y_p, np.array(["g"] * n))
    fit_p_mle = get_fitter("mle", n_starts=3).fit(pois_model, pois_data, seed=0)
    fit_p_jax = get_fitter("jax_mle", n_starts=3).fit(pois_model, pois_data, seed=0)
    assert fit_p_jax.converged
    assert fit_p_jax.train_loglik == pytest.approx(fit_p_mle.train_loglik, rel=1e-5, abs=1e-5)
    for k in ("a", "b"):
        assert fit_p_jax.params[k] == pytest.approx(fit_p_mle.params[k], abs=1e-3)

    # Negative Binomial (including dispersion nuisance parameter!)
    nb_fam = get_family("negative_binomial")
    nb_model = _load(write_model, JAX_COUNT, dummy, nb_fam, "nb.py")
    y_nb = nb_model.sample({"a": 1.3, "b": -0.4, "dispersion": 2.0}, ctx, n, rng)
    nb_data = ModelData(ctx, y_nb, np.array(["g"] * n))
    fit_nb_mle = get_fitter("mle", n_starts=4).fit(nb_model, nb_data, seed=0)
    fit_nb_jax = get_fitter("jax_mle", n_starts=4).fit(nb_model, nb_data, seed=0)
    assert fit_nb_jax.converged
    assert fit_nb_jax.train_loglik == pytest.approx(fit_nb_mle.train_loglik, rel=1e-5, abs=1e-5)
    for k in ("a", "b", "dispersion"):
        assert fit_nb_jax.params[k] == pytest.approx(fit_nb_mle.params[k], abs=2e-3)
    assert abs(fit_nb_jax.params["dispersion"] - 2.0) < 0.5

    # Explicit pointwise NB log-PMF parity
    a, b, r = fit_nb_jax.params["a"], fit_nb_jax.params["b"], fit_nb_jax.params["dispersion"]
    mu = np.exp(a + b * x)
    ref_nb = (
        gammaln(y_nb + r) - gammaln(r) - gammaln(y_nb + 1)
        + r * np.log(r / (r + mu)) + y_nb * np.log(mu / (r + mu))
    )
    np.testing.assert_allclose(nb_model.pointwise_loglik(fit_nb_jax.params, nb_data), ref_nb, rtol=1e-6)


def test_jax_mle_sequential_action_with_lapse_parity(write_model):
    rng = np.random.default_rng(3)
    n = 300
    sizes = rng.integers(2, 6, size=n)
    utilities = [rng.normal(size=int(k)) for k in sizes]
    ctx = {"n_legal": sizes, "utilities": utilities}
    lapse = 0.05
    fam = SequentialAction(lapse=lapse)
    dummy = ModelData(ctx, np.zeros(n, dtype=int), np.array(["g"] * n))
    model = _load(write_model, JAX_CATEGORICAL, dummy, fam)
    y = model.sample({"beta": 2.4}, ctx, n, rng)
    data = ModelData(ctx, y, np.array(["g"] * n))

    fit = get_fitter("jax_mle", n_starts=3).fit(model, data, seed=0)
    assert fit.converged and abs(fit.params["beta"] - 2.4) < 0.4

    # Explicit think-aloud lapse mixture parity
    beta = fit.params["beta"]
    ref_ll = np.array([
        np.log((1.0 - lapse) * (np.exp(beta * u[yi]) / np.sum(np.exp(beta * u))) + lapse / len(u))
        for u, yi in zip(utilities, y)
    ])
    np.testing.assert_allclose(model.pointwise_loglik(fit.params, data), ref_ll, rtol=1e-6)


def test_jax_mle_is_deterministic_and_handles_empty_params(write_model):
    rng = np.random.default_rng(4)
    x = rng.normal(size=100)
    y = rng.poisson(2.0, size=100)
    data = ModelData({"x": x}, y, np.array(["g"] * 100))

    # Empty PARAMS with Poisson (0 total params)
    const_src = '"""Constant rate."""\nimport jax.numpy as jnp\nPARAMS = {}\ndef predict(params, context):\n    return jnp.full(len(context["x"]), 2.0)\n'
    m0 = _load(write_model, const_src, data, get_family("poisson"), "const.py")
    f0 = get_fitter("jax_mle").fit(m0, data, seed=0)
    assert f0.params == {} and f0.converged and np.isfinite(f0.train_loglik)

    # Empty PARAMS with NegativeBinomial (still fits dispersion nuisance param!)
    m_nb0 = _load(write_model, const_src, data, get_family("negative_binomial"), "const_nb.py")
    f_nb0 = get_fitter("jax_mle").fit(m_nb0, data, seed=0)
    assert set(f_nb0.params) == {"dispersion"} and f_nb0.converged

    # Determinism
    m1 = _load(write_model, JAX_COUNT, data, get_family("poisson"), "count.py")
    assert get_fitter("jax_mle").fit(m1, data, seed=7) == get_fitter("jax_mle").fit(m1, data, seed=7)
