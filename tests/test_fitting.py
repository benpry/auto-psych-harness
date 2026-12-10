import numpy as np
import pytest

from auto_psych_harness.contracts import get_contract
from auto_psych_harness.contracts.predictive import PredictiveModel, load_module
from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import ModelFailure
from auto_psych_harness.families import get_family
from auto_psych_harness.fitting import FitResult, assess, get_fitter

from conftest import LOGISTIC

BERNOULLI = get_family("bernoulli")
ALWAYS_ONE = '"""Always 1."""\nimport numpy as np\nPARAMS = {"a": (0.0, 1.0)}\ndef predict(params, context):\n    return np.ones(len(context["x"]))\n'


def load(path, data):
    return get_contract("predictive").validate(path, data, BERNOULLI)


def test_mle_recovers_the_generating_parameter(write_model, logistic_data):
    fit = get_fitter("mle").fit(load(write_model(LOGISTIC), logistic_data), logistic_data, seed=0)
    assert fit.converged and fit.note == "" and np.isfinite(fit.train_loglik)
    assert abs(fit.params["beta"] - 2.0) < 0.6


def test_simulate_and_refit_recovers_parameters(write_model, logistic_data):
    model = load(write_model(LOGISTIC), logistic_data)
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    y = model.sample({"beta": 3.0}, {"x": x}, len(x), rng)
    fit = get_fitter("mle").fit(model, ModelData({"x": x}, y, np.array(["g"] * len(x))), seed=0)
    assert abs(fit.params["beta"] - 3.0) < 0.3


def test_fits_are_deterministic_given_the_seed(write_model, logistic_data):
    model = load(write_model(LOGISTIC), logistic_data)
    assert get_fitter("mle").fit(model, logistic_data, seed=5) == get_fitter("mle").fit(model, logistic_data, seed=5)


def test_a_model_without_parameters_is_just_evaluated(write_model, logistic_data):
    src = '"""Indifferent."""\nimport numpy as np\nPARAMS = {}\ndef predict(params, context):\n    return np.full(len(context["x"]), 0.5)\n'
    fit = get_fitter("mle").fit(load(write_model(src), logistic_data), logistic_data, seed=0)
    assert fit.params == {} and fit.converged
    assert fit.train_loglik == pytest.approx(len(logistic_data) * np.log(0.5))


def test_predict_gives_the_prediction_for_any_context(write_model, logistic_data):
    model = load(write_model(LOGISTIC), logistic_data)
    x = np.array([-1.0, 0.0, 2.0])
    np.testing.assert_allclose(get_fitter("mle").predict(model, {"beta": 1.0}, {"x": x}, 3), 1 / (1 + np.exp(-x)))


def test_a_model_error_during_fitting_propagates(write_model, logistic_data):
    src = '"""h"""\nimport numpy as np\nPARAMS = {"a": (0.0, 1.0)}\ndef predict(params, context):\n    if params["a"] < 0.4 or params["a"] > 0.6:\n        raise ValueError("boom")\n    return np.full(len(context["x"]), 0.5)\n'
    path = write_model(src)
    module, doc = load_module(path)
    model = PredictiveModel(path, doc, {"a": (0.0, 1.0)}, module, BERNOULLI)
    with pytest.raises(ValueError, match="boom"):
        get_fitter("mle").fit(model, logistic_data, seed=0)


def test_assess_trusts_only_converged_finite_fits():
    ok = np.array([-0.5, -0.7])
    assert assess(-10.0, True, "", ok) == (True, "", "")
    assert not assess(float("-inf"), True, "", ok)[0]
    assert not assess(-10.0, True, "", np.array([-0.5, -np.inf]))[0]
    assert not assess(-10.0, True, "", np.array([-0.5, 0.2]))[0]
    assert assess(-10.0, False, "did not converge", ok) == (False, "did not converge", "did not converge")


def test_assess_allows_positive_log_density_for_continuous_families():
    pos = np.array([1.5, 3.2, -0.4])
    assert not assess(5.0, True, "", pos, is_discrete=True)[0]
    assert assess(5.0, True, "", pos, is_discrete=False) == (True, "", "")
    assert not assess(float("inf"), True, "", pos, is_discrete=False)[0]
    assert not assess(5.0, True, "", np.array([1.5, np.nan]), is_discrete=False)[0]
    assert not assess(5.0, False, "stalled", pos, is_discrete=False)[0]


def test_fit_results_round_trip_through_json():
    fit = FitResult(params={"beta": 1.5}, draws={"beta": [1.4, 1.6]}, train_loglik=-3.0, heldout_pointwise=np.array([-0.1, -0.2]),
                    heldout_groups=np.array(["a", "b"], dtype=object), converged=True, trusted=True, reason="",
                    wall_time_s=0.5, fitter="mle")
    back = FitResult.from_record(fit.to_record())
    assert back.params == fit.params and back.draws == fit.draws and back.score == fit.score and back.trusted
    np.testing.assert_array_equal(back.heldout_pointwise, fit.heldout_pointwise)
    assert list(back.heldout_groups) == ["a", "b"]


def test_unknown_fitter():
    with pytest.raises(KeyError, match="no fitter"):
        get_fitter("nuts")


def test_check_model_reports_the_fit(write_model, logistic_data):
    report = get_contract("predictive").check_model(
        write_model(LOGISTIC), logistic_data, BERNOULLI, get_fitter("mle"))
    assert "passed" in report and "beta" in report


def test_check_model_fails_an_untrusted_fit(write_model, logistic_data):
    with pytest.raises(ModelFailure, match="not trusted"):
        get_contract("predictive").check_model(write_model(ALWAYS_ONE), logistic_data, BERNOULLI, get_fitter("mle"))


def test_step3_fitters_are_registered():
    from auto_psych_harness.fitting import FITTERS

    assert {"mle", "jax_mle", "numpyro_nuts"} <= set(FITTERS)


def test_simulate_and_refit_all_five_families(write_model):
    """Simulate-and-refit recovery for all 5 registered response families."""
    c = get_contract("predictive")
    fitter = get_fitter("mle", n_starts=4)
    rng = np.random.default_rng(42)

    # 1. categorical_varying
    cat_src = '''
"""Softmax over per-option utility features."""
import numpy as np
PARAMS = {"beta": (0.0, 6.0)}
def predict(params, context):
    out = []
    for u in context["utilities"]:
        logits = params["beta"] * np.asarray(u, dtype=float)
        logits = logits - np.max(logits)
        e = np.exp(logits)
        out.append(e / np.sum(e))
    return out
'''
    n = 800
    sizes = rng.integers(2, 6, size=n)
    utilities = [rng.normal(size=int(k)) for k in sizes]
    cat_ctx = {"option_sizes": sizes, "utilities": utilities}
    cat_fam = get_family("categorical_varying")
    cat_model = c.validate(write_model(cat_src, "cat.py"), ModelData(cat_ctx, np.zeros(n, dtype=int), np.array(["g"] * n)), cat_fam)
    y_cat = cat_model.sample({"beta": 2.2}, cat_ctx, n, rng)
    fit_cat = fitter.fit(cat_model, ModelData(cat_ctx, y_cat, np.array(["g"] * n)), seed=0)
    assert fit_cat.converged and abs(fit_cat.params["beta"] - 2.2) < 0.25

    # 2. poisson
    pois_src = '''
"""Log-linear Poisson rate."""
import numpy as np
PARAMS = {"a": (-2.0, 3.0), "b": (-2.0, 2.0)}
def predict(params, context):
    return np.exp(params["a"] + params["b"] * context["x"])
'''
    x = rng.normal(size=1000)
    pois_ctx = {"x": x}
    pois_fam = get_family("poisson")
    pois_model = c.validate(write_model(pois_src, "pois.py"), ModelData(pois_ctx, np.zeros(len(x), dtype=int), np.array(["g"] * len(x))), pois_fam)
    y_pois = pois_model.sample({"a": 1.2, "b": -0.5}, pois_ctx, len(x), rng)
    fit_pois = fitter.fit(pois_model, ModelData(pois_ctx, y_pois, np.array(["g"] * len(x))), seed=0)
    assert fit_pois.converged
    assert abs(fit_pois.params["a"] - 1.2) < 0.1
    assert abs(fit_pois.params["b"] - (-0.5)) < 0.1

    # 3. negative_binomial (recovers both model params AND dispersion nuisance param!)
    nb_fam = get_family("negative_binomial")
    nb_model = c.validate(write_model(pois_src, "nb.py"), ModelData(pois_ctx, np.zeros(len(x), dtype=int), np.array(["g"] * len(x))), nb_fam)
    y_nb = nb_model.sample({"a": 1.4, "b": 0.4, "dispersion": 2.5}, pois_ctx, len(x), rng)
    nb_data = ModelData(pois_ctx, y_nb, np.array(["g"] * len(x)))
    fit_nb = fitter.fit(nb_model, nb_data, seed=0)
    assert fit_nb.converged
    assert abs(fit_nb.params["a"] - 1.4) < 0.15
    assert abs(fit_nb.params["b"] - 0.4) < 0.15
    assert abs(fit_nb.params["dispersion"] - 2.5) < 0.6
    # check_model also reports dispersion cleanly
    report = c.check_model(nb_model.path, nb_data, nb_fam, fitter)
    assert "passed" in report and "dispersion" in report

    # 4. sequential_action (with lapse)
    from auto_psych_harness.families import SequentialAction

    seq_fam = SequentialAction(lapse=0.05)
    seq_ctx = {"n_legal": sizes, "utilities": utilities}
    seq_model = c.validate(write_model(cat_src, "seq.py"), ModelData(seq_ctx, np.zeros(n, dtype=int), np.array(["g"] * n)), seq_fam)
    y_seq = seq_model.sample({"beta": 2.5}, seq_ctx, n, rng)
    fit_seq = fitter.fit(seq_model, ModelData(seq_ctx, y_seq, np.array(["g"] * n)), seed=0)
    assert fit_seq.converged and abs(fit_seq.params["beta"] - 2.5) < 0.35


def test_jax_fitters_fail_with_clear_message_when_jax_missing(monkeypatch, write_model, logistic_data):
    import builtins

    real_import = builtins.__import__

    def block_jax(name, *args, **kwargs):
        if name == "jax" or name.startswith("jax.") or name == "numpyro" or name.startswith("numpyro."):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    model = load(write_model(LOGISTIC), logistic_data)
    monkeypatch.setattr(builtins, "__import__", block_jax)
    with pytest.raises(ImportError, match="jax"):
        get_fitter("jax_mle").fit(model, logistic_data, seed=0)
    with pytest.raises(ImportError, match="jax"):
        get_fitter("numpyro_nuts").fit(model, logistic_data, seed=0)


@pytest.mark.parametrize("fitter_name", ["mle", "jax_mle"])
@pytest.mark.parametrize(
    "options, match",
    [
        ({"n_starts": 0}, "n_starts"),
        ({"n_starts": -1}, "n_starts"),
        ({"n_starts": True}, "n_starts"),
        ({"n_starts": False}, "n_starts"),
        ({"n_starts": 1.5}, "n_starts"),
        ({"n_starts": "4"}, "n_starts"),
        ({"maxiter": 0}, "maxiter"),
        ({"maxiter": -10}, "maxiter"),
        ({"maxiter": True}, "maxiter"),
        ({"maxiter": False}, "maxiter"),
        ({"maxiter": 10.5}, "maxiter"),
        ({"maxiter": "500"}, "maxiter"),
    ],
)
def test_mle_fitters_reject_invalid_options(fitter_name, options, match):
    with pytest.raises(ValueError, match=match):
        get_fitter(fitter_name, **options)


@pytest.mark.parametrize(
    "options, match",
    [
        ({"num_warmup": 0}, "num_warmup"),
        ({"num_warmup": -1}, "num_warmup"),
        ({"num_warmup": True}, "num_warmup"),
        ({"num_warmup": 10.5}, "num_warmup"),
        ({"num_samples": 0}, "num_samples"),
        ({"num_samples": -5}, "num_samples"),
        ({"num_samples": -2, "num_chains": -2}, "num_samples"),
        ({"num_samples": True}, "num_samples"),
        ({"num_samples": 10.5}, "num_samples"),
        ({"num_chains": 0}, "num_chains"),
        ({"num_chains": -1}, "num_chains"),
        ({"num_chains": True}, "num_chains"),
        ({"num_chains": 2.5}, "num_chains"),
        ({"target_accept_prob": 0}, "target_accept_prob"),
        ({"target_accept_prob": 0.0}, "target_accept_prob"),
        ({"target_accept_prob": -0.1}, "target_accept_prob"),
        ({"target_accept_prob": 1}, "target_accept_prob"),
        ({"target_accept_prob": 1.0}, "target_accept_prob"),
        ({"target_accept_prob": 1.2}, "target_accept_prob"),
        ({"target_accept_prob": float("nan")}, "target_accept_prob"),
        ({"target_accept_prob": float("inf")}, "target_accept_prob"),
        ({"target_accept_prob": float("-inf")}, "target_accept_prob"),
        ({"target_accept_prob": True}, "target_accept_prob"),
        ({"target_accept_prob": False}, "target_accept_prob"),
        ({"target_accept_prob": "0.85"}, "target_accept_prob"),
        ({"predictive_draws": True}, "predictive_draws"),
        ({"predictive_draws": False}, "predictive_draws"),
        ({"predictive_draws": 1.5}, "predictive_draws"),
        ({"predictive_draws": 0}, "predictive_draws"),
    ],
)
def test_numpyro_nuts_fitter_rejects_invalid_options(options, match):
    with pytest.raises(ValueError, match=match):
        get_fitter("numpyro_nuts", **options)
