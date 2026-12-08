import numpy as np
import pytest

from auto_psych_harness.contracts import get_contract
from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import ModelFailure
from auto_psych_harness.families import get_family
from auto_psych_harness.fitting import FitResult, get_fitter

from conftest import LOGISTIC

BERNOULLI = get_family("bernoulli")


def load(path, data):
    return get_contract("predictive").validate(path, data, BERNOULLI)


def halves(data):
    first = np.array([int(g[1:]) < 15 for g in data.groups])
    take = lambda m: ModelData({"x": data.context["x"][m]}, data.y[m], data.groups[m])
    return take(first), take(~first)


def test_mle_recovers_the_generating_parameter(write_model, logistic_data):
    train, heldout = halves(logistic_data)
    fit = get_fitter("mle").fit(load(write_model(LOGISTIC), train), train, heldout, seed=0)
    assert fit.trusted and fit.converged and fit.reason == ""
    assert abs(fit.params["beta"] - 2.0) < 0.6
    assert fit.heldout_pointwise.shape == (len(heldout),)
    assert list(fit.heldout_groups) == list(heldout.groups)
    assert fit.score == pytest.approx(fit.heldout_pointwise.sum())
    assert fit.wall_time_s > 0 and fit.fitter == "mle"


def test_simulate_and_refit_recovers_parameters(write_model, logistic_data):
    model = load(write_model(LOGISTIC), logistic_data)
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    y = model.sample({"beta": 3.0}, {"x": x}, rng)
    data = ModelData({"x": x}, y, np.array(["g"] * len(x)))
    fit = get_fitter("mle").fit(model, data, data, seed=0)
    assert abs(fit.params["beta"] - 3.0) < 0.3


def test_fits_are_deterministic_given_the_seed(write_model, logistic_data):
    train, heldout = halves(logistic_data)
    model = load(write_model(LOGISTIC), train)
    a = get_fitter("mle").fit(model, train, heldout, seed=5)
    b = get_fitter("mle").fit(model, train, heldout, seed=5)
    assert a.params == b.params


def test_a_model_without_parameters_is_just_evaluated(write_model, logistic_data):
    src = '"""Indifferent."""\nimport numpy as np\nPARAMS = {}\ndef predict(params, context):\n    return np.full(len(context["x"]), 0.5)\n'
    train, heldout = halves(logistic_data)
    fit = get_fitter("mle").fit(load(write_model(src), train), train, heldout, seed=0)
    assert fit.params == {} and fit.trusted
    np.testing.assert_allclose(fit.heldout_pointwise, np.log(0.5))


def test_a_fit_with_no_finite_likelihood_is_untrusted(write_model, logistic_data):
    src = '"""Always 1."""\nimport numpy as np\nPARAMS = {"a": (0.0, 1.0)}\ndef predict(params, context):\n    return np.ones(len(context["x"]))\n'
    train, heldout = halves(logistic_data)
    fit = get_fitter("mle").fit(load(write_model(src), train), train, heldout, seed=0)
    assert not fit.trusted and "finite" in fit.reason


def test_score_reuses_the_fitted_parameters(write_model, logistic_data):
    train, heldout = halves(logistic_data)
    model = load(write_model(LOGISTIC), train)
    fitter = get_fitter("mle")
    fit = fitter.fit(model, train, heldout, seed=0)
    np.testing.assert_allclose(fitter.score(model, fit, heldout), fit.heldout_pointwise)


def test_a_model_error_during_fitting_propagates(write_model, logistic_data):
    src = '"""h"""\nimport numpy as np\nPARAMS = {"a": (0.0, 1.0)}\ndef predict(params, context):\n    if params["a"] < 0.4 or params["a"] > 0.6:\n        raise ValueError("boom")\n    return np.full(len(context["x"]), 0.5)\n'
    train, heldout = halves(logistic_data)
    path = write_model(src)
    from auto_psych_harness.contracts.predictive import PredictiveModel, load_module
    module, doc = load_module(path)
    model = PredictiveModel(path, doc, {"a": (0.0, 1.0)}, module, BERNOULLI)
    with pytest.raises(ValueError, match="boom"):
        get_fitter("mle").fit(model, train, heldout, seed=0)


def test_fit_results_round_trip_through_json(write_model, logistic_data):
    train, heldout = halves(logistic_data)
    fit = get_fitter("mle").fit(load(write_model(LOGISTIC), train), train, heldout, seed=0)
    back = FitResult.from_record(fit.to_record())
    assert back.params == fit.params
    np.testing.assert_array_equal(back.heldout_pointwise, fit.heldout_pointwise)
    assert list(back.heldout_groups) == list(fit.heldout_groups)
    assert back.trusted == fit.trusted and back.score == fit.score


def test_unknown_fitter():
    with pytest.raises(KeyError, match="no fitter"):
        get_fitter("nuts")


def test_check_model_reports_the_fit(write_model, logistic_data):
    report = get_contract("predictive").check_model(
        write_model(LOGISTIC), logistic_data, BERNOULLI, get_fitter("mle"))
    assert "passed" in report and "beta" in report


def test_check_model_fails_an_untrusted_fit(write_model, logistic_data):
    src = '"""Always 1."""\nimport numpy as np\nPARAMS = {"a": (0.0, 1.0)}\ndef predict(params, context):\n    return np.ones(len(context["x"]))\n'
    with pytest.raises(ModelFailure, match="not trusted"):
        get_contract("predictive").check_model(write_model(src), logistic_data, BERNOULLI, get_fitter("mle"))
