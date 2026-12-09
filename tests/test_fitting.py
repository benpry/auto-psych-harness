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


def test_fit_results_round_trip_through_json():
    fit = FitResult(params={"beta": 1.5}, train_loglik=-3.0, heldout_pointwise=np.array([-0.1, -0.2]),
                    heldout_groups=np.array(["a", "b"], dtype=object), converged=True, trusted=True, reason="",
                    wall_time_s=0.5, fitter="mle")
    back = FitResult.from_record(fit.to_record())
    assert back.params == fit.params and back.score == fit.score and back.trusted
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
