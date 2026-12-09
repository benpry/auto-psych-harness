import numpy as np
import pytest

from auto_psych_harness.contracts import get_contract
from auto_psych_harness.errors import ContractViolation
from auto_psych_harness.families import get_family

from conftest import LOGISTIC

BERNOULLI = get_family("bernoulli")


def contract():
    return get_contract("predictive")


def test_predictive_contract_metadata():
    c = contract()
    assert c.name == "predictive"
    assert c.model_filename == "model.py"
    assert "mle" in c.fitters
    fragment = c.prompt_fragment(BERNOULLI)
    assert "PARAMS" in fragment and "predict(params, context)" in fragment
    assert "check-model" in fragment


def test_the_prompt_describes_the_prediction_in_the_familys_words():
    from stub_family import RAGGED

    assert BERNOULLI.prediction_description in contract().prompt_fragment(BERNOULLI)
    assert "P(response = 1)" in BERNOULLI.prediction_description
    ragged = contract().prompt_fragment(RAGGED)
    assert RAGGED.prediction_description in ragged and "P(response = 1)" not in ragged


def test_a_valid_model_loads(write_model, logistic_data):
    model = contract().validate(write_model(LOGISTIC), logistic_data, BERNOULLI)
    assert model.param_bounds == {"beta": (0.0, 10.0)}
    assert model.hypothesis == "Choices follow a logistic function of x."
    ll = model.pointwise_loglik({"beta": 0.0}, logistic_data)
    np.testing.assert_allclose(ll, np.log(0.5))


@pytest.mark.parametrize(
    "source, match",
    [
        ("import numpy as np\nPARAMS = {}\ndef predict(params, context):\n    return context['x'] * 0 + 0.5\n",
         "docstring"),
        ('"""h"""\ndef predict(params, context):\n    return 0.5\n', "PARAMS"),
        ('"""h"""\nPARAMS = {"b": (0, float("inf"))}\ndef predict(params, context):\n    return 0.5\n', "finite"),
        ('"""h"""\nPARAMS = {"b": (1.0, 0.0)}\ndef predict(params, context):\n    return 0.5\n', "low < high"),
        ('"""h"""\nPARAMS = {}\n', "predict"),
        ('"""h"""\nPARAMS = {}\ndef predict(params, context:\n', "SyntaxError"),
        ('"""h"""\nPARAMS = {}\ndef predict(params, context):\n    return [0.5]\n', "length"),
    ],
)
def test_contract_violations_name_the_problem(write_model, logistic_data, source, match):
    with pytest.raises(ContractViolation, match=match):
        contract().validate(write_model(source), logistic_data, BERNOULLI)


def test_a_model_with_no_parameters_is_allowed(write_model, logistic_data):
    src = '"""Always indifferent."""\nimport numpy as np\nPARAMS = {}\ndef predict(params, context):\n    return np.full(len(context["x"]), 0.5)\n'
    model = contract().validate(write_model(src), logistic_data, BERNOULLI)
    assert model.param_bounds == {}


def test_an_error_inside_predict_propagates_with_the_model_frame(write_model, logistic_data):
    src = '"""h"""\nPARAMS = {}\ndef predict(params, context):\n    return context["missing"]\n'
    path = write_model(src)
    with pytest.raises(KeyError) as info:
        contract().validate(path, logistic_data, BERNOULLI)
    import traceback
    assert any(f.filename == str(path) for f in traceback.extract_tb(info.value.__traceback__))


def test_sample_draws_responses_from_the_prediction(write_model, logistic_data):
    model = contract().validate(write_model(LOGISTIC), logistic_data, BERNOULLI)
    y = model.sample({"beta": 0.0}, logistic_data.context, len(logistic_data), np.random.default_rng(0))
    assert y.shape == logistic_data.y.shape and set(np.unique(y)) <= {0, 1}
