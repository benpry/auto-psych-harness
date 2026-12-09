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
    assert c.fitters == ("mle", "jax_mle", "numpyro_nuts")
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
        ('"""h"""\nPARAMS = {"a": (0, 10**400)}\ndef predict(params, context):\n    return 0.5\n', "pair of numbers"),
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


def test_model_params_cannot_collide_with_family_nuisance_params(write_model):
    from auto_psych_harness.data import ModelData

    nb = get_family("negative_binomial")
    data = ModelData({"x": np.array([0.0, 1.0, 2.0])}, np.array([1, 2, 3]), np.array(["g0", "g0", "g1"]))
    src = (
        '"""Collides with dispersion."""\n'
        'import numpy as np\n'
        'PARAMS = {"dispersion": (0.1, 10.0)}\n'
        'def predict(params, context):\n'
        '    return np.exp(context["x"] * 0.1)\n'
    )
    with pytest.raises(ContractViolation, match="dispersion"):
        contract().validate(write_model(src), data, nb)


def test_predictive_model_strips_nuisance_params_in_predict_and_exposes_all_bounds(write_model):
    from auto_psych_harness.data import ModelData

    nb = get_family("negative_binomial")
    data = ModelData({"x": np.array([0.0, 1.0, 2.0])}, np.array([1, 3, 5]), np.array(["g0", "g0", "g1"]))
    src = (
        '"""Log-linear mean count model."""\n'
        'import numpy as np\n'
        'PARAMS = {"a": (-2.0, 2.0)}\n'
        'def predict(params, context):\n'
        '    assert set(params) == {"a"}, f"unexpected keys: {set(params)}"\n'
        '    return np.exp(params["a"] + 0.2 * context["x"])\n'
    )
    model = contract().validate(write_model(src), data, nb)
    assert model.param_bounds == {"a": (-2.0, 2.0)}
    assert model.all_param_bounds == {"a": (-2.0, 2.0), "dispersion": nb.nuisance_param_bounds["dispersion"]}
    # predict strips nuisance params; pointwise_loglik and sample forward them to family
    pred = model.predict({"a": 0.5, "dispersion": 2.0}, data.context, len(data))
    np.testing.assert_allclose(pred, np.exp(0.5 + 0.2 * data.context["x"]))
    ll = model.pointwise_loglik({"a": 0.5, "dispersion": 2.0}, data)
    assert ll.shape == (3,) and np.all(np.isfinite(ll))
    y = model.sample({"a": 0.5, "dispersion": 2.0}, data.context, len(data), np.random.default_rng(0))
    assert y.shape == (3,) and np.all(y >= 0)


def test_pointwise_loglik_jax_traces_through_predict_raw(write_model, logistic_data):
    import jax
    import jax.numpy as jnp

    src = (
        '"""JAX logistic model."""\n'
        'import jax.numpy as jnp\n'
        'PARAMS = {"beta": (0.0, 10.0)}\n'
        'def predict(params, context):\n'
        '    return 1.0 / (1.0 + jnp.exp(-params["beta"] * jnp.asarray(context["x"])))\n'
    )
    model = contract().validate(write_model(src), logistic_data, BERNOULLI)
    val, grad = jax.value_and_grad(lambda b: jnp.sum(model.pointwise_loglik_jax({"beta": b}, logistic_data)))(2.0)
    assert np.isfinite(float(val)) and np.isfinite(float(grad))
    np.testing.assert_allclose(float(val), float(np.sum(model.pointwise_loglik({"beta": 2.0}, logistic_data))), rtol=1e-5)
