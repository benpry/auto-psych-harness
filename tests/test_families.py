import numpy as np
import pytest

from auto_psych_harness.errors import ContractViolation, ModelFailure
from auto_psych_harness.families import FAMILIES, get_family


def test_contract_violation_is_a_model_failure():
    assert issubclass(ContractViolation, ModelFailure)


def test_bernoulli_is_registered():
    assert get_family("bernoulli") is FAMILIES["bernoulli"]
    with pytest.raises(KeyError, match="no response family"):
        get_family("nope")


@pytest.mark.parametrize(
    "prediction, match",
    [
        ([0.5, 0.5], "length 3"),
        ([0.5, np.nan, 0.5], "finite"),
        ([0.5, 1.5, 0.5], r"\[0, 1\]"),
        ([[0.5], [0.5], [0.5]], "length 3"),
        ("abc", "array of numbers"),
        ([10**400, 0.5, 0.5], "array of numbers"),
    ],
)
def test_bernoulli_rejects_invalid_predictions(prediction, match):
    with pytest.raises(ContractViolation, match=match):
        get_family("bernoulli").check_prediction(prediction, np.ones(3, dtype=int))


def test_bernoulli_log_prob_is_pointwise():
    fam = get_family("bernoulli")
    sizes = fam.prediction_sizes({}, 3)
    p = fam.check_prediction([0.25, 0.25, 1.0], sizes)
    lp = fam.log_prob(np.array([1, 0, 0]), p, sizes, {})
    np.testing.assert_allclose(lp, [np.log(0.25), np.log(0.75), -np.inf])


def test_bernoulli_sample_matches_its_probabilities():
    fam = get_family("bernoulli")
    y = fam.sample(np.full(20000, 0.3), np.ones(20000, dtype=int), np.random.default_rng(0))
    assert set(np.unique(y)) <= {0, 1}
    assert abs(y.mean() - 0.3) < 0.01
