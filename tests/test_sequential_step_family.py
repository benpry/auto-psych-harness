"""The ``sequential_step`` response family: an action among a step's candidates, scored with a
fixed lapse whose denominator the response carries (think-aloud's objective)."""

import numpy as np
import pytest

from auto_psych_harness.errors import ContractViolation
from auto_psych_harness.families import FAMILIES, SequentialStep, get_family


def pairs(*items):
    """A response column as the loop holds it: an object array of (index, n_lapse) pairs."""
    out = np.empty(len(items), dtype=object)
    out[:] = [tuple(i) for i in items]
    return out


def test_registered_with_think_aloud_lapse():
    fam = get_family("sequential_step")
    assert fam is FAMILIES["sequential_step"]
    assert isinstance(fam, SequentialStep)
    assert fam.lapse == 0.01
    assert fam.is_discrete is True
    assert fam.nuisance_params == ()
    assert fam.prediction_description.strip()


def test_lapse_must_lie_in_unit_interval():
    with pytest.raises(ValueError, match="lapse"):
        SequentialStep(lapse=1.0)
    with pytest.raises(ValueError, match="lapse"):
        SequentialStep(lapse=-0.1)


def test_sizes_come_from_the_context():
    fam = get_family("sequential_step")
    np.testing.assert_array_equal(fam.prediction_sizes({"n_options": [3, 1, 4]}, 3), [3, 1, 4])
    with pytest.raises(KeyError):
        fam.prediction_sizes({"n_legal": [3]}, 1)


def test_a_prediction_sums_to_one_or_to_zero_per_trial():
    fam = get_family("sequential_step")
    sizes = np.array([2, 3])
    np.testing.assert_allclose(fam.check_prediction([[0.5, 0.5], [0.0, 0.0, 0.0]], sizes),
                               [0.5, 0.5, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(fam.check_prediction(np.array([1.0, 0.0, 0.2, 0.3, 0.5]), sizes),
                               [1.0, 0.0, 0.2, 0.3, 0.5])
    for bad in ([[0.5, 0.4], [0.2, 0.3, 0.5]],      # sums to 0.9
                [[1.5, -0.5], [0.2, 0.3, 0.5]],     # negative
                [[np.nan, 1.0], [0.2, 0.3, 0.5]],   # not finite
                [0.5, 0.5, 0.2, 0.8]):              # wrong size
        with pytest.raises(ContractViolation):
            fam.check_prediction(bad, sizes)


def test_valid_responses_are_an_index_up_to_the_size_and_a_positive_lapse_count():
    fam = get_family("sequential_step")
    sizes = np.array([3, 3, 3, 3, 3, 3])
    y = pairs((0, 5), (2, 1), (3, 7), (4, 7), (1, 0), (-1, 3))
    np.testing.assert_array_equal(fam.valid_responses(y, sizes), [True, True, True, False, False, False])
    malformed = np.empty(2, dtype=object)
    malformed[:] = ["a", (1.5, 2)]
    np.testing.assert_array_equal(fam.valid_responses(malformed, np.array([3, 3])), [False, False])


def test_log_prob_mixes_the_lapse_over_the_responses_own_count():
    fam = SequentialStep(lapse=0.1)
    sizes = np.array([2, 3, 3])
    flat = fam.check_prediction([[0.25, 0.75], [0.2, 0.3, 0.5], [0.0, 0.0, 0.0]], sizes)
    # an action on the list; an action off it (index == size: the model gives it 0); a step
    # where the model predicts nothing (all zeros)
    y = pairs((1, 4), (3, 9), (0, 2))
    expected = [np.log(0.9 * 0.75 + 0.1 / 4), np.log(0.1 / 9), np.log(0.1 / 2)]
    np.testing.assert_allclose(fam.log_prob(y, flat, sizes, {}), expected)


def test_log_prob_accepts_a_two_column_array():
    fam = SequentialStep(lapse=0.0)
    sizes = np.array([2])
    np.testing.assert_allclose(fam.log_prob(np.array([[0, 1]]), np.array([0.25, 0.75]), sizes, {}), [np.log(0.25)])


def test_sampling_needs_the_tasks_own_simulator():
    with pytest.raises(NotImplementedError):
        get_family("sequential_step").sample(np.array([1.0]), np.array([1]), np.random.default_rng(0))
