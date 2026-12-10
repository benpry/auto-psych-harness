import numpy as np
import pytest
from scipy.stats import nbinom, poisson

from auto_psych_harness.errors import ContractViolation, ModelFailure
from auto_psych_harness.families import FAMILIES, ResponseFamily, get_family


def test_contract_violation_is_a_model_failure():
    assert issubclass(ContractViolation, ModelFailure)


def test_all_step3_families_are_registered_and_have_protocol_attributes():
    expected = {"bernoulli", "categorical_varying", "poisson", "negative_binomial", "sequential_action"}
    assert expected <= set(FAMILIES)
    for name in expected:
        fam = get_family(name)
        assert fam is FAMILIES[name]
        assert fam.name == name
        assert isinstance(fam.prediction_description, str) and fam.prediction_description.strip()
        assert isinstance(fam.nuisance_params, tuple)
        assert set(fam.nuisance_param_bounds) == set(fam.nuisance_params)
        for p, (lo, hi) in fam.nuisance_param_bounds.items():
            assert np.isfinite(lo) and np.isfinite(hi) and lo < hi, (name, p, lo, hi)
    with pytest.raises(KeyError, match="no response family"):
        get_family("nope")


def test_response_family_protocol_declares_description_and_nuisance_bounds():
    annotations = ResponseFamily.__annotations__
    assert "prediction_description" in annotations
    assert "nuisance_param_bounds" in annotations
    assert "is_discrete" in annotations


def test_existing_families_are_discrete():
    for name in ("bernoulli", "categorical_varying", "poisson", "negative_binomial", "sequential_action"):
        assert get_family(name).is_discrete is True


def test_torch_distribution_family_registration_config_and_vector_responses():
    from auto_psych_harness.families import TorchDistributionFamily

    fam = get_family("torch_distribution")
    assert isinstance(fam, TorchDistributionFamily)
    assert fam.name == "torch_distribution"
    assert fam.is_discrete is None
    assert fam.nuisance_params == ()
    assert fam.nuisance_param_bounds == {}
    assert fam.event_shape is None
    assert fam.min_scale is None
    assert TorchDistributionFamily(is_discrete=True).is_discrete is True

    # Configured task-local instance
    emb_fam = TorchDistributionFamily(event_shape=(4,), is_discrete=False, min_scale=0.05)
    assert emb_fam.event_shape == (4,)
    assert emb_fam.is_discrete is False
    assert emb_fam.min_scale == 0.05
    np.testing.assert_array_equal(emb_fam.prediction_sizes({}, 3), [1, 1, 1])

    # Stack 1-D object array of lists or numpy arrays -> contiguous (n, 4) float64
    y_lists = np.empty(3, dtype=object)
    y_lists[0] = [1.0, 2.0, 3.0, 4.0]
    y_lists[1] = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    y_lists[2] = (9, 10, 11, 12)
    stacked = emb_fam.stack_responses(y_lists)
    assert stacked.dtype == np.float64 and stacked.shape == (3, 4) and stacked.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(stacked[1], [5.0, 6.0, 7.0, 8.0])
    np.testing.assert_array_equal(emb_fam.valid_responses(y_lists, np.ones(3, dtype=int)), [True, True, True])

    # Scalar responses stack to 1-D float64
    y_scalar = np.array([0.5, -1.2, 3.0])
    assert fam.stack_responses(y_scalar).shape == (3,)
    np.testing.assert_array_equal(fam.valid_responses(y_scalar, np.ones(3, dtype=int)), [True, True, True])

    # Invalid responses (NaN, Inf, wrong length, None, string, bool)
    y_bad = np.empty(6, dtype=object)
    y_bad[0] = [1.0, 2.0, 3.0, 4.0]
    y_bad[1] = [1.0, np.nan, 3.0, 4.0]
    y_bad[2] = [1.0, 2.0, 3.0]  # wrong dim
    y_bad[3] = None
    y_bad[4] = "not a vector"
    y_bad[5] = [1.0, np.inf, 3.0, 4.0]
    np.testing.assert_array_equal(
        emb_fam.valid_responses(y_bad, np.ones(6, dtype=int)),
        [True, False, False, False, False, False],
    )

    # Unconfigured family still detects inconsistent shapes across trials
    y_mixed = np.empty(2, dtype=object)
    y_mixed[0] = [1.0, 2.0]
    y_mixed[1] = [1.0, 2.0, 3.0]
    np.testing.assert_array_equal(fam.valid_responses(y_mixed, np.ones(2, dtype=int)), [True, False])

    # Invalid constructor arguments
    with pytest.raises(ValueError, match="min_scale"):
        TorchDistributionFamily(min_scale=0.0)
    with pytest.raises(ValueError, match="min_scale"):
        TorchDistributionFamily(min_scale=-0.1)
    with pytest.raises(ValueError, match="min_scale"):
        TorchDistributionFamily(min_scale=True)
    with pytest.raises(ValueError, match="event_shape"):
        TorchDistributionFamily(event_shape=(0,))
    with pytest.raises(ValueError, match="event_shape"):
        TorchDistributionFamily(event_shape=(True,))
    with pytest.raises(ValueError, match="is_discrete"):
        TorchDistributionFamily(is_discrete="no")  # type: ignore[arg-type]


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


def test_bernoulli_log_prob_jax_matches_numpy_with_finite_boundary_grad():
    import jax
    import jax.numpy as jnp

    fam = get_family("bernoulli")
    sizes = fam.prediction_sizes({}, 3)
    y = np.array([1, 0, 0])
    p_np = np.array([0.25, 0.0, 0.8])
    lp_np = fam.log_prob(y, p_np, sizes, {})
    lp_jax = fam.log_prob(y, jnp.asarray(p_np), sizes, {})
    np.testing.assert_allclose(np.asarray(lp_jax), lp_np, rtol=1e-6)
    grad = jax.grad(lambda p: jnp.sum(fam.log_prob(y, p, sizes, {})))(jnp.asarray(p_np))
    assert np.all(np.isfinite(np.asarray(grad)))
    np.testing.assert_allclose(np.asarray(grad), [1.0 / 0.25, -1.0, -1.0 / 0.2], rtol=1e-5)


def test_bernoulli_sample_matches_its_probabilities():
    fam = get_family("bernoulli")
    y = fam.sample(np.full(20000, 0.3), np.ones(20000, dtype=int), np.random.default_rng(0))
    assert set(np.unique(y)) <= {0, 1}
    assert abs(y.mean() - 0.3) < 0.01


# -- categorical_varying ---------------------------------------------------


@pytest.mark.parametrize(
    "context, expected",
    [
        ({"option_sets": [["a", "b"], ["c", "d", "e"]], "messages": ["hi", "there"]}, [2, 3]),
        ({"option_set": [["a", "b", "c"], ["d", "e"]]}, [3, 2]),
        ({"option_sizes": np.array([4, 2])}, [4, 2]),
    ],
)
def test_categorical_varying_prediction_sizes(context, expected):
    fam = get_family("categorical_varying")
    np.testing.assert_array_equal(fam.prediction_sizes(context, 2), expected)


def test_categorical_varying_check_prediction_accepts_ragged_and_flat():
    fam = get_family("categorical_varying")
    sizes = np.array([2, 3])
    ragged = [np.array([0.2, 0.8]), np.array([0.1, 0.3, 0.6])]
    flat = fam.check_prediction(ragged, sizes)
    np.testing.assert_allclose(flat, [0.2, 0.8, 0.1, 0.3, 0.6])
    # Re-checking its own canonical flat form succeeds.
    np.testing.assert_allclose(fam.check_prediction(flat, sizes), flat)
    # 2-D array works when option sizes are equal.
    equal_flat = fam.check_prediction(np.array([[0.3, 0.7], [0.6, 0.4]]), np.array([2, 2]))
    np.testing.assert_allclose(equal_flat, [0.3, 0.7, 0.6, 0.4])
    # Flat 1-D JAX array is accepted too.
    import jax.numpy as jnp

    np.testing.assert_allclose(fam.check_prediction(jnp.asarray(flat), sizes), flat, rtol=1e-6)


@pytest.mark.parametrize(
    "pred, sizes, match",
    [
        ([[0.5, 0.5]], [2, 3], "2"),
        ([[0.5, 0.5], [0.5, 0.5]], [2, 3], "length"),
        ([[0.5, 0.6], [0.2, 0.3, 0.5]], [2, 3], "sum to 1"),
        (np.array([0.5, 0.6, 0.2, 0.3, 0.5]), [2, 3], "sum to 1"),
        ([[-0.1, 1.1], [0.2, 0.3, 0.5]], [2, 3], "non-negative"),
        ([[np.nan, 1.0], [0.2, 0.3, 0.5]], [2, 3], "finite"),
        ([[10**400, 0.0], [0.2, 0.3, 0.5]], [2, 3], "vector"),
    ],
)
def test_categorical_varying_rejects_invalid_predictions(pred, sizes, match):
    with pytest.raises(ContractViolation, match=match):
        get_family("categorical_varying").check_prediction(pred, np.asarray(sizes, dtype=int))


def test_categorical_varying_log_prob_and_jax_grad():
    import jax
    import jax.numpy as jnp

    fam = get_family("categorical_varying")
    sizes = np.array([2, 3, 2])
    flat = np.array([0.2, 0.8, 0.1, 0.3, 0.6, 0.0, 1.0])
    y = np.array([1, 2, 0])
    lp = fam.log_prob(y, flat, sizes, {})
    np.testing.assert_allclose(lp, [np.log(0.8), np.log(0.6), -np.inf])

    # JAX path with flat array and sequence of arrays
    lp_jax_flat = fam.log_prob(y, jnp.asarray(flat), sizes, {})
    np.testing.assert_allclose(np.asarray(lp_jax_flat), lp, rtol=1e-6)
    seq = [jnp.array([0.2, 0.8]), jnp.array([0.1, 0.3, 0.6]), jnp.array([0.5, 0.5])]
    y_pos = np.array([1, 2, 0])
    grad = jax.grad(lambda b: jnp.sum(fam.log_prob(
        y_pos,
        [jax.nn.softmax(b * jnp.array([0.0, 1.0])),
         jax.nn.softmax(b * jnp.array([0.0, 1.0, 2.0])),
         jax.nn.softmax(b * jnp.array([1.0, 0.0]))],
        sizes,
        {},
    )))(1.5)
    assert np.isfinite(float(grad))
    assert len(seq) == 3

    with pytest.raises(ValueError, match="out of range"):
        fam.log_prob(np.array([2, 0, 0]), flat, sizes, {})


def test_categorical_varying_sample_matches_probabilities():
    fam = get_family("categorical_varying")
    n = 10000
    sizes = np.full(n, 3, dtype=int)
    probs = np.tile([0.2, 0.5, 0.3], n)
    y = fam.sample(probs, sizes, np.random.default_rng(0))
    assert y.shape == (n,)
    counts = np.bincount(y, minlength=3) / n
    np.testing.assert_allclose(counts, [0.2, 0.5, 0.3], atol=0.02)


# -- poisson ---------------------------------------------------------------


@pytest.mark.parametrize(
    "prediction, match",
    [
        ([1.0, 2.0], "length 3"),
        ([1.0, np.nan, 2.0], "finite"),
        ([1.0, 0.0, 2.0], "positive"),
        ([1.0, -0.5, 2.0], "positive"),
        ([10**400, 1.0, 1.0], "array of numbers"),
    ],
)
def test_poisson_rejects_invalid_predictions(prediction, match):
    with pytest.raises(ContractViolation, match=match):
        get_family("poisson").check_prediction(prediction, np.ones(3, dtype=int))


def test_poisson_log_prob_matches_scipy_and_jax_grad():
    import jax
    import jax.numpy as jnp

    fam = get_family("poisson")
    sizes = fam.prediction_sizes({}, 4)
    y = np.array([0, 1, 5, 12])
    lam = np.array([0.5, 2.0, 4.5, 10.0])
    lp = fam.log_prob(y, lam, sizes, {})
    np.testing.assert_allclose(lp, poisson.logpmf(y, lam), rtol=1e-12)

    lp_jax = fam.log_prob(y, jnp.asarray(lam), sizes, {})
    np.testing.assert_allclose(np.asarray(lp_jax), lp, rtol=1e-5)
    grad = jax.grad(lambda r: jnp.sum(fam.log_prob(y, r, sizes, {})))(jnp.asarray(lam))
    np.testing.assert_allclose(np.asarray(grad), y / lam - 1.0, rtol=1e-5)


def test_poisson_sample_matches_rate():
    fam = get_family("poisson")
    y = fam.sample(np.full(20000, 4.5), np.ones(20000, dtype=int), np.random.default_rng(0))
    assert np.all(y >= 0) and np.issubdtype(y.dtype, np.integer)
    assert abs(y.mean() - 4.5) < 0.06
    assert abs(y.var() - 4.5) < 0.15


# -- negative_binomial -----------------------------------------------------


def test_negative_binomial_has_dispersion_nuisance_param():
    fam = get_family("negative_binomial")
    assert fam.nuisance_params == ("dispersion",)
    lo, hi = fam.nuisance_param_bounds["dispersion"]
    assert 0 < lo < 1.0 < hi


@pytest.mark.parametrize(
    "prediction, match",
    [
        ([1.0, 2.0], "length 3"),
        ([1.0, np.inf, 2.0], "finite"),
        ([1.0, 0.0, 2.0], "positive"),
        ([-1.0, 1.0, 2.0], "positive"),
    ],
)
def test_negative_binomial_rejects_invalid_predictions(prediction, match):
    with pytest.raises(ContractViolation, match=match):
        get_family("negative_binomial").check_prediction(prediction, np.ones(3, dtype=int))


def test_negative_binomial_log_prob_matches_scipy_and_jax_grad():
    import jax
    import jax.numpy as jnp

    fam = get_family("negative_binomial")
    sizes = fam.prediction_sizes({}, 4)
    y = np.array([0, 2, 7, 15])
    mu = np.array([1.0, 3.0, 6.0, 10.0])
    r = 2.5
    lp = fam.log_prob(y, mu, sizes, {"dispersion": r})
    expected = nbinom.logpmf(y, r, r / (r + mu))
    np.testing.assert_allclose(lp, expected, rtol=1e-12)

    # JAX value & gradients w.r.t. both mu and dispersion
    lp_jax = fam.log_prob(y, jnp.asarray(mu), sizes, {"dispersion": jnp.asarray(r)})
    np.testing.assert_allclose(np.asarray(lp_jax), expected, rtol=1e-5)
    g_mu, g_r = jax.grad(
        lambda m, disp: jnp.sum(fam.log_prob(y, m, sizes, {"dispersion": disp})),
        argnums=(0, 1),
    )(jnp.asarray(mu), jnp.asarray(r))
    assert np.all(np.isfinite(np.asarray(g_mu))) and np.isfinite(float(g_r))
    # Analytical d/dmu NB logpmf = y/mu - (y + r)/(r + mu)
    np.testing.assert_allclose(np.asarray(g_mu), y / mu - (y + r) / (r + mu), rtol=1e-5)


def test_negative_binomial_sample_matches_mean_and_overdispersed_variance():
    fam = get_family("negative_binomial")
    mu, r = 5.0, 2.0
    n = 40000
    y = fam.sample(np.full(n, mu), np.ones(n, dtype=int), np.random.default_rng(0), {"dispersion": r})
    assert np.all(y >= 0) and np.issubdtype(y.dtype, np.integer)
    assert abs(y.mean() - mu) < 0.08
    expected_var = mu + mu**2 / r  # 17.5
    assert abs(y.var() - expected_var) < 0.6


# -- sequential_action -----------------------------------------------------


@pytest.mark.parametrize(
    "context, expected",
    [
        ({"n_legal": [3, 5, 2]}, [3, 5, 2]),
        ({"legal_sizes": np.array([2, 4, 3])}, [2, 4, 3]),
        ({"option_sizes": [4, 2, 2]}, [4, 2, 2]),
    ],
)
def test_sequential_action_prediction_sizes(context, expected):
    fam = get_family("sequential_action")
    np.testing.assert_array_equal(fam.prediction_sizes(context, 3), expected)


def test_sequential_action_log_prob_lapse_and_sample():
    import jax
    import jax.numpy as jnp
    from auto_psych_harness.families import SequentialAction

    fam0 = get_family("sequential_action")
    sizes = np.array([2, 4])
    flat = fam0.check_prediction([[0.25, 0.75], [0.1, 0.2, 0.3, 0.4]], sizes)
    y = np.array([0, 3])
    np.testing.assert_allclose(fam0.log_prob(y, flat, sizes, {}), [np.log(0.25), np.log(0.4)])

    # With fixed lapse (think-aloud convention)
    fam_lapse = SequentialAction(lapse=0.1)
    expected = np.log(np.array([0.9 * 0.25 + 0.1 / 2, 0.9 * 0.4 + 0.1 / 4]))
    np.testing.assert_allclose(fam_lapse.log_prob(y, flat, sizes, {}), expected, rtol=1e-12)
    lp_jax = fam_lapse.log_prob(y, jnp.asarray(flat), sizes, {})
    np.testing.assert_allclose(np.asarray(lp_jax), expected, rtol=1e-6)
    grad = jax.grad(lambda p: jnp.sum(fam_lapse.log_prob(y, p, sizes, {})))(jnp.asarray(flat))
    assert np.all(np.isfinite(np.asarray(grad)))

    # Sampling respects lapse
    n = 15000
    y_s = fam_lapse.sample(np.tile([1.0, 0.0], n), np.full(n, 2, dtype=int), np.random.default_rng(0))
    assert abs(np.mean(y_s == 0) - 0.95) < 0.01

    with pytest.raises(ValueError, match="lapse"):
        SequentialAction(lapse=1.0)
    with pytest.raises(ValueError, match="lapse"):
        SequentialAction(lapse=-0.1)
