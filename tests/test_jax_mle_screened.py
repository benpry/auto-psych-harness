"""The ``jax_mle_screened`` fitter: think-aloud's screened multistart maximum likelihood."""

import numpy as np
import pytest

from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import ModelFailure
from auto_psych_harness.fitting import FITTERS, ScreenedJaxMLEFitter, get_fitter

pytest.importorskip("jax")


class _Objective:
    def __init__(self, model, groups):
        self.model, self.groups, self.n_steps = model, groups, 10.0

    def value_and_grad(self, params):
        x = np.asarray(params, float)
        value, grad = self.model.loglik(x)
        return float(value), np.asarray(grad, float)

    def per_trace(self, params):
        return np.array([self.model.loglik(np.asarray(params, float))[0]])


class _Model:
    """A fake model: a concave log-likelihood with its maximum at ``peak``."""

    def __init__(self, bounds, types, peak, spacing=None):
        self.param_names = [f"p{i}" for i in range(len(bounds))]
        self.param_bounds, self.param_types, self.peak = bounds, types, np.asarray(peak, float)
        self.search_spacing = spacing or [None] * sum(t == "float" for t in types)
        self.screens = []

    def canonicalize(self, values):
        out = []
        for v, (lo, hi), t in zip(values, self.param_bounds, self.param_types):
            v = min(hi, max(lo, float(v)))
            out.append(float(round(v)) if t == "int" else v)
        return out

    def loglik(self, x):
        return -np.sum((x - self.peak) ** 2), -2 * (x - self.peak)

    def objective(self, train, groups=None):
        if groups is not None:
            self.screens.append(list(groups))
        return _Objective(self, groups)


def data(n_groups=20):
    groups = np.array([f"g{i:02d}" for i in range(n_groups)], dtype=object)
    return ModelData(context=None, y=np.zeros(n_groups), groups=groups)


def test_registered_and_options_checked():
    assert FITTERS["jax_mle_screened"] is ScreenedJaxMLEFitter
    fitter = get_fitter("jax_mle_screened")
    assert (fitter.starts_per_dim, fitter.max_starts, fitter.screen_iters, fitter.screen_share, fitter.polished) \
        == (8, 32, 15, 0.15, 3)
    assert fitter.predictive_draws == 1
    for bad in ({"screen_share": 0.0}, {"screen_share": 1.5}, {"max_starts": 0}, {"polished": -1}):
        with pytest.raises(ValueError):
            get_fitter("jax_mle_screened", **bad)


def test_the_screen_is_a_share_of_whole_groups_drawn_by_the_seed_in_sorted_order():
    fitter = get_fitter("jax_mle_screened")
    groups = np.array(["b", "a", "c", "a"] * 10 + [f"z{i}" for i in range(16)], dtype=object)
    ordered = sorted(set(groups.tolist()))
    order = np.random.default_rng(3).permutation(len(ordered))
    expected = [ordered[i] for i in order[:3]]   # ceil(0.15 * 19) groups
    assert fitter.screen_groups(groups, 3) == expected
    assert fitter.screen_groups(groups[::-1], 3) == expected


def test_fits_float_and_enumerates_int_parameters():
    model = _Model([(-5.0, 5.0), (1.0, 4.0), (0.1, 100.0)], ["float", "int", "float"], [1.25, 2.8, 7.0])
    fit = get_fitter("jax_mle_screened", starts_per_dim=2).fit(model, data(), seed=0)
    assert fit.converged and fit.note == ""
    assert fit.params["p1"] == 3.0
    np.testing.assert_allclose([fit.params["p0"], fit.params["p2"]], [1.25, 7.0], atol=1e-4)
    np.testing.assert_allclose(fit.train_loglik, -0.04, atol=1e-6)
    assert len(model.screens) == 1 and len(model.screens[0]) == 3


def test_a_model_with_only_int_parameters_is_evaluated_at_every_level():
    model = _Model([(0.0, 3.0)], ["int"], [2.2])
    assert get_fitter("jax_mle_screened").fit(model, data(), seed=0).params == {"p0": 2.0}


def test_every_start_in_one_corner_fails_the_model():
    class Wall(_Model):
        def loglik(self, x):   # rises steeply toward the upper corner
            return 1e6 * np.sum(x), np.full(len(x), 1e6)

    with pytest.raises(ModelFailure, match="same corner"):
        get_fitter("jax_mle_screened").fit(Wall([(0.0, 1.0), (0.0, 1.0)], ["float", "float"], [0, 0]), data(),
                                           seed=0)


def test_the_same_seed_gives_an_identical_fit():
    def fit():
        model = _Model([(-5.0, 5.0), (1.0, 4.0), (0.1, 100.0)], ["float", "int", "float"], [1.25, 2.8, 7.0])
        return get_fitter("jax_mle_screened", starts_per_dim=2).fit(model, data(), seed=7)
    first, second = fit(), fit()
    assert first == second


def test_an_integer_grid_over_the_cap_fails_the_model():
    from auto_psych_harness.fitting import MAX_INT_COMBINATIONS

    side = int(np.ceil(np.sqrt(MAX_INT_COMBINATIONS))) + 1
    model = _Model([(1.0, float(side)), (1.0, float(side))], ["int", "int"], [1, 1])
    with pytest.raises(ModelFailure, match="integer"):
        get_fitter("jax_mle_screened").fit(model, data(), seed=0)
