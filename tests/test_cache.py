"""Tests for the content-addressed fit cache."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from auto_psych_harness.cache import CachedFit, FitCache, fit_cache_key
from auto_psych_harness.fitting import FitResult
from auto_psych_harness.records import SCHEMA_VERSION, read_json

GROUPS = np.array(["g1", "g1", "g2", "g2"], dtype=object)


def _fit(*, converged: bool = True, trusted: bool = True, train_loglik: float = -5.0, pointwise=None) -> FitResult:
    pw = np.asarray([-0.2, -0.3, -0.4, -0.1] if pointwise is None else pointwise, dtype=float)
    return FitResult(
        params={"beta": 1.25},
        draws={"beta": [1.2, 1.3]},
        train_loglik=train_loglik,
        heldout_pointwise=pw,
        heldout_groups=GROUPS,
        converged=converged,
        trusted=trusted,
        reason="" if trusted else "failed",
        wall_time_s=0.42,
        fitter="mle",
    )


def _base_key_args(**overrides):
    args = {
        "model_source": b'"""h"""\nPARAMS = {"beta": (-10.0, 10.0)}\n',
        "data_hash": "datahash123",
        "split_json_hash": "splithash456",
        "contract": "predictive",
        "contract_options": {},
        "family": "bernoulli",
        "fitter": "mle",
        "fitter_options": {"n_starts": 4},
        "seed": 42,
        "split_mode": "eval",
    }
    args.update(overrides)
    return args


def test_fit_cache_key_is_deterministic_and_sensitive_to_every_field():
    base = fit_cache_key(**_base_key_args())
    assert len(base) == 64
    assert base == fit_cache_key(**_base_key_args())

    mutations = [
        {"model_source": b'"""h"""\nPARAMS = {"beta": (-5.0, 5.0)}\n'},
        {"data_hash": "other_data"},
        {"split_json_hash": "other_split"},
        {"contract": "torch_distribution"},
        {"contract_options": {"min_scale": 0.01}},
        {"family": "poisson"},
        {"fitter": "jax_mle"},
        {"fitter_options": {"n_starts": 8}},
        {"seed": 43},
        {"split_mode": "lockbox"},
    ]
    for change in mutations:
        assert fit_cache_key(**_base_key_args(**change)) != base, change


def test_fit_cache_key_rejects_unknown_split_mode():
    with pytest.raises(ValueError, match="split_mode"):
        fit_cache_key(**_base_key_args(split_mode="train"))


def test_fit_cache_round_trips_trusted_fit_with_schema_version_and_draws(tmp_path):
    cache = FitCache(tmp_path / "fit_cache")
    key = fit_cache_key(**_base_key_args())
    assert cache.get(key) is None

    original = _fit()
    assert cache.put(key, original, is_discrete=False) is True

    path = tmp_path / "fit_cache" / f"{key}.json"
    raw = read_json(path)
    assert raw["schema_version"] == SCHEMA_VERSION
    assert raw["draws"] == original.draws
    assert raw["is_discrete"] is False
    assert not any(p.name.startswith(".") for p in (tmp_path / "fit_cache").iterdir())

    loaded = cache.get(key)
    assert isinstance(loaded, CachedFit)
    assert loaded.is_discrete is False
    assert loaded.fit.params == original.params
    assert loaded.fit.draws == original.draws
    assert loaded.fit.train_loglik == original.train_loglik
    assert np.allclose(loaded.fit.heldout_pointwise, original.heldout_pointwise)
    assert list(loaded.fit.heldout_groups) == list(original.heldout_groups)
    assert loaded.fit.converged is True
    assert loaded.fit.trusted is True


@pytest.mark.parametrize(
    "bad_fit",
    [
        _fit(trusted=False),
        _fit(converged=False),
        _fit(train_loglik=math.nan),
        _fit(train_loglik=-math.inf),
        _fit(pointwise=[-0.1, math.nan, -0.2, -0.3]),
        _fit(pointwise=[-0.1, -math.inf, -0.2, -0.3]),
    ],
)
def test_fit_cache_never_stores_untrusted_unconverged_or_nonfinite_fits(tmp_path, bad_fit):
    cache = FitCache(tmp_path / "fit_cache")
    key = fit_cache_key(**_base_key_args())
    assert cache.put(key, bad_fit) is False
    assert cache.get(key) is None
    assert not (tmp_path / "fit_cache" / f"{key}.json").exists()


def test_fit_cache_treats_corrupt_or_wrong_schema_entries_as_miss(tmp_path):
    cache = FitCache(tmp_path / "fit_cache")
    key = fit_cache_key(**_base_key_args())
    (tmp_path / "fit_cache").mkdir()
    path = tmp_path / "fit_cache" / f"{key}.json"

    path.write_text("{not valid json", encoding="utf-8")
    assert cache.get(key) is None

    path.write_text(json.dumps({"schema_version": 999, "fit": {}}), encoding="utf-8")
    assert cache.get(key) is None

    # Even if someone forged an untrusted entry on disk, get() refuses it.
    untrusted_rec = {"schema_version": SCHEMA_VERSION, "fit": _fit(trusted=False).to_record(), "draws": {}, "is_discrete": True}
    path.write_text(json.dumps(untrusted_rec), encoding="utf-8")
    assert cache.get(key) is None


def test_fit_cache_lockbox_round_trip_and_nonfinite_rejection(tmp_path):
    cache = FitCache(tmp_path / "fit_cache")
    key = fit_cache_key(**_base_key_args(split_mode="lockbox"))
    assert cache.get_lockbox(key) is None
    assert cache.put_lockbox(key, float("-inf")) is False
    assert cache.put_lockbox(key, float("nan")) is False
    assert cache.put_lockbox(key, -42.5) is True
    assert cache.get_lockbox(key) == pytest.approx(-42.5)
