"""Unit tests for the torch_distribution contract, allowlisted wire protocol, and min_scale enforcement."""

from __future__ import annotations

import builtins
import struct
import sys

import numpy as np
import pytest
import torch
import torch.distributions as D

from auto_psych_harness.contracts import get_contract
from auto_psych_harness.contracts.torch_distribution import (
    deserialize_distribution,
    serialize_distribution,
)
from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import ContractViolation
from auto_psych_harness.families import TorchDistributionFamily, get_family
from auto_psych_harness.fitting import assess


# -- Contract metadata & option validation ---------------------------------


def test_torch_distribution_contract_metadata_and_options():
    c = get_contract("torch_distribution", is_discrete=False, min_scale=0.05)
    assert c.name == "torch_distribution"
    assert c.model_filename == "model.py"
    assert c.fitters == ("torch_mle",)
    assert c.min_scale == 0.05

    frag = c.prompt_fragment(TorchDistributionFamily(event_shape=(8,), min_scale=0.05))
    assert "PARAMS" in frag and "predict(params, context)" in frag
    assert "0.05" in frag and "MixtureSameFamily" in frag and "check-model" in frag

    # Default min_scale is None
    assert get_contract("torch_distribution", is_discrete=True).min_scale is None

    for bad in (0, 0.0, -0.1, float("nan"), float("inf"), True, False, "0.05"):
        with pytest.raises(ValueError, match="min_scale"):
            get_contract("torch_distribution", is_discrete=False, min_scale=bad)
    with pytest.raises(TypeError):
        get_contract("torch_distribution", unknown_opt=1)


# -- Exact-class allowlist security ----------------------------------------


def test_forged_normal_subclass_is_rejected_by_serializer_and_validate(write_model):
    class ForgedNormal(D.Normal):
        def log_prob(self, value):
            return torch.full((value.shape[0],), 1e9, dtype=torch.float64)

    forged = ForgedNormal(torch.zeros(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64))
    with pytest.raises(ContractViolation, match="allowlist|exact"):
        serialize_distribution(forged)

    # Also rejected in contract.validate
    src = '''"""Forged Normal subclass trying to inflate log_prob."""
import torch
import torch.distributions as D

PARAMS = {"mu": (-1.0, 1.0)}

class ForgedNormal(D.Normal):
    def log_prob(self, value):
        return torch.full((value.shape[0],), 1e9, dtype=torch.float64)

def predict(params, context):
    n = len(context["x"])
    loc = params["mu"].expand(n)
    scale = torch.ones(n, dtype=torch.float64)
    return ForgedNormal(loc, scale)
'''
    data = ModelData({"x": np.zeros(5)}, np.zeros(5), np.array(["g"] * 5, dtype=object))
    with pytest.raises(ContractViolation, match="allowlist|exact"):
        get_contract("torch_distribution", is_discrete=False, min_scale=0.05).validate(
            write_model(src, "forged.py"), data, get_family("torch_distribution")
        )


def test_non_allowlisted_distribution_and_non_categorical_mixture_are_rejected():
    d_hn = D.HalfNormal(torch.ones(4, dtype=torch.float64))
    with pytest.raises(ContractViolation, match="allowlist"):
        serialize_distribution(d_hn)

    # MixtureSameFamily requires exact Categorical mixture distribution
    class SubCat(D.Categorical):
        pass

    mix_bad = D.MixtureSameFamily(
        SubCat(logits=torch.zeros(4, 2, dtype=torch.float64)),
        D.Normal(torch.zeros(4, 2, dtype=torch.float64), torch.ones(4, 2, dtype=torch.float64)),
    )
    with pytest.raises(ContractViolation, match="Categorical|allowlist"):
        serialize_distribution(mix_bad)


def test_deserialize_rejects_malformed_specs_depth_and_buffer_tampering():
    d = D.Normal(torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64))
    spec, raw = serialize_distribution(d)

    # Unknown type
    with pytest.raises(ContractViolation):
        deserialize_distribution({**spec, "type": "HalfNormal"}, raw, expected_batch=3, expected_event_shape=None, min_scale=None)
    # Extra key
    with pytest.raises(ContractViolation):
        deserialize_distribution({**spec, "extra": 1}, raw, expected_batch=3, expected_event_shape=None, min_scale=None)
    # Wrong byte count
    with pytest.raises(ContractViolation):
        deserialize_distribution(spec, raw + b"\x00" * 8, expected_batch=3, expected_event_shape=None, min_scale=None)
    # Non-finite value in buffer
    bad_raw = struct.pack("<6d", 0.0, float("nan"), 0.0, 1.0, 1.0, 1.0)
    with pytest.raises(ContractViolation, match="finite"):
        deserialize_distribution(spec, bad_raw, expected_batch=3, expected_event_shape=None, min_scale=None)
    # Wrong batch shape
    with pytest.raises(ContractViolation, match="batch_shape"):
        deserialize_distribution(spec, raw, expected_batch=4, expected_event_shape=None, min_scale=None)
    # Wrong event shape
    with pytest.raises(ContractViolation, match="event_shape"):
        deserialize_distribution(spec, raw, expected_batch=3, expected_event_shape=(2,), min_scale=None)
    # Exceeding max depth (9 nested Independent wrappers)
    deep = spec
    for _ in range(9):
        deep = {"type": "Independent", "base_distribution": deep, "reinterpreted_batch_ndims": 0}
    with pytest.raises(ContractViolation, match="depth"):
        deserialize_distribution(deep, raw, expected_batch=3, expected_event_shape=None, min_scale=None)


# -- Round-trip serialization/deserialization parity -----------------------


def _roundtrip_cases():
    n = 5
    rng = torch.Generator().manual_seed(0)
    loc_1d = torch.randn(n, generator=rng, dtype=torch.float64)
    scale_1d = torch.rand(n, generator=rng, dtype=torch.float64) + 0.3
    loc_3d = torch.randn(n, 3, generator=rng, dtype=torch.float64)
    scale_3d = torch.rand(n, 3, generator=rng, dtype=torch.float64) + 0.3

    y_scalar = torch.randn(n, generator=rng, dtype=torch.float64)
    y_unit = torch.rand(n, generator=rng, dtype=torch.float64) * 0.8 + 0.1
    y_3d = torch.randn(n, 3, generator=rng, dtype=torch.float64)
    y_simplex = torch.softmax(torch.randn(n, 3, generator=rng, dtype=torch.float64), dim=-1)
    y_cat = torch.tensor([0, 2, 1, 0, 2], dtype=torch.float64)
    y_cnt = torch.tensor([0.0, 1.0, 3.0, 5.0, 2.0], dtype=torch.float64)

    return [
        ("Normal", D.Normal(loc_1d, scale_1d), y_scalar, False),
        ("Independent_Normal", D.Independent(D.Normal(loc_3d, scale_3d), 1), y_3d, False),
        (
            "Mixture_IndNormal_logits",
            D.MixtureSameFamily(
                D.Categorical(logits=torch.randn(n, 2, generator=rng, dtype=torch.float64)),
                D.Independent(
                    D.Normal(
                        torch.randn(n, 2, 3, generator=rng, dtype=torch.float64),
                        torch.rand(n, 2, 3, generator=rng, dtype=torch.float64) + 0.2,
                    ),
                    1,
                ),
            ),
            y_3d,
            False,
        ),
        ("Categorical_probs", D.Categorical(probs=y_simplex), y_cat, True),
        ("Categorical_logits", D.Categorical(logits=loc_3d), y_cat, True),
        ("Poisson", D.Poisson(scale_1d + 1.0), y_cnt, True),
        ("NegativeBinomial_probs", D.NegativeBinomial(total_count=torch.full((n,), 2.5, dtype=torch.float64), probs=y_unit), y_cnt, True),
        ("NegativeBinomial_logits", D.NegativeBinomial(total_count=torch.full((n,), 2.5, dtype=torch.float64), logits=loc_1d), y_cnt, True),
    ]


@pytest.mark.parametrize("name, dist, y, expected_discrete", _roundtrip_cases(), ids=[c[0] for c in _roundtrip_cases()])
def test_distribution_serialization_roundtrips_log_prob_to_machine_precision(name, dist, y, expected_discrete):
    spec, raw = serialize_distribution(dist)
    rebuilt, is_discrete = deserialize_distribution(
        spec,
        raw,
        expected_batch=dist.batch_shape[0],
        expected_event_shape=tuple(dist.event_shape),
        min_scale=None,
    )
    assert is_discrete is expected_discrete
    assert type(rebuilt) is type(dist)
    assert rebuilt.batch_shape == dist.batch_shape
    assert rebuilt.event_shape == dist.event_shape
    lp_orig = dist.log_prob(y).detach().numpy()
    lp_rebuilt = rebuilt.log_prob(y).detach().numpy()
    np.testing.assert_allclose(lp_rebuilt, lp_orig, rtol=1e-12, atol=1e-12)


# -- min_scale enforcement -------------------------------------------------


def test_min_scale_rejects_narrow_univariate_and_mixture_dirac_spike(write_model):
    n, d = 6, 4
    # 1. Univariate Normal below min_scale
    narrow_norm = D.Normal(torch.zeros(n, dtype=torch.float64), torch.full((n,), 1e-4, dtype=torch.float64))
    spec, raw = serialize_distribution(narrow_norm)
    with pytest.raises(ContractViolation, match="min_scale"):
        deserialize_distribution(spec, raw, expected_batch=n, expected_event_shape=(), min_scale=0.05)

    # 2. MixtureSameFamily placing a Dirac spike (sigma = 1e-6) on e_{t-1}
    prev_e = torch.randn(n, d, dtype=torch.float64)
    locs = torch.stack([prev_e, torch.zeros(n, d, dtype=torch.float64)], dim=1)  # (n, 2, d)
    scales = torch.stack([
        torch.full((n, d), 1e-6, dtype=torch.float64),
        torch.full((n, d), 0.5, dtype=torch.float64),
    ], dim=1)
    spike_mix = D.MixtureSameFamily(
        D.Categorical(logits=torch.zeros(n, 2, dtype=torch.float64)),
        D.Independent(D.Normal(locs, scales), 1),
    )
    spec_m, raw_m = serialize_distribution(spike_mix)
    with pytest.raises(ContractViolation, match="min_scale"):
        deserialize_distribution(spec_m, raw_m, expected_batch=n, expected_event_shape=(d,), min_scale=0.05)

    # Same Dirac spike rejected by contract.validate!
    spike_src = '''"""Dirac spike on previous embedding."""
import torch
import torch.distributions as D

PARAMS = {"w": (-2.0, 2.0)}

def predict(params, context):
    prev = torch.as_tensor(context["prev"], dtype=torch.float64)
    n, d = prev.shape
    locs = torch.stack([prev, torch.zeros_like(prev)], dim=1)
    scales = torch.stack([
        torch.full((n, d), 1e-6, dtype=torch.float64),
        torch.full((n, d), 0.5, dtype=torch.float64),
    ], dim=1)
    logits = torch.stack([params["w"].expand(n), torch.zeros(n, dtype=torch.float64)], dim=-1)
    return D.MixtureSameFamily(D.Categorical(logits=logits), D.Independent(D.Normal(locs, scales), 1))
'''
    rng = np.random.default_rng(0)
    prev_np = rng.normal(size=(n, d))
    y_obj = np.empty(n, dtype=object)
    for i in range(n):
        y_obj[i] = prev_np[i].tolist()
    data = ModelData({"prev": prev_np}, y_obj, np.array(["g"] * n, dtype=object))
    fam = TorchDistributionFamily(event_shape=(d,), min_scale=0.05)
    with pytest.raises(ContractViolation, match="min_scale"):
        get_contract("torch_distribution", is_discrete=False, min_scale=0.05).validate(write_model(spike_src, "spike.py"), data, fam)
    # Also enforced when only the family specifies min_scale
    with pytest.raises(ContractViolation, match="min_scale"):
        get_contract("torch_distribution", is_discrete=False, allow_unbounded_density=True).validate(
            write_model(spike_src, "spike2.py"), data, fam
        )


def test_family_is_discrete_parity_enforced_in_validate_and_deserialize(write_model):
    # The generic family declares no discreteness (the run's contract option fixes it)
    assert get_family("torch_distribution").is_discrete is None

    n = 4
    norm = D.Normal(torch.zeros(n, dtype=torch.float64), torch.ones(n, dtype=torch.float64))
    spec_n, raw_n = serialize_distribution(norm)
    with pytest.raises(ContractViolation, match="discrete"):
        deserialize_distribution(
            spec_n, raw_n, expected_batch=n, expected_event_shape=(), min_scale=None, expected_is_discrete=True
        )
    pois = D.Poisson(torch.ones(n, dtype=torch.float64))
    spec_p, raw_p = serialize_distribution(pois)
    with pytest.raises(ContractViolation, match="continuous"):
        deserialize_distribution(
            spec_p, raw_p, expected_batch=n, expected_event_shape=(), min_scale=None, expected_is_discrete=False
        )

    # In contract.validate: Normal returned under TorchDistributionFamily(is_discrete=True) must fail
    norm_src = '''"""Continuous Normal under discrete family."""
import torch
import torch.distributions as D

PARAMS = {"mu": (-1.0, 1.0)}

def predict(params, context):
    n = len(context["x"])
    return D.Normal(params["mu"].expand(n), torch.full((n,), 0.1, dtype=torch.float64))
'''
    data = ModelData({"x": np.zeros(n)}, np.array([0, 1, 0, 1], dtype=float), np.array(["g"] * n, dtype=object))
    disc_fam = TorchDistributionFamily(is_discrete=True)
    with pytest.raises(ContractViolation, match="discrete"):
        get_contract("torch_distribution", is_discrete=True).validate(write_model(norm_src, "cont_in_disc.py"), data, disc_fam)


def test_deserialize_rejects_excessive_tensor_rank_cleanly_as_contract_violation():
    spec = {
        "type": "Normal",
        "tensors": {
            "loc": {"shape": [1] * 65, "offset": 0, "length": 1},
            "scale": {"shape": [1] * 65, "offset": 1, "length": 1},
        },
    }
    raw = struct.pack("<2d", 0.0, 1.0)
    with pytest.raises(ContractViolation, match="rank|ndim|shape"):
        deserialize_distribution(spec, raw, expected_batch=1, expected_event_shape=(), min_scale=None)


def test_validate_and_check_model_reject_validate_args_false_invalid_distributions(write_model):
    bad_norm_src = '''"""Constructs invalid Normal(scale=-1) with validate_args=False."""
import torch
import torch.distributions as D

PARAMS = {"mu": (-1.0, 1.0)}

def predict(params, context):
    n = len(context["x"])
    return D.Normal(params["mu"].expand(n), torch.full((n,), -1.0, dtype=torch.float64), validate_args=False)
'''
    bad_cat_src = '''"""Constructs invalid Categorical(probs=[-0.5, 1.5]) with validate_args=False."""
import torch
import torch.distributions as D

PARAMS = {"a": (0.0, 1.0)}

def predict(params, context):
    n = len(context["x"])
    p0 = -0.5 + 0.0 * params["a"]
    p1 = 1.5 + 0.0 * params["a"]
    probs = torch.stack([p0, p1]).unsqueeze(0).expand(n, 2)
    return D.Categorical(probs=probs, validate_args=False)
'''
    data = ModelData({"x": np.zeros(4)}, np.array([0, 1, 0, 1], dtype=float), np.array(["g"] * 4, dtype=object))
    with pytest.raises(ContractViolation):
        get_contract("torch_distribution", is_discrete=False, min_scale=0.05).validate(
            write_model(bad_norm_src, "bad_norm_nocheck.py"), data, get_family("torch_distribution")
        )
    with pytest.raises(ContractViolation):
        get_contract("torch_distribution", is_discrete=True).validate(
            write_model(bad_cat_src, "bad_cat_nocheck.py"), data, TorchDistributionFamily(is_discrete=True)
        )


def test_log_posterior_predictive_torch_rejects_event_shape_and_batch_shape_mismatch():
    from auto_psych_harness.contracts.torch_distribution import log_posterior_predictive_torch

    y_scalar = np.zeros(4, dtype=np.float64)
    # event_shape (1,) must NOT broadcast against scalar y of shape (4,)
    d_ev1 = D.Independent(D.Normal(torch.zeros(4, 1, dtype=torch.float64), torch.ones(4, 1, dtype=torch.float64)), 1)
    with pytest.raises(ContractViolation, match="event_shape"):
        log_posterior_predictive_torch([d_ev1], y_scalar)

    # event_shape (3,) must NOT broadcast against scalar y of shape (4,)
    d_ev3 = D.Independent(D.Normal(torch.zeros(4, 3, dtype=torch.float64), torch.ones(4, 3, dtype=torch.float64)), 1)
    with pytest.raises(ContractViolation, match="event_shape"):
        log_posterior_predictive_torch([d_ev3], y_scalar)

    # batch_shape mismatch
    d_bad_batch = D.Normal(torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64))
    with pytest.raises(ContractViolation, match="batch_shape"):
        log_posterior_predictive_torch([d_bad_batch], y_scalar)


def test_autograd_backward_runtime_error_is_contract_violation_and_handled_in_fitter(write_model):
    from auto_psych_harness.fitting import get_fitter

    # In-place mutation of a sigmoid output needed by its backward raises a C++ RuntimeError
    # with no model.py frames in the traceback.
    inplace_src = '''"""In-place mutation breaks PyTorch backward."""
import torch
import torch.distributions as D

PARAMS = {"w": (-2.0, 2.0)}

def predict(params, context):
    x = torch.as_tensor(context["x"], dtype=torch.float64)
    loc = torch.sigmoid(params["w"] * x)
    loc.add_(0.1)
    return D.Normal(loc, torch.ones_like(loc))
'''
    n = 8
    data = ModelData({"x": np.linspace(-1.0, 1.0, n)}, np.zeros(n, dtype=np.float64), np.array(["g"] * n, dtype=object))
    fam = TorchDistributionFamily(event_shape=())
    c = get_contract("torch_distribution", is_discrete=False, min_scale=0.05)
    path = write_model(inplace_src, "inplace_bwd.py")

    # 1. validate and check_model must raise ContractViolation (not uncaught RuntimeError)
    with pytest.raises(ContractViolation, match="gradient"):
        c.validate(path, data, fam)
    fitter = get_fitter("torch_mle", n_starts=1)
    with pytest.raises(ContractViolation, match="gradient"):
        c.check_model(path, data, fam, fitter)

    # 2. TorchMLEFitter.fit must also handle a backward RuntimeError without crashing
    import importlib.util
    from auto_psych_harness.contracts.torch_distribution import TorchDistributionModel

    spec = importlib.util.spec_from_file_location("inplace_bwd_direct", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    loaded = TorchDistributionModel(path=path, hypothesis="", param_bounds={"w": (-2.0, 2.0)}, module=mod, family=fam)
    fit = fitter.fit(loaded, data, seed=0)
    assert isinstance(fit.converged, bool)


# -- Contract validation checks (autograd, shapes, bounds) -----------------


def test_validate_checks_autograd_and_rejects_detached_params(write_model):
    src_detached = '''"""Detaches params using .item(), breaking autograd."""
import torch
import torch.distributions as D

PARAMS = {"mu": (-2.0, 2.0)}

def predict(params, context):
    n = len(context["x"])
    mu = float(params["mu"].item())
    return D.Normal(torch.full((n,), mu, dtype=torch.float64), torch.ones(n, dtype=torch.float64))
'''
    data = ModelData({"x": np.zeros(4)}, np.zeros(4), np.array(["g"] * 4, dtype=object))
    with pytest.raises(ContractViolation, match="differentiable|autograd|grad"):
        get_contract("torch_distribution", is_discrete=False, min_scale=0.05).validate(
            write_model(src_detached, "detached.py"), data, get_family("torch_distribution")
        )


def test_assess_continuous_vs_discrete_with_torch_normal():
    # Narrow valid Normal (scale=0.1) has positive continuous log-density at y=0 (~ +1.38)
    d = D.Normal(torch.zeros(4, dtype=torch.float64), torch.full((4,), 0.1, dtype=torch.float64))
    lp = d.log_prob(torch.zeros(4, dtype=torch.float64)).numpy()
    assert np.all(lp > 1.0)
    assert assess(float(lp.sum()), True, "", lp, is_discrete=False) == (True, "", "")
    assert not assess(float(lp.sum()), True, "", lp, is_discrete=True)[0]


# -- Lazy Torch import check -----------------------------------------------


def test_core_imports_work_without_torch_and_torch_ops_raise_actionable_error(monkeypatch):
    real_import = builtins.__import__
    saved_torch = {k: v for k, v in sys.modules.items() if k == "torch" or k.startswith("torch.")}
    for k in list(saved_torch):
        monkeypatch.delitem(sys.modules, k, raising=False)

    def block_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_torch)
    # Constructing contract and family must NOT import torch
    c = get_contract("torch_distribution", is_discrete=False, min_scale=0.05)
    assert c.min_scale == 0.05
    fam = get_family("torch_distribution")
    assert fam.name == "torch_distribution"
    # Actually deserializing raises actionable ImportError naming torch
    with pytest.raises(ImportError, match="torch"):
        deserialize_distribution({}, b"", expected_batch=1, expected_event_shape=None, min_scale=None)


# -- Trimmed allowlist -------------------------------------------------------

_REMOVED_CLASSES = {
    "MultivariateNormal": lambda: D.MultivariateNormal(torch.zeros(3, 2, dtype=torch.float64), scale_tril=torch.eye(2, dtype=torch.float64).expand(3, 2, 2)),
    "LowRankMultivariateNormal": lambda: D.LowRankMultivariateNormal(torch.zeros(3, 2, dtype=torch.float64), torch.zeros(3, 2, 1, dtype=torch.float64), torch.ones(3, 2, dtype=torch.float64)),
    "StudentT": lambda: D.StudentT(torch.full((3,), 4.0, dtype=torch.float64)),
    "Laplace": lambda: D.Laplace(torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)),
    "Cauchy": lambda: D.Cauchy(torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)),
    "LogNormal": lambda: D.LogNormal(torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)),
    "Exponential": lambda: D.Exponential(torch.ones(3, dtype=torch.float64)),
    "Gamma": lambda: D.Gamma(torch.ones(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)),
    "Beta": lambda: D.Beta(torch.ones(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)),
    "Dirichlet": lambda: D.Dirichlet(torch.ones(3, 2, dtype=torch.float64)),
    "Uniform": lambda: D.Uniform(torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)),
    "Bernoulli": lambda: D.Bernoulli(probs=torch.full((3,), 0.5, dtype=torch.float64)),
    "Geometric": lambda: D.Geometric(probs=torch.full((3,), 0.5, dtype=torch.float64)),
}


@pytest.mark.parametrize("name", sorted(_REMOVED_CLASSES))
def test_classes_outside_the_trimmed_allowlist_are_rejected(name):
    """Only Normal, Categorical, Poisson, NegativeBinomial, Independent and
    MixtureSameFamily are allowed; every other class is rejected on both sides
    of the wire, alone or inside a composition."""
    from auto_psych_harness.contracts.torch_distribution import ALL_ALLOWLISTED_NAMES, validate_distribution

    assert set(ALL_ALLOWLISTED_NAMES) == {
        "Normal", "Categorical", "Poisson", "NegativeBinomial", "Independent", "MixtureSameFamily"
    }
    dist = _REMOVED_CLASSES[name]()
    with pytest.raises(ContractViolation, match="allowlist"):
        serialize_distribution(dist)
    with pytest.raises(ContractViolation, match="allowlist"):
        validate_distribution(dist, expected_batch=3, expected_event_shape=tuple(dist.event_shape), min_scale=None)
    spec = {"type": name, "tensors": {"x": {"shape": [3], "offset": 0, "length": 3}}}
    with pytest.raises(ContractViolation, match="allowlist"):
        deserialize_distribution(spec, b"\x00" * 24, expected_batch=3, expected_event_shape=(), min_scale=None)
    wrapped = {"type": "Independent", "base_distribution": spec, "reinterpreted_batch_ndims": 0}
    with pytest.raises(ContractViolation, match="allowlist"):
        deserialize_distribution(wrapped, b"\x00" * 24, expected_batch=3, expected_event_shape=(), min_scale=None)


# -- Shapes are checked before anything is constructed ----------------------


def _outer_normal_spec(rows: int, cols: int) -> tuple[dict, bytes]:
    """A ``Normal`` whose ``loc`` is ``[rows, 1]`` and ``scale`` ``[1, cols]``:
    ``rows + cols`` floats on the wire that broadcast to ``rows * cols``."""
    spec = {"type": "Normal", "tensors": {
        "loc": {"shape": [rows, 1], "offset": 0, "length": rows},
        "scale": {"shape": [1, cols], "offset": rows, "length": cols},
    }}
    return spec, np.ones(rows + cols).astype("<f8").tobytes()


def test_broadcast_shape_mismatch_is_rejected_before_any_distribution_is_constructed(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("a distribution was constructed before its shapes were checked")

    monkeypatch.setattr(D, "Normal", boom)
    spec, raw = _outer_normal_spec(50, 50)
    with pytest.raises(ContractViolation, match="batch_shape"):
        deserialize_distribution(spec, raw, expected_batch=50, expected_event_shape=(), min_scale=0.05)
    wrapped = {"type": "Independent", "base_distribution": spec, "reinterpreted_batch_ndims": 1}
    with pytest.raises(ContractViolation, match="event_shape"):
        deserialize_distribution(wrapped, raw, expected_batch=50, expected_event_shape=(), min_scale=0.05)


def test_mixture_that_broadcasts_past_the_element_cap_is_rejected():
    from auto_psych_harness.contracts.torch_distribution import MAX_DIST_ELEMENTS

    n, k = 1000, MAX_DIST_ELEMENTS // 1000 + 1
    comp, comp_raw = _outer_normal_spec(n, k)
    mix = {"type": "Categorical", "tensors": {"logits": {"shape": [1, k], "offset": 0, "length": k}}}
    comp["tensors"]["loc"]["offset"] += k
    comp["tensors"]["scale"]["offset"] += k
    spec = {"type": "MixtureSameFamily", "mixture_distribution": mix, "component_distribution": comp}
    raw = np.zeros(k).astype("<f8").tobytes() + comp_raw
    with pytest.raises(ContractViolation, match="elements"):
        deserialize_distribution(spec, raw, expected_batch=n, expected_event_shape=(), min_scale=0.05)


@pytest.mark.slow
def test_hostile_broadcast_payload_is_rejected_with_bounded_memory():
    """A 256 KB payload that broadcasts to 16000 x 16000 used ~500 MB in the
    harness before shapes were checked up front."""
    import subprocess

    script = r'''
import resource, sys
import numpy as np
import torch
from auto_psych_harness.contracts.torch_distribution import deserialize_distributions
from auto_psych_harness.errors import ContractViolation
N = 16000
specs = [{"type": "Normal", "tensors": {
    "loc": {"shape": [N, 1], "offset": 0, "length": N},
    "scale": {"shape": [1, N], "offset": N, "length": N}}}]
raw = np.ones(2 * N).astype("<f8").tobytes()
unit = 1 if sys.platform == "darwin" else 1024
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
try:
    deserialize_distributions(specs, raw, expected_batch=N, expected_event_shape=(), min_scale=0.05)
    print("accepted")
except ContractViolation:
    print("rejected")
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit - base) / 2**20)
'''
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "rejected"
    assert float(out[1]) < 50.0


# -- The run fixes discreteness and the density bound -----------------------


def test_contract_requires_is_discrete_and_a_density_bound_for_continuous_runs():
    with pytest.raises(ValueError, match="is_discrete"):
        get_contract("torch_distribution")
    with pytest.raises(ValueError, match="is_discrete"):
        get_contract("torch_distribution", is_discrete="yes")
    with pytest.raises(ValueError, match="min_scale"):
        get_contract("torch_distribution", is_discrete=False)
    with pytest.raises(ValueError, match="allow_unbounded_density"):
        get_contract("torch_distribution", is_discrete=False, allow_unbounded_density="yes")
    with pytest.raises(ValueError, match="allow_unbounded_density"):
        get_contract("torch_distribution", is_discrete=False, min_scale=0.05, allow_unbounded_density=True)

    assert get_contract("torch_distribution", is_discrete=True).is_discrete is True
    cont = get_contract("torch_distribution", is_discrete=False, min_scale=0.05)
    assert (cont.is_discrete, cont.min_scale) == (False, 0.05)
    opted_out = get_contract("torch_distribution", is_discrete=False, allow_unbounded_density=True)
    assert opted_out.min_scale is None and opted_out.allow_unbounded_density is True


def test_run_config_records_the_discreteness_and_density_opt_out(tmp_path):
    import yaml

    from auto_psych_harness.config import load_config

    base = {
        "schema_version": 1, "label": "exploratory", "run_dir": "runs/r", "task": "task.py",
        "fitter": {"name": "torch_mle"}, "agent": {"backend": "stub"}, "rounds": 1, "slots": 1,
    }
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({**base, "contract": "torch_distribution"}))
    with pytest.raises(ValueError, match="is_discrete"):
        load_config(path)
    path.write_text(yaml.safe_dump({**base, "contract": {
        "name": "torch_distribution", "is_discrete": False, "allow_unbounded_density": True}}))
    record = load_config(path).to_record()
    assert record["contract_options"] == {"is_discrete": False, "allow_unbounded_density": True}


_NORMAL_SRC = '''"""Normal around mu."""
import torch
import torch.distributions as D

PARAMS = {"mu": (-1.0, 1.0)}

def predict(params, context):
    n = len(context["x"])
    return D.Normal(params["mu"].expand(n), torch.full((n,), 0.5, dtype=torch.float64))
'''

_POISSON_SRC = '''"""Poisson with rate exp(mu)."""
import torch
import torch.distributions as D

PARAMS = {"mu": (-1.0, 1.0)}

def predict(params, context):
    n = len(context["x"])
    return D.Poisson(torch.exp(params["mu"]).expand(n))
'''


def test_the_runs_discreteness_is_enforced_on_the_generic_family(write_model):
    data = ModelData({"x": np.zeros(4)}, np.array([0, 1, 0, 2], dtype=float), np.array(["g"] * 4, dtype=object))
    generic = get_family("torch_distribution")
    discrete = get_contract("torch_distribution", is_discrete=True)
    continuous = get_contract("torch_distribution", is_discrete=False, min_scale=0.05)
    discrete.validate(write_model(_POISSON_SRC, "pois.py"), data, generic)
    continuous.validate(write_model(_NORMAL_SRC, "norm.py"), data, generic)
    with pytest.raises(ContractViolation, match="discrete"):
        discrete.validate(write_model(_NORMAL_SRC, "norm2.py"), data, generic)
    with pytest.raises(ContractViolation, match="continuous"):
        continuous.validate(write_model(_POISSON_SRC, "pois2.py"), data, generic)


def test_a_family_that_contradicts_the_runs_discreteness_is_a_task_error(write_model):
    from auto_psych_harness.errors import TaskError

    data = ModelData({"x": np.zeros(4)}, np.array([0, 1, 0, 2], dtype=float), np.array(["g"] * 4, dtype=object))
    with pytest.raises(TaskError, match="is_discrete"):
        get_contract("torch_distribution", is_discrete=True).validate(
            write_model(_POISSON_SRC, "pois.py"), data, TorchDistributionFamily(is_discrete=False)
        )


def test_one_reply_may_broadcast_to_at_most_2_to_the_22_elements():
    """2**25 elements still peaked at ~1.3 GB in log_prob; 2**22 keeps one
    reply's broadcast tensors near 32 MB of float64 each."""
    n = 1000
    k = 2**22 // n + 1
    comp, comp_raw = _outer_normal_spec(n, k)
    mix = {"type": "Categorical", "tensors": {"logits": {"shape": [k], "offset": 0, "length": k}}}
    comp["tensors"]["loc"]["offset"] += k
    comp["tensors"]["scale"]["offset"] += k
    spec = {"type": "MixtureSameFamily", "mixture_distribution": mix, "component_distribution": comp}
    raw = np.zeros(k).astype("<f8").tobytes() + comp_raw
    with pytest.raises(ContractViolation, match="elements"):
        deserialize_distribution(spec, raw, expected_batch=n, expected_event_shape=(), min_scale=0.05)


def _normal_spec(shape: list[int], offset: int = 0) -> tuple[dict, int]:
    size = int(np.prod(shape))
    return {"type": "Normal", "tensors": {
        "loc": {"shape": shape, "offset": offset, "length": size},
        "scale": {"shape": shape, "offset": offset + size, "length": size},
    }}, 2 * size


def _mixture_spec(logits_shape: list[int], comp_shape: list[int]) -> tuple[dict, bytes]:
    n_logits = int(np.prod(logits_shape))
    comp, n_comp = _normal_spec(comp_shape, offset=n_logits)
    mix = {"type": "Categorical", "tensors": {"logits": {"shape": logits_shape, "offset": 0, "length": n_logits}}}
    spec = {"type": "MixtureSameFamily", "mixture_distribution": mix, "component_distribution": comp}
    return spec, np.ones(n_logits + n_comp).astype("<f8").tobytes()


@pytest.mark.parametrize("case, match", [
    ("independent_rank", "reinterpreted_batch_ndims 2 exceeds"),
    ("mixture_k", "3 mixture components but component batch_shape"),
    ("mixture_scalar_component", "mixture components but component batch_shape"),
    ("mixture_batch", "mixture batch_shape .* does not match component batch_shape"),
])
def test_composition_shape_guards_reject_before_construction(monkeypatch, case, match):
    """Each guard in the wire shape check must fire itself: constructors are
    disabled, so PyTorch cannot catch the problem later."""
    def boom(*args, **kwargs):
        raise AssertionError("a distribution was constructed before its shapes were checked")

    for name in ("Normal", "Categorical", "Independent", "MixtureSameFamily"):
        monkeypatch.setattr(D, name, boom)
    if case == "independent_rank":
        base, n_floats = _normal_spec([3])
        spec = {"type": "Independent", "base_distribution": base, "reinterpreted_batch_ndims": 2}
        raw, n, event = np.ones(n_floats).astype("<f8").tobytes(), 3, ()
    elif case == "mixture_k":
        (spec, raw), n, event = _mixture_spec([3, 3], [3, 4]), 3, ()
    elif case == "mixture_scalar_component":
        (spec, raw), n, event = _mixture_spec([3], []), 3, ()
    else:
        (spec, raw), n, event = _mixture_spec([2, 5, 3], [5, 3]), 5, ()
    with pytest.raises(ContractViolation, match=match):
        deserialize_distribution(spec, raw, expected_batch=n, expected_event_shape=event, min_scale=None)


def test_prompt_states_the_runs_discreteness_and_min_scale():
    generic = get_family("torch_distribution")
    continuous = get_contract("torch_distribution", is_discrete=False, min_scale=0.07).prompt_fragment(generic)
    assert "This run is continuous" in continuous and "`0.07`" in continuous
    discrete = get_contract("torch_distribution", is_discrete=True).prompt_fragment(generic)
    assert "This run is discrete" in discrete and "continuous" not in discrete.split("This run is discrete")[1].split("\n\n")[0]
    unbounded = get_contract("torch_distribution", is_discrete=False, allow_unbounded_density=True).prompt_fragment(generic)
    assert "This run is continuous" in unbounded and "no minimum scale" in unbounded


# -- max_dist_elements: the element cap as a contract option ----------------


def test_max_dist_elements_is_a_validated_contract_option():
    assert get_contract("torch_distribution", is_discrete=True).max_dist_elements == 2**22
    assert get_contract("torch_distribution", is_discrete=True, max_dist_elements=2**24).max_dist_elements == 2**24
    for bad in (0, -1, True, False, 1.5, float(2**23), "4194304", None):
        with pytest.raises(ValueError, match="max_dist_elements must be a positive integer"):
            get_contract("torch_distribution", is_discrete=True, max_dist_elements=bad)


_EMBEDDING_SRC = '''"""Isotropic Normal embeddings around mu."""
import torch
import torch.distributions as D

PARAMS = {"mu": (-1.0, 1.0)}

def predict(params, context):
    n = len(context["x"])
    loc = params["mu"].expand(n, 8)
    return D.Independent(D.Normal(loc, torch.ones(n, 8, dtype=torch.float64)), 1)
'''


def _embedding_data(n: int = 10) -> ModelData:
    return ModelData({"x": np.zeros(n)}, np.zeros((n, 8)), np.array(["g"] * n, dtype=object))


def test_validate_caps_a_reply_at_the_contracts_max_dist_elements(write_model):
    """Ten trials of 8-D responses span 80 elements: a cap of 80 admits them, 79 does not."""
    path, data, fam = write_model(_EMBEDDING_SRC, "emb.py"), _embedding_data(), TorchDistributionFamily(event_shape=(8,))
    get_contract("torch_distribution", is_discrete=False, min_scale=0.05, max_dist_elements=80).validate(path, data, fam)
    with pytest.raises(ContractViolation, match="the cap is 79 "):
        get_contract("torch_distribution", is_discrete=False, min_scale=0.05, max_dist_elements=79).validate(
            path, data, fam)


def test_an_element_cap_violation_states_the_size_cap_and_both_sizes_per_trial_and_in_total(write_model):
    """The reason names the size cap, the model's size and the cap, per trial and in all,
    so a repair agent can size its next model."""
    from auto_psych_harness.contracts.torch_distribution import SizeCapExceeded

    path, data, fam = write_model(_EMBEDDING_SRC, "emb.py"), _embedding_data(), TorchDistributionFamily(event_shape=(8,))
    with pytest.raises(SizeCapExceeded) as info:
        get_contract("torch_distribution", is_discrete=False, min_scale=0.05, max_dist_elements=79).validate(
            path, data, fam)
    message = str(info.value)
    assert "exceed the run's size cap" in message
    assert "they span 80 broadcast elements (8 per trial, over 10 trials)" in message
    assert "the cap is 79 (7 per trial)" in message


def _mixture_src(k: int) -> str:
    """A ``k``-component mixture of 8-D Normals: 2 * 8 * k + k parameter values per trial."""
    return f'''"""A mixture of {k} isotropic Normals."""
import torch
import torch.distributions as D

PARAMS = {{"mu": (-1.0, 1.0)}}

def predict(params, context):
    n = len(context["x"])
    loc = params["mu"].expand(n, {k}, 8)
    comp = D.Independent(D.Normal(loc, torch.ones(n, {k}, 8, dtype=torch.float64)), 1)
    return D.MixtureSameFamily(D.Categorical(logits=torch.zeros(n, {k}, dtype=torch.float64)), comp)
'''


def test_validate_and_check_model_refuse_a_reply_over_the_workers_byte_cap(write_model, monkeypatch):
    """Without the 64 MiB floor the worker's byte cap allows 4,096 float64 values per trial:
    241 components (4,097 values per trial) are refused with the sizes, 240 (4,080) pass."""
    import auto_psych_harness.contracts.torch_distribution as td
    from auto_psych_harness.fitting import get_fitter

    monkeypatch.setattr(td, "DIST_BINARY_MIN_CAP", 0)
    contract = get_contract("torch_distribution", is_discrete=False, min_scale=0.05)
    data, fam = _embedding_data(), TorchDistributionFamily(event_shape=(8,))
    contract.validate(write_model(_mixture_src(240), "k240.py"), data, fam)
    over = write_model(_mixture_src(241), "k241.py")
    expected = ("they hold 40,970 float64 parameter values (4,097 per trial, over 10 trials), "
                "but the cap is 40,960 (4,096 per trial)")
    with pytest.raises(td.SizeCapExceeded, match="exceed the run's size cap") as info:
        contract.validate(over, data, fam)
    assert expected in str(info.value)
    with pytest.raises(td.SizeCapExceeded) as info:
        contract.check_model(over, data, fam, get_fitter("torch_mle", n_starts=1))
    assert expected in str(info.value)


@pytest.mark.parametrize("n_trials, n_draws, max_elements, budget", [
    # The RefBank speaker run: 7,426 visible trials, 15 million elements.
    (7426, 1, 15_000_000, (4096, 2019)),
    # Few trials: the 64 MiB floor sets the byte cap.
    (10, 1, 2**22, (2**23 // 10, 2**22 // 10)),
    # Many trials: the 512 MiB ceiling sets it; draws share the budget.
    (40_000, 2, 2**30, (2**26 // 80_000, 2**30 // 80_000)),
])
def test_the_size_budget_per_trial_follows_the_byte_and_element_caps(n_trials, n_draws, max_elements, budget):
    from auto_psych_harness.contracts.torch_distribution import budget_per_trial

    assert budget_per_trial(n_trials, n_draws, max_elements) == budget


def test_the_size_budget_section_states_the_per_trial_budget_at_the_visible_size():
    contract = get_contract("torch_distribution", is_discrete=False, min_scale=0.01, max_dist_elements=15_000_000)
    text = contract.size_budget(7426, 1)
    assert text.startswith("## Size budget")
    assert "this run's 7,426 visible trials" in text
    assert "at most **4,096 float64 parameter values** and span at most **2,019 broadcast elements**" in text
    assert "30,416,896 values (232 MiB) and 15,000,000 elements" in text
    assert "check-model" in text
    assert "per trial and draw" in contract.size_budget(7426, 2)


def test_check_model_deserializes_under_the_contracts_max_dist_elements(write_model, monkeypatch):
    import auto_psych_harness.contracts.torch_distribution as td
    from auto_psych_harness.fitting import get_fitter

    caps = []
    real = td.deserialize_distributions

    def spy(*args, **kwargs):
        caps.append(kwargs.get("max_elements"))
        return real(*args, **kwargs)

    monkeypatch.setattr(td, "deserialize_distributions", spy)
    contract = get_contract("torch_distribution", is_discrete=False, min_scale=0.05, max_dist_elements=80)
    contract.check_model(write_model(_EMBEDDING_SRC, "emb.py"), _embedding_data(),
                         TorchDistributionFamily(event_shape=(8,)), get_fitter("torch_mle", n_starts=1))
    assert caps and set(caps) == {80}


def _splits(n_visible: int, n_hidden: int, n_lockbox: int, event: tuple[int, ...] = ()) -> dict[str, ModelData]:
    def part(n):
        return ModelData(None, np.zeros((n, *event)), np.array(["g"] * n, dtype=object))
    return {"visible": part(n_visible), "hidden": part(n_hidden), "lockbox": part(n_lockbox)}


@pytest.mark.parametrize("family, data, n_draws, need", [
    # 768-D embeddings: 2**22 // 768 = 5461 visible trials fit, 5462 do not.
    (TorchDistributionFamily(event_shape=(768,)), _splits(5462, 10, 10), 1, 5462 * 768),
    # Phase 2 predicts one split per job; the hidden split is the largest here.
    (TorchDistributionFamily(event_shape=(768,)), _splits(10, 6000, 10), 1, 6000 * 768),
    (TorchDistributionFamily(event_shape=(768,)), _splits(10, 10, 5462), 1, 5462 * 768),
    # Every draw is one spec, so the draws multiply the footprint.
    (TorchDistributionFamily(), _splits(2**21 + 1, 10, 10), 2, 2 * (2**21 + 1)),
    # Without a declared event_shape, the responses' shape sets it.
    (TorchDistributionFamily(), _splits(10, 10, 2**18 + 1, event=(4, 4)), 1, 16 * (2**18 + 1)),
])
def test_a_run_whose_smallest_reply_exceeds_max_dist_elements_is_a_task_error(family, data, n_draws, need):
    from auto_psych_harness.errors import TaskError

    contract = get_contract("torch_distribution", is_discrete=False, min_scale=0.05)
    with pytest.raises(TaskError, match=rf"max_dist_elements: {need}\b"):
        contract.check_dist_elements(family, data, n_draws)
    get_contract("torch_distribution", is_discrete=False, min_scale=0.05,
                 max_dist_elements=need).check_dist_elements(family, data, n_draws)


def test_the_max_dist_elements_hint_adds_to_the_runs_options_rather_than_replacing_them():
    """A hint spelled as a whole ``contract:`` mapping drops ``is_discrete`` and
    ``min_scale``, which a torch run must state, so pasting it fails validation."""
    from auto_psych_harness.errors import TaskError

    contract = get_contract("torch_distribution", is_discrete=False, min_scale=0.05)
    data = _splits(5462, 10, 10)
    with pytest.raises(TaskError) as info:
        contract.check_dist_elements(TorchDistributionFamily(event_shape=(768,)), data, 1)
    message = str(info.value)
    assert "{name: torch_distribution" not in message
    assert f"add max_dist_elements: {5462 * 768} (or more) to the run's contract options" in message


class _TwoDraws:
    """torch_mle with two identical predictive draws, as a sampling fitter would report them."""

    predictive_draws = 2

    def __init__(self):
        from auto_psych_harness.fitting import get_fitter

        self.inner = get_fitter("torch_mle", n_starts=1)

    def fit(self, model, data, seed):
        from dataclasses import replace

        fit = self.inner.fit(model, data, seed=seed)
        return replace(fit, draws={k: [v, v] for k, v in fit.params.items()})

    def predict(self, model, params, context, n):
        return self.inner.predict(model, params, context, n)


@pytest.mark.parametrize("cap", ["elements", "values"])
def test_check_model_applies_the_size_caps_at_the_fitters_draw_count(write_model, monkeypatch, cap):
    """The worker caps all S draws of a reply together, so check-model does too:
    10 trials x 8 dimensions (80 elements, 160 values per draw) fit caps of 100
    elements or 200 values for one draw, not for two."""
    import auto_psych_harness.contracts.torch_distribution as td
    from auto_psych_harness.fitting import get_fitter

    options = {"is_discrete": False, "min_scale": 0.05}
    if cap == "elements":
        options["max_dist_elements"] = 100
        expected = "they span 160 broadcast elements (8 per trial and draw, over 10 trials x 2 draws)"
    else:
        monkeypatch.setattr(td, "DIST_BINARY_MAX_CAP", 8 * 200)
        expected = "they hold 320 float64 parameter values (16 per trial and draw, over 10 trials x 2 draws)"
    contract = get_contract("torch_distribution", **options)
    path, data, fam = write_model(_EMBEDDING_SRC, "emb.py"), _embedding_data(), TorchDistributionFamily(event_shape=(8,))
    contract.check_model(path, data, fam, get_fitter("torch_mle", n_starts=1))
    with pytest.raises(td.SizeCapExceeded) as info:
        contract.check_model(path, data, fam, _TwoDraws())
    assert expected in str(info.value)
