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
    c = get_contract("torch_distribution", min_scale=0.05)
    assert c.name == "torch_distribution"
    assert c.model_filename == "model.py"
    assert c.fitters == ("torch_mle",)
    assert c.min_scale == 0.05

    frag = c.prompt_fragment(TorchDistributionFamily(event_shape=(8,), min_scale=0.05))
    assert "PARAMS" in frag and "predict(params, context)" in frag
    assert "0.05" in frag and "MixtureSameFamily" in frag and "check-model" in frag

    # Default min_scale is None
    assert get_contract("torch_distribution").min_scale is None

    for bad in (0, 0.0, -0.1, float("nan"), float("inf"), True, False, "0.05"):
        with pytest.raises(ValueError, match="min_scale"):
            get_contract("torch_distribution", min_scale=bad)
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
        get_contract("torch_distribution").validate(write_model(src, "forged.py"), data, get_family("torch_distribution"))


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
    # SPD covariance for MultivariateNormal
    a = torch.randn(n, 3, 3, generator=rng, dtype=torch.float64) * 0.3
    cov = a @ a.transpose(-1, -2) + 0.5 * torch.eye(3, dtype=torch.float64)
    tril = torch.linalg.cholesky(cov)

    y_scalar = torch.randn(n, generator=rng, dtype=torch.float64)
    y_pos = torch.rand(n, generator=rng, dtype=torch.float64) + 0.2
    y_unit = torch.rand(n, generator=rng, dtype=torch.float64) * 0.8 + 0.1
    y_3d = torch.randn(n, 3, generator=rng, dtype=torch.float64)
    y_simplex = torch.softmax(torch.randn(n, 3, generator=rng, dtype=torch.float64), dim=-1)
    y_bin = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0], dtype=torch.float64)
    y_cat = torch.tensor([0, 2, 1, 0, 2], dtype=torch.float64)
    y_cnt = torch.tensor([0.0, 1.0, 3.0, 5.0, 2.0], dtype=torch.float64)

    return [
        ("Normal", D.Normal(loc_1d, scale_1d), y_scalar, False),
        ("Independent_Normal", D.Independent(D.Normal(loc_3d, scale_3d), 1), y_3d, False),
        ("MVN_scale_tril", D.MultivariateNormal(loc_3d, scale_tril=tril), y_3d, False),
        ("MVN_cov", D.MultivariateNormal(loc_3d, covariance_matrix=cov), y_3d, False),
        ("LowRankMVN", D.LowRankMultivariateNormal(loc_3d, torch.randn(n, 3, 1, generator=rng, dtype=torch.float64) * 0.2, torch.full((n, 3), 0.4, dtype=torch.float64)), y_3d, False),
        ("StudentT", D.StudentT(torch.full((n,), 4.0, dtype=torch.float64), loc_1d, scale_1d), y_scalar, False),
        ("Laplace", D.Laplace(loc_1d, scale_1d), y_scalar, False),
        ("Cauchy", D.Cauchy(loc_1d, scale_1d), y_scalar, False),
        ("LogNormal", D.LogNormal(loc_1d, scale_1d), y_pos, False),
        ("Exponential", D.Exponential(scale_1d), y_pos, False),
        ("Gamma", D.Gamma(scale_1d + 1.0, scale_1d), y_pos, False),
        ("Beta", D.Beta(scale_1d + 1.0, scale_1d + 0.5), y_unit, False),
        ("Dirichlet", D.Dirichlet(scale_3d + 1.0), y_simplex, False),
        ("Uniform", D.Uniform(torch.zeros(n, dtype=torch.float64), torch.ones(n, dtype=torch.float64)), y_unit, False),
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
        (
            "Mixture_MVN_probs",
            D.MixtureSameFamily(
                D.Categorical(probs=torch.tensor([[0.3, 0.7]] * n, dtype=torch.float64)),
                D.MultivariateNormal(
                    torch.randn(n, 2, 3, generator=rng, dtype=torch.float64),
                    scale_tril=tril.unsqueeze(1).expand(n, 2, 3, 3),
                ),
            ),
            y_3d,
            False,
        ),
        ("Bernoulli_probs", D.Bernoulli(probs=y_unit), y_bin, True),
        ("Bernoulli_logits", D.Bernoulli(logits=loc_1d), y_bin, True),
        ("Categorical_probs", D.Categorical(probs=y_simplex), y_cat, True),
        ("Categorical_logits", D.Categorical(logits=loc_3d), y_cat, True),
        ("Poisson", D.Poisson(scale_1d + 1.0), y_cnt, True),
        ("NegativeBinomial_probs", D.NegativeBinomial(total_count=torch.full((n,), 2.5, dtype=torch.float64), probs=y_unit), y_cnt, True),
        ("NegativeBinomial_logits", D.NegativeBinomial(total_count=torch.full((n,), 2.5, dtype=torch.float64), logits=loc_1d), y_cnt, True),
        ("Geometric_probs", D.Geometric(probs=y_unit), y_cnt, True),
        ("Geometric_logits", D.Geometric(logits=loc_1d), y_cnt, True),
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
        get_contract("torch_distribution", min_scale=0.05).validate(write_model(spike_src, "spike.py"), data, fam)
    # Also enforced when only the family specifies min_scale
    with pytest.raises(ContractViolation, match="min_scale"):
        get_contract("torch_distribution").validate(write_model(spike_src, "spike2.py"), data, fam)


def test_min_scale_enforced_on_mvn_lowrank_and_other_continuous_families():
    n = 3
    # MVN with small eigenvalue despite unit diagonal in scale_tril:
    # L = [[1, 0], [50, 1]] has min singular value ~ 0.02 < 0.05!
    tril_bad = torch.tensor([[[1.0, 0.0], [50.0, 1.0]]] * n, dtype=torch.float64)
    mvn_bad = D.MultivariateNormal(torch.zeros(n, 2, dtype=torch.float64), scale_tril=tril_bad)
    spec, raw = serialize_distribution(mvn_bad)
    with pytest.raises(ContractViolation, match="min_scale"):
        deserialize_distribution(spec, raw, expected_batch=n, expected_event_shape=(2,), min_scale=0.05)

    # MVN right at min_scale passes cleanly
    tril_ok = torch.eye(2, dtype=torch.float64).expand(n, 2, 2) * 0.05
    mvn_ok = D.MultivariateNormal(torch.zeros(n, 2, dtype=torch.float64), scale_tril=tril_ok)
    spec_ok, raw_ok = serialize_distribution(mvn_ok)
    deserialize_distribution(spec_ok, raw_ok, expected_batch=n, expected_event_shape=(2,), min_scale=0.05)

    # LowRankMultivariateNormal with cov_diag < min_scale**2 fails
    lr_bad = D.LowRankMultivariateNormal(
        torch.zeros(n, 2, dtype=torch.float64),
        torch.zeros(n, 2, 1, dtype=torch.float64),
        torch.full((n, 2), 0.01**2, dtype=torch.float64),
    )
    spec_lr, raw_lr = serialize_distribution(lr_bad)
    with pytest.raises(ContractViolation, match="min_scale"):
        deserialize_distribution(spec_lr, raw_lr, expected_batch=n, expected_event_shape=(2,), min_scale=0.05)

    # Laplace, StudentT, Cauchy, LogNormal
    for dist in (
        D.Laplace(torch.zeros(n, dtype=torch.float64), torch.full((n,), 0.01, dtype=torch.float64)),
        D.StudentT(torch.full((n,), 3.0, dtype=torch.float64), torch.zeros(n, dtype=torch.float64), torch.full((n,), 0.01, dtype=torch.float64)),
        D.Cauchy(torch.zeros(n, dtype=torch.float64), torch.full((n,), 0.01, dtype=torch.float64)),
        D.LogNormal(torch.zeros(n, dtype=torch.float64), torch.full((n,), 0.01, dtype=torch.float64)),
    ):
        s, r = serialize_distribution(dist)
        with pytest.raises(ContractViolation, match="min_scale"):
            deserialize_distribution(s, r, expected_batch=n, expected_event_shape=(), min_scale=0.05)


@pytest.mark.parametrize(
    "name, dist_factory",
    [
        ("Uniform_narrow", lambda n: D.Uniform(torch.zeros(n, dtype=torch.float64), torch.full((n,), 1e-8, dtype=torch.float64))),
        ("Exponential_huge_rate", lambda n: D.Exponential(torch.full((n,), 1e8, dtype=torch.float64))),
        ("Gamma_narrow", lambda n: D.Gamma(torch.full((n,), 100.0, dtype=torch.float64), torch.full((n,), 1e6, dtype=torch.float64))),
        ("Beta_narrow", lambda n: D.Beta(torch.full((n,), 1e6, dtype=torch.float64), torch.full((n,), 1e6, dtype=torch.float64))),
        ("Dirichlet_narrow", lambda n: D.Dirichlet(torch.full((n, 3), 1e8, dtype=torch.float64))),
        ("LogNormal_tiny_loc", lambda n: D.LogNormal(torch.full((n,), -20.0, dtype=torch.float64), torch.full((n,), 0.05, dtype=torch.float64))),
    ],
)
def test_min_scale_blocks_all_continuous_bypasses_directly_and_in_mixture(name, dist_factory):
    n = 3
    dist = dist_factory(n)
    spec, raw = serialize_distribution(dist)
    with pytest.raises(ContractViolation, match="min_scale"):
        deserialize_distribution(spec, raw, expected_batch=n, expected_event_shape=tuple(dist.event_shape), min_scale=0.05)

    # Also blocked inside MixtureSameFamily (second component is wide, first is the bypass)
    if name == "Dirichlet_narrow":
        conc = torch.stack([
            torch.full((n, 3), 1e8, dtype=torch.float64),
            torch.full((n, 3), 2.0, dtype=torch.float64),
        ], dim=1)
        comp = D.Dirichlet(conc)
    elif name == "Uniform_narrow":
        comp = D.Uniform(
            torch.zeros(n, 2, dtype=torch.float64),
            torch.stack([torch.full((n,), 1e-8, dtype=torch.float64), torch.ones(n, dtype=torch.float64)], dim=1),
        )
    elif name == "Exponential_huge_rate":
        comp = D.Exponential(
            torch.stack([torch.full((n,), 1e8, dtype=torch.float64), torch.ones(n, dtype=torch.float64)], dim=1)
        )
    elif name == "Gamma_narrow":
        comp = D.Gamma(
            torch.stack([torch.full((n,), 100.0, dtype=torch.float64), torch.full((n,), 2.0, dtype=torch.float64)], dim=1),
            torch.stack([torch.full((n,), 1e6, dtype=torch.float64), torch.ones(n, dtype=torch.float64)], dim=1),
        )
    elif name == "Beta_narrow":
        comp = D.Beta(
            torch.stack([torch.full((n,), 1e6, dtype=torch.float64), torch.full((n,), 2.0, dtype=torch.float64)], dim=1),
            torch.stack([torch.full((n,), 1e6, dtype=torch.float64), torch.full((n,), 2.0, dtype=torch.float64)], dim=1),
        )
    else:  # LogNormal_tiny_loc
        comp = D.LogNormal(
            torch.stack([torch.full((n,), -20.0, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)], dim=1),
            torch.stack([torch.full((n,), 0.05, dtype=torch.float64), torch.ones(n, dtype=torch.float64)], dim=1),
        )
    mix = D.MixtureSameFamily(D.Categorical(logits=torch.zeros(n, 2, dtype=torch.float64)), comp)
    spec_m, raw_m = serialize_distribution(mix)
    with pytest.raises(ContractViolation, match="min_scale"):
        deserialize_distribution(spec_m, raw_m, expected_batch=n, expected_event_shape=tuple(mix.event_shape), min_scale=0.05)


def test_family_is_discrete_parity_enforced_in_validate_and_deserialize(write_model):
    # Generic family has is_discrete=None (allows either); explicit True/False is strictly enforced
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
        get_contract("torch_distribution").validate(write_model(norm_src, "cont_in_disc.py"), data, disc_fam)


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
    c = get_contract("torch_distribution")
    with pytest.raises(ContractViolation):
        c.validate(write_model(bad_norm_src, "bad_norm_nocheck.py"), data, get_family("torch_distribution"))
    with pytest.raises(ContractViolation):
        c.validate(write_model(bad_cat_src, "bad_cat_nocheck.py"), data, TorchDistributionFamily(is_discrete=True))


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


def test_check_model_handles_lowrank_mvn_negative_cov_diag_without_linalg_crash(write_model):
    from auto_psych_harness.errors import ModelFailure
    from auto_psych_harness.fitting import get_fitter

    # Valid at midpoint (0.7) and rng(0) draws (~1.06, 0.10, -0.493 -> cov_diag > 0),
    # but lower bound a=-0.6 gives cov_diag=-0.1 < 0, which L-BFGS-B probes when y is tightly concentrated.
    src = '''"""LowRankMVN with validate_args=False whose cov_diag can turn negative near the lower bound."""
import torch
import torch.distributions as D

PARAMS = {"a": (-0.6, 2.0)}

def predict(params, context):
    n = len(context["idx"])
    loc = torch.zeros((n, 2), dtype=torch.float64)
    cov_factor = torch.full((n, 2, 1), 0.1, dtype=torch.float64)
    cov_diag = (params["a"] + 0.5).expand(n, 2)
    return D.LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=False)
'''
    n = 12
    y_obj = np.empty(n, dtype=object)
    for i in range(n):
        y_obj[i] = [0.0, 0.0]
    data = ModelData({"idx": np.arange(n)}, y_obj, np.array(["g"] * n, dtype=object))
    fam = TorchDistributionFamily(event_shape=(2,))
    c = get_contract("torch_distribution")
    fitter = get_fitter("torch_mle", n_starts=2)
    path = write_model(src, "lowrank_neg.py")
    # Must NEVER raise an uncaught RuntimeError/_LinAlgError; either converges cleanly or raises ModelFailure
    try:
        report = c.check_model(path, data, fam, fitter)
        assert "check-model passed" in report
    except ModelFailure:
        pass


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
    c = get_contract("torch_distribution")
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
        get_contract("torch_distribution").validate(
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
    c = get_contract("torch_distribution", min_scale=0.05)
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
