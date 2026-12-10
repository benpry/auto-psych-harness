"""Fast unit tests for TorchMLEFitter: recovery, autograd parity, 0-param, and config validation."""

from __future__ import annotations

import builtins
import sys

import numpy as np
import pytest
import torch
import yaml

from auto_psych_harness.config import load_config
from auto_psych_harness.contracts import get_contract
from auto_psych_harness.data import ModelData
from auto_psych_harness.families import TorchDistributionFamily, get_family
from auto_psych_harness.fitting import FITTERS, get_fitter


def _make_obj_y(arr: np.ndarray) -> np.ndarray:
    out = np.empty(len(arr), dtype=object)
    for i in range(len(arr)):
        out[i] = arr[i].tolist()
    return out


def test_torch_mle_is_registered_and_validates_options_without_importing_torch(monkeypatch, tmp_path):
    assert "torch_mle" in FITTERS

    real_import = builtins.__import__
    saved_torch = {k: v for k, v in sys.modules.items() if k == "torch" or k.startswith("torch.")}
    for k in list(saved_torch):
        monkeypatch.delitem(sys.modules, k, raising=False)

    def block_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_torch)
    f = get_fitter("torch_mle", n_starts=3, maxiter=200)
    assert f.name == "torch_mle" and f.predictive_draws == 1

    # Valid YAML config loads eagerly without importing torch
    base = {
        "schema_version": 1,
        "label": "exploratory",
        "run_dir": "runs/r",
        "task": "task.py",
        "contract": {"name": "torch_distribution", "min_scale": 0.05},
        "fitter": {"name": "torch_mle", "n_starts": 2, "maxiter": 100},
        "agent": {"backend": "stub"},
        "rounds": 1,
        "slots": 1,
    }
    cfg_path = tmp_path / "ok.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    cfg = load_config(cfg_path)
    assert cfg.contract == "torch_distribution"
    assert cfg.contract_options == {"min_scale": 0.05}
    assert cfg.fitter.name == "torch_mle"

    # Invalid options rejected eagerly by load_config
    for bad_contract in (
        {"name": "torch_distribution", "min_scale": -1},
        {"name": "torch_distribution", "min_scale": 0.0},
        {"name": "torch_distribution", "min_scale": True},
        {"name": "torch_distribution", "unknown": 1},
    ):
        p = tmp_path / "bad_c.yaml"
        p.write_text(yaml.safe_dump({**base, "contract": bad_contract}))
        with pytest.raises(ValueError, match="contract"):
            load_config(p)

    for bad_fitter in (
        {"name": "torch_mle", "n_starts": 0},
        {"name": "torch_mle", "n_starts": True},
        {"name": "torch_mle", "maxiter": -5},
        {"name": "torch_mle", "unknown": 1},
        {"name": "mle"},  # incompatible with torch_distribution contract
    ):
        p = tmp_path / "bad_f.yaml"
        p.write_text(yaml.safe_dump({**base, "fitter": bad_fitter}))
        with pytest.raises(ValueError, match="fitter"):
            load_config(p)


def test_torch_mle_simulate_and_refit_independent_normal(write_model):
    src = '''"""Isotropic Gaussian embeddings around a scaled feature vector."""
import torch
import torch.distributions as D

PARAMS = {"w": (-3.0, 3.0), "log_sigma": (-2.5, 1.5)}

def predict(params, context):
    x = torch.as_tensor(context["x"], dtype=torch.float64)
    loc = params["w"] * x
    sigma = torch.exp(params["log_sigma"])
    scale = sigma.expand_as(loc)
    return D.Independent(D.Normal(loc, scale), 1)
'''
    rng = np.random.default_rng(0)
    n, d = 600, 4
    x = rng.normal(size=(n, d))
    true_w, true_sigma = 1.4, 0.35
    y = rng.normal(loc=true_w * x, scale=true_sigma)
    data = ModelData({"x": x}, _make_obj_y(y), np.array(["g"] * n, dtype=object))
    fam = TorchDistributionFamily(event_shape=(d,), min_scale=0.05)
    contract = get_contract("torch_distribution", min_scale=0.05)
    model = contract.validate(write_model(src, "ind_norm.py"), data, fam)

    fitter = get_fitter("torch_mle", n_starts=3)
    fit = fitter.fit(model, data, seed=0)
    assert fit.converged and fit.note == "" and np.isfinite(fit.train_loglik)
    assert abs(fit.params["w"] - true_w) < 0.08
    assert abs(np.exp(fit.params["log_sigma"]) - true_sigma) < 0.05

    # Determinism
    assert fitter.fit(model, data, seed=0) == fit

    # check_model reports distribution type and parameters
    report = contract.check_model(model.path, data, fam, fitter)
    assert "check-model passed" in report
    assert "Independent(Normal, 1)" in report
    assert "log_sigma" in report


def test_torch_mle_simulate_and_refit_multivariate_normal(write_model):
    src = '''"""Correlated 2-D MultivariateNormal with learned mean, scale, and correlation."""
import torch
import torch.distributions as D

PARAMS = {"mu0": (-3.0, 3.0), "mu1": (-3.0, 3.0), "sigma": (0.1, 3.0), "rho": (-0.85, 0.85)}

def predict(params, context):
    n = len(context["idx"])
    loc = torch.stack([params["mu0"], params["mu1"]]).unsqueeze(0).expand(n, 2)
    s = params["sigma"]
    rho = params["rho"]
    zero = torch.zeros((), dtype=torch.float64)
    l00 = s
    l10 = s * rho
    l11 = s * torch.sqrt(1.0 - rho * rho)
    row0 = torch.stack([l00, zero])
    row1 = torch.stack([l10, l11])
    tril = torch.stack([row0, row1]).unsqueeze(0).expand(n, 2, 2)
    return D.MultivariateNormal(loc, scale_tril=tril)
'''
    rng = np.random.default_rng(1)
    n = 800
    true_mu = np.array([0.8, -0.6])
    true_s, true_rho = 0.6, 0.65
    cov = true_s**2 * np.array([[1.0, true_rho], [true_rho, 1.0]])
    y = rng.multivariate_normal(true_mu, cov, size=n)
    data = ModelData({"idx": np.arange(n)}, _make_obj_y(y), np.array(["g"] * n, dtype=object))
    fam = TorchDistributionFamily(event_shape=(2,), min_scale=0.05)
    model = get_contract("torch_distribution", min_scale=0.05).validate(write_model(src, "mvn.py"), data, fam)

    fit = get_fitter("torch_mle", n_starts=3).fit(model, data, seed=0)
    assert fit.converged
    assert abs(fit.params["mu0"] - true_mu[0]) < 0.1
    assert abs(fit.params["mu1"] - true_mu[1]) < 0.1
    assert abs(fit.params["sigma"] - true_s) < 0.08
    assert abs(fit.params["rho"] - true_rho) < 0.1


def test_torch_mle_simulate_and_refit_mixture_over_embeddings_and_autograd_parity(write_model):
    src = '''"""Mixture of previous embedding and target prototype."""
import torch
import torch.distributions as D

PARAMS = {"logit_repeat": (-3.0, 3.0), "log_s_rep": (-2.5, 0.5), "log_s_proto": (-2.0, 1.0)}

def predict(params, context):
    prev = torch.as_tensor(context["prev"], dtype=torch.float64)
    proto = torch.as_tensor(context["proto"], dtype=torch.float64)
    n, d = prev.shape
    locs = torch.stack([prev, proto], dim=1)
    s_rep = torch.exp(params["log_s_rep"]).expand(n, d)
    s_proto = torch.exp(params["log_s_proto"]).expand(n, d)
    scales = torch.stack([s_rep, s_proto], dim=1)
    logits = torch.stack([params["logit_repeat"].expand(n), torch.zeros(n, dtype=torch.float64)], dim=-1)
    return D.MixtureSameFamily(D.Categorical(logits=logits), D.Independent(D.Normal(locs, scales), 1))
'''
    rng = np.random.default_rng(2)
    n, d = 500, 6
    prev = rng.normal(size=(n, d))
    proto = rng.normal(size=(n, d))
    p_rep = 0.65
    true_logit = float(np.log(p_rep / (1.0 - p_rep)))
    true_s_rep, true_s_proto = 0.15, 0.6
    is_rep = rng.random(n) < p_rep
    y = np.where(
        is_rep[:, None],
        rng.normal(prev, true_s_rep),
        rng.normal(proto, true_s_proto),
    )
    data = ModelData({"prev": prev, "proto": proto}, _make_obj_y(y), np.array(["g"] * n, dtype=object))
    fam = TorchDistributionFamily(event_shape=(d,), min_scale=0.05)
    model = get_contract("torch_distribution", min_scale=0.05).validate(write_model(src, "mix.py"), data, fam)

    # Explicit finite-difference vs PyTorch autograd gradient check
    names = list(model.param_bounds)
    theta0 = np.array([0.4, -1.5, -0.4], dtype=np.float64)
    t_vec = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
    nll = -model.pointwise_loglik_torch({k: t_vec[i] for i, k in enumerate(names)}, data).sum()
    (grad_auto,) = torch.autograd.grad(nll, (t_vec,))
    eps = 1e-6
    grad_fd = np.zeros_like(theta0)
    for i in range(len(theta0)):
        tp, tm = theta0.copy(), theta0.copy()
        tp[i] += eps
        tm[i] -= eps
        fp = -float(np.sum(model.pointwise_loglik(dict(zip(names, tp)), data)))
        fm = -float(np.sum(model.pointwise_loglik(dict(zip(names, tm)), data)))
        grad_fd[i] = (fp - fm) / (2 * eps)
    np.testing.assert_allclose(grad_auto.detach().numpy(), grad_fd, rtol=1e-5, atol=1e-5)

    # Recovery
    fit = get_fitter("torch_mle", n_starts=3).fit(model, data, seed=0)
    assert fit.converged
    assert abs(fit.params["logit_repeat"] - true_logit) < 0.35
    assert abs(np.exp(fit.params["log_s_rep"]) - true_s_rep) < 0.04
    assert abs(np.exp(fit.params["log_s_proto"]) - true_s_proto) < 0.08


def test_torch_mle_simulate_and_refit_poisson_and_zero_params(write_model):
    pois_src = '''"""Log-linear Poisson distribution."""
import torch
import torch.distributions as D

PARAMS = {"a": (-2.0, 3.0), "b": (-2.0, 2.0)}

def predict(params, context):
    x = torch.as_tensor(context["x"], dtype=torch.float64)
    rate = torch.exp(params["a"] + params["b"] * x)
    return D.Poisson(rate)
'''
    rng = np.random.default_rng(3)
    n = 800
    x = rng.normal(size=n)
    y = rng.poisson(np.exp(1.1 - 0.5 * x))
    data = ModelData({"x": x}, y, np.array(["g"] * n, dtype=object))
    fam = TorchDistributionFamily(is_discrete=True)
    model = get_contract("torch_distribution").validate(write_model(pois_src, "pois.py"), data, fam)
    fit = get_fitter("torch_mle", n_starts=3).fit(model, data, seed=0)
    assert fit.converged
    assert abs(fit.params["a"] - 1.1) < 0.1
    assert abs(fit.params["b"] - (-0.5)) < 0.1

    # 0-parameter model
    zero_src = '''"""Fixed unit Poisson."""
import torch
import torch.distributions as D

PARAMS = {}

def predict(params, context):
    return D.Poisson(torch.full((len(context["x"]),), 2.0, dtype=torch.float64))
'''
    m0 = get_contract("torch_distribution").validate(write_model(zero_src, "zero.py"), data, fam)
    f0 = get_fitter("torch_mle").fit(m0, data, seed=0)
    assert f0.params == {} and f0.converged and np.isfinite(f0.train_loglik)
    assert f0.train_loglik == pytest.approx(float(np.sum(m0.pointwise_loglik({}, data))))


def test_torch_mle_raises_clear_import_error_when_torch_blocked(monkeypatch, write_model):
    src = '''"""Simple Normal."""
import torch
import torch.distributions as D

PARAMS = {"mu": (-2.0, 2.0)}

def predict(params, context):
    return D.Normal(params["mu"].expand(len(context["x"])), torch.ones(len(context["x"]), dtype=torch.float64))
'''
    data = ModelData({"x": np.zeros(4)}, np.zeros(4), np.array(["g"] * 4, dtype=object))
    model = get_contract("torch_distribution").validate(write_model(src, "n.py"), data, get_family("torch_distribution"))

    real_import = builtins.__import__
    saved_torch = {k: v for k, v in sys.modules.items() if k == "torch" or k.startswith("torch.")}
    for k in list(saved_torch):
        monkeypatch.delitem(sys.modules, k, raising=False)

    def block_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_torch)
    with pytest.raises(ImportError, match="torch"):
        get_fitter("torch_mle").fit(model, data, seed=0)
