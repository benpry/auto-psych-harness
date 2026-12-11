"""Fitters, and the record of a scored fit.

A ``Fitter`` runs in the model worker (``worker.py``), next to the model's
code, and never sees held-out responses. It has a ``name``, a fixed number
of ``predictive_draws`` S (1 for maximum likelihood), and two methods:

- ``fit(model, train, *, seed) -> Fit``: fit on the visible rows (with their
  responses) and report the parameters, the in-sample log-likelihood,
  whether it converged, and S draws of the parameters (``Fit.draws``; none
  means one draw at ``params``);
- ``predict(model, params, context, n)``: the family's prediction for ``n``
  trials described by ``context``, at one parameter setting (held-out trials
  come without responses).

The worker predicts once per draw. The harness, which loads no model code,
recomputes the in-sample log-likelihood from the worker's visible
predictions (it does not trust the fitter's ``train_loglik``) and scores
each held-out trial by its log posterior predictive over the draws
(``families.log_posterior_predictive``), then judges trust with ``assess``.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, rankdata

from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import ContractViolation, ModelFailure

# The objective at a point where the log-likelihood is not finite.
NON_FINITE_PENALTY = 1e10

# MCMC convergence thresholds (matching auto-psych/src/models/mcmc_defaults.py).
MCMC_MAX_R_HAT = 1.05
MCMC_MIN_BULK_ESS = 100.0
MCMC_MAX_DIVERGENCE_FRACTION = 0.001
MCMC_ESCALATED_TARGET_ACCEPT = 0.95
MCMC_NEAR_MISS_MAX_R_HAT = 1.2
MCMC_NEAR_MISS_MIN_BULK_ESS = 20.0
MCMC_NEAR_MISS_MAX_DIVERGENCE_FRACTION = 0.02
DEFAULT_PREDICTIVE_DRAWS = 200  # posterior draws at which a NUTS fit predicts


@dataclass(frozen=True)
class FitResult:
    """A scored fit, assembled by the harness: parameters, their draws (the
    ones the held-out scores used, which the lockbox reuses), in-sample
    log-lik, pointwise held-out log posterior predictive with group ids, and
    trust. ``score`` is the summed held-out log-lik."""

    params: dict[str, float]
    draws: dict[str, list[float]]
    train_loglik: float
    heldout_pointwise: np.ndarray
    heldout_groups: np.ndarray
    converged: bool
    trusted: bool
    reason: str
    wall_time_s: float
    fitter: str

    @property
    def score(self) -> float:
        return float(np.sum(self.heldout_pointwise))

    @property
    def n_params(self) -> int:
        return len(self.params)

    def to_record(self) -> dict:
        return {
            "params": self.params,
            "draws": self.draws,
            "train_loglik": self.train_loglik,
            "heldout_score": self.score,
            "heldout_pointwise": [float(v) for v in self.heldout_pointwise],
            "heldout_groups": [str(g) for g in self.heldout_groups],
            "converged": self.converged,
            "trusted": self.trusted,
            "reason": self.reason,
            "wall_time_s": self.wall_time_s,
            "fitter": self.fitter,
        }

    @classmethod
    def from_record(cls, record: dict) -> "FitResult":
        return cls(
            params={k: float(v) for k, v in record["params"].items()},
            draws={k: [float(x) for x in v] for k, v in record["draws"].items()},
            train_loglik=float(record["train_loglik"]),
            heldout_pointwise=np.asarray(record["heldout_pointwise"], dtype=float),
            heldout_groups=np.asarray(record["heldout_groups"], dtype=object),
            converged=bool(record["converged"]),
            trusted=bool(record["trusted"]),
            reason=str(record["reason"]),
            wall_time_s=float(record["wall_time_s"]),
            fitter=str(record["fitter"]),
        )


@dataclass(frozen=True)
class Fit:
    """What a fitter reports from the worker: no held-out numbers. ``draws``
    holds each parameter's values at the fitter's ``predictive_draws``
    draws; ``None`` means a single draw at ``params``."""

    params: dict[str, float]
    train_loglik: float
    converged: bool
    note: str  # why it did not converge ("" if it did)
    draws: dict[str, list[float]] | None = None


class Fitter(Protocol):
    name: str
    predictive_draws: int

    def fit(self, model: Any, train: ModelData, *, seed: int) -> Fit: ...

    def predict(self, model: Any, params: Mapping[str, float], context: Any, n: int) -> Any: ...


def _all_param_bounds(model: Any) -> Mapping[str, tuple[float, float]]:
    """Model parameter bounds plus any family nuisance parameter bounds."""
    return getattr(model, "all_param_bounds", model.param_bounds)


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return value


def _open_unit_prob(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (0.0 < value < 1.0)
    ):
        raise ValueError(f"{name} must be a finite number strictly between 0 and 1; got {value!r}")
    return float(value)


def _require_jax(fitter_name: str):
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        raise ImportError(
            f"{fitter_name} requires the optional 'jax' extra (jax, numpyro); "
            f"install with `uv sync --extra jax` or `pip install 'auto-psych-harness[jax]'`"
        ) from None
    return jax, jnp


def _require_numpyro(fitter_name: str):
    jax, jnp = _require_jax(fitter_name)
    try:
        import numpyro
        import numpyro.distributions as dist
        from numpyro.infer import MCMC, NUTS
    except ImportError:
        raise ImportError(
            f"{fitter_name} requires the optional 'jax' extra (jax, numpyro); "
            f"install with `uv sync --extra jax` or `pip install 'auto-psych-harness[jax]'`"
        ) from None
    return jax, jnp, numpyro, dist, MCMC, NUTS


def _require_torch(fitter_name: str):
    try:
        import torch
    except ImportError:
        raise ImportError(
            f"{fitter_name} requires the optional 'torch' extra (torch>=2.2); "
            f"install with `uv sync --extra torch` or `pip install 'auto-psych-harness[torch]'`"
        ) from None
    return torch


class MLEFitter:
    """Maximum likelihood by L-BFGS-B (finite-difference gradients) from
    ``n_starts`` uniform starts within the bounds; the best start wins and
    must report convergence. Optimizes both model parameters and any family
    nuisance parameters (``all_param_bounds``). One draw: the estimate."""

    name = "mle"
    predictive_draws = 1

    def __init__(self, n_starts: int = 4, maxiter: int = 500) -> None:
        self.n_starts = _positive_int("n_starts", n_starts)
        self.maxiter = _positive_int("maxiter", maxiter)

    def fit(self, model: Any, train: ModelData, *, seed: int) -> Fit:
        param_bounds = _all_param_bounds(model)
        names = list(param_bounds)
        bounds = [param_bounds[n] for n in names]

        def negloglik(theta: np.ndarray) -> float:
            ll = float(np.sum(model.pointwise_loglik(dict(zip(names, map(float, theta))), train)))
            return -ll if np.isfinite(ll) else NON_FINITE_PENALTY

        if not names:
            return Fit({}, float(np.sum(model.pointwise_loglik({}, train))), True, "")
        rng = np.random.default_rng(seed)
        results = [
            minimize(negloglik, x0=[rng.uniform(lo, hi) for lo, hi in bounds], method="L-BFGS-B",
                     bounds=bounds, options={"maxiter": self.maxiter})
            for _ in range(self.n_starts)
        ]
        best = min(results, key=lambda r: r.fun)
        params = dict(zip(names, map(float, best.x)))
        note = "" if best.success else f"the optimizer did not converge: {best.message}"
        return Fit(params, float(np.sum(model.pointwise_loglik(params, train))), bool(best.success), note)

    def predict(self, model: Any, params: Mapping[str, float], context: Any, n: int) -> Any:
        return model.predict(params, context, n)


class JaxMLEFitter:
    """Maximum likelihood by L-BFGS-B with exact JAX automatic differentiation
    (``jax.value_and_grad`` compiled with ``jax.jit`` under float64) from
    ``n_starts`` uniform starts within the bounds. Optimizes both model
    parameters and any family nuisance parameters. One draw: the estimate.
    ``predict`` runs under float64 too, so a ``jax.numpy`` model's predictions
    are float64 wherever the worker makes them."""

    name = "jax_mle"
    predictive_draws = 1

    def __init__(self, n_starts: int = 4, maxiter: int = 500) -> None:
        self.n_starts = _positive_int("n_starts", n_starts)
        self.maxiter = _positive_int("maxiter", maxiter)

    def fit(self, model: Any, train: ModelData, *, seed: int) -> Fit:
        jax, jnp = _require_jax(self.name)
        param_bounds = _all_param_bounds(model)
        names = list(param_bounds)
        bounds = [param_bounds[n] for n in names]

        if not names:
            return Fit({}, float(np.sum(model.pointwise_loglik({}, train))), True, "")

        with jax.enable_x64():
            def negloglik_jax(theta):
                params = {name: theta[i] for i, name in enumerate(names)}
                return -jnp.sum(model.pointwise_loglik_jax(params, train))

            val_and_grad = jax.jit(jax.value_and_grad(negloglik_jax))

            def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
                val, grad = val_and_grad(jnp.asarray(theta, dtype=jnp.float64))
                val_f = float(val)
                grad_arr = np.asarray(grad, dtype=np.float64)
                if not np.isfinite(val_f) or not np.all(np.isfinite(grad_arr)):
                    return NON_FINITE_PENALTY, np.zeros(len(names), dtype=np.float64)
                return val_f, grad_arr

            rng = np.random.default_rng(seed)
            results = [
                minimize(objective, x0=[rng.uniform(lo, hi) for lo, hi in bounds], jac=True, method="L-BFGS-B",
                         bounds=bounds, options={"maxiter": self.maxiter})
                for _ in range(self.n_starts)
            ]
            best = min(results, key=lambda r: r.fun)
            params = dict(zip(names, map(float, best.x)))
            train_ll = float(np.sum(model.pointwise_loglik(params, train)))

        note = "" if best.success else f"the optimizer did not converge: {best.message}"
        return Fit(params, train_ll, bool(best.success), note)

    def predict(self, model: Any, params: Mapping[str, float], context: Any, n: int) -> Any:
        jax, _ = _require_jax(self.name)
        with jax.enable_x64():  # a jax.numpy model would otherwise predict in float32
            return model.predict(params, context, n)


class TorchMLEFitter:
    """Maximum likelihood by L-BFGS-B with exact PyTorch float64 autograd
    gradients through ``-model.pointwise_loglik_torch(params, train).sum()``
    across ``n_starts`` uniform starts within ``all_param_bounds``. One draw:
    the estimate."""

    name = "torch_mle"
    predictive_draws = 1

    def __init__(self, n_starts: int = 4, maxiter: int = 500) -> None:
        self.n_starts = _positive_int("n_starts", n_starts)
        self.maxiter = _positive_int("maxiter", maxiter)

    def fit(self, model: Any, train: ModelData, *, seed: int) -> Fit:
        torch = _require_torch(self.name)
        param_bounds = _all_param_bounds(model)
        names = list(param_bounds)
        bounds = [param_bounds[n] for n in names]

        if not names:
            return Fit({}, float(np.sum(model.pointwise_loglik({}, train))), True, "")

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            t_vec = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
            params = {name: t_vec[i] for i, name in enumerate(names)}
            try:
                nll = -model.pointwise_loglik_torch(params, train).sum()
            except ContractViolation:
                return NON_FINITE_PENALTY, np.zeros(len(names), dtype=np.float64)
            val_f = float(nll.detach().cpu().item())
            if not math.isfinite(val_f):
                return NON_FINITE_PENALTY, np.zeros(len(names), dtype=np.float64)
            if nll.requires_grad:
                try:
                    (grad,) = torch.autograd.grad(nll, (t_vec,), allow_unused=True)
                except (ValueError, RuntimeError):
                    return NON_FINITE_PENALTY, np.zeros(len(names), dtype=np.float64)
                grad_arr = (
                    np.zeros(len(names), dtype=np.float64)
                    if grad is None
                    else np.asarray(grad.detach().cpu().numpy(), dtype=np.float64).copy()
                )
            else:
                grad_arr = np.zeros(len(names), dtype=np.float64)
            if not np.all(np.isfinite(grad_arr)):
                return NON_FINITE_PENALTY, np.zeros(len(names), dtype=np.float64)
            return val_f, grad_arr

        rng = np.random.default_rng(seed)
        results = [
            minimize(
                objective,
                x0=[rng.uniform(lo, hi) for lo, hi in bounds],
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": self.maxiter},
            )
            for _ in range(self.n_starts)
        ]
        best = min(results, key=lambda r: r.fun)
        params = dict(zip(names, map(float, best.x)))
        train_ll = float(np.sum(model.pointwise_loglik(params, train)))
        note = "" if best.success else f"the optimizer did not converge: {best.message}"
        return Fit(params, train_ll, bool(best.success), note)

    def predict(self, model: Any, params: Mapping[str, float], context: Any, n: int) -> Any:
        return model.predict(params, context, n)


@dataclass(frozen=True)
class MCMCConvergenceDiagnostics:
    """Summary diagnostics of an MCMC run over its free parameters."""

    n_params: int
    n_draws: int
    n_divergent: int | None
    max_r_hat: float
    min_bulk_ess: float

    @property
    def divergent_fraction(self) -> float:
        if self.n_divergent is None or self.n_draws <= 0:
            return float("nan")
        return self.n_divergent / self.n_draws


def _rank_normalize(x: np.ndarray) -> np.ndarray:
    """Blom rank-normalization (Vehtari et al. 2021) for bulk ESS and rank split R-hat."""
    ranks = rankdata(x.ravel(), method="average").reshape(x.shape)
    return norm.ppf((ranks - 0.375) / (x.size + 0.25))


def mcmc_diagnostics(
    samples_by_chain: Mapping[str, np.ndarray],
    diverging: np.ndarray | None,
) -> MCMCConvergenceDiagnostics:
    """Compute divergences, rank-normalized split R-hat and bulk ESS per parameter."""
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

    if not samples_by_chain:
        n_draws = int(np.asarray(diverging).size) if diverging is not None else 0
        n_div = int(np.sum(diverging)) if diverging is not None else None
        return MCMCConvergenceDiagnostics(0, n_draws, n_div, 1.0, float("inf"))

    first = np.asarray(next(iter(samples_by_chain.values())), dtype=float)
    n_chains, n_samples = first.shape[0], first.shape[1]
    n_draws = n_chains * n_samples
    n_div = int(np.sum(diverging)) if diverging is not None else None

    r_hats: list[float] = []
    esses: list[float] = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for raw in samples_by_chain.values():
            arr = np.asarray(raw, dtype=float)
            z = _rank_normalize(arr)
            if arr.shape[0] < 2 or arr.shape[1] < 4:
                r_hats.append(float("nan"))
            else:
                z_folded = _rank_normalize(np.abs(arr - np.median(arr)))
                rh_bulk = float(split_gelman_rubin(z))
                rh_fold = float(split_gelman_rubin(z_folded))
                r_hats.append(float("nan") if (math.isnan(rh_bulk) or math.isnan(rh_fold)) else max(rh_bulk, rh_fold))
            if arr.shape[1] < 2:
                esses.append(float("nan"))
            else:
                esses.append(float(effective_sample_size(z)))

    max_r_hat = float("nan") if any(math.isnan(v) for v in r_hats) else max(r_hats)
    min_bulk_ess = float("nan") if any(math.isnan(v) for v in esses) else min(esses)
    return MCMCConvergenceDiagnostics(len(samples_by_chain), n_draws, n_div, max_r_hat, min_bulk_ess)


def mcmc_convergence_problems(diag: MCMCConvergenceDiagnostics) -> list[str]:
    """Why an MCMC fit failed the convergence gate, one entry per problem; empty when converged."""
    problems: list[str] = []
    if diag.n_divergent is None:
        problems.append("the trace records no divergence statistic, so sampling could not be checked")
    elif diag.n_divergent > MCMC_MAX_DIVERGENCE_FRACTION * diag.n_draws:
        problems.append(f"{diag.n_divergent} divergent transitions of {diag.n_draws}")
    if diag.n_params > 0:
        if math.isnan(diag.max_r_hat):
            problems.append("R-hat is undefined (a single chain?)")
        elif diag.max_r_hat > MCMC_MAX_R_HAT:
            problems.append(f"max R-hat {diag.max_r_hat:.3f} > {MCMC_MAX_R_HAT}")
        if not (diag.min_bulk_ess >= MCMC_MIN_BULK_ESS):
            problems.append(f"min bulk ESS {diag.min_bulk_ess:.0f} < {MCMC_MIN_BULK_ESS:.0f}")
    return problems


def is_mcmc_near_miss(diag: MCMCConvergenceDiagnostics) -> bool:
    """Whether an unconverged fit is close enough that one refit at ``MCMC_ESCALATED_TARGET_ACCEPT``
    (0.95) can plausibly fix it (thresholds match ``auto-psych/src/models/mcmc_defaults.py``)."""
    return (
        diag.n_divergent is not None
        and diag.divergent_fraction <= MCMC_NEAR_MISS_MAX_DIVERGENCE_FRACTION
        and not math.isnan(diag.max_r_hat)
        and diag.max_r_hat <= MCMC_NEAR_MISS_MAX_R_HAT
        and not math.isnan(diag.min_bulk_ess)
        and diag.min_bulk_ess >= MCMC_NEAR_MISS_MIN_BULK_ESS
    )


def _refit_seed(seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:refit".encode()).digest()[:4], "little")


class NumPyroNUTSFitter:
    """Bayesian inference by NumPyro NUTS with uniform priors over ``all_param_bounds``.

    Enforces the convergence gate (``R-hat <= 1.05``, ``bulk ESS >= 100``,
    ``divergences <= 0.1%``) with one automatic near-miss refit at
    ``target_accept_prob = 0.95`` using a derived seed. ``Fit.params`` are
    posterior means; ``Fit.draws`` are ``predictive_draws`` posterior samples
    thinned evenly across all chains (default ``DEFAULT_PREDICTIVE_DRAWS`` or
    ``num_samples * num_chains`` if fewer; never more than that),
    at which the worker predicts. ``predict`` evaluates at the parameters it
    is given, under float64 (``jax.enable_x64``), so a ``jax.numpy`` model's
    predictions are not rounded to float32.
    """

    name = "numpyro_nuts"

    def __init__(
        self,
        num_warmup: int = 500,
        num_samples: int = 500,
        num_chains: int = 4,
        target_accept_prob: float = 0.85,
        predictive_draws: int | None = None,
    ) -> None:
        num_warmup = _positive_int("num_warmup", num_warmup)
        num_samples = _positive_int("num_samples", num_samples)
        num_chains = _positive_int("num_chains", num_chains)
        target_accept_prob = _open_unit_prob("target_accept_prob", target_accept_prob)
        max_draws = num_samples * num_chains
        if predictive_draws is None:
            predictive_draws = min(DEFAULT_PREDICTIVE_DRAWS, max_draws)
        else:
            predictive_draws = _positive_int("predictive_draws", predictive_draws)
        if predictive_draws > max_draws:
            raise ValueError(f"predictive_draws must be between 1 and num_samples * num_chains "
                             f"({max_draws}); got {predictive_draws}")
        self.num_warmup = num_warmup
        self.num_samples = num_samples
        self.num_chains = num_chains
        self.target_accept_prob = target_accept_prob
        self.predictive_draws = predictive_draws

    def _run_nuts(
        self,
        model: Any,
        train: ModelData,
        *,
        seed: int,
        target_accept_prob: float,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        jax, jnp, numpyro, dist, MCMC, NUTS = _require_numpyro(self.name)
        param_bounds = _all_param_bounds(model)

        with jax.enable_x64():
            def numpyro_model():
                sampled = {
                    name: numpyro.sample(name, dist.Uniform(float(lo), float(hi)))
                    for name, (lo, hi) in param_bounds.items()
                }
                numpyro.factor("obs", jnp.sum(model.pointwise_loglik_jax(sampled, train)))

            kernel = NUTS(numpyro_model, target_accept_prob=target_accept_prob)
            mcmc = MCMC(
                kernel,
                num_warmup=self.num_warmup,
                num_samples=self.num_samples,
                num_chains=self.num_chains,
                chain_method="vectorized",
                progress_bar=False,
            )
            mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging",))
            samples = {k: np.asarray(v, dtype=float) for k, v in mcmc.get_samples(group_by_chain=True).items()}
            diverging = np.asarray(mcmc.get_extra_fields(group_by_chain=True)["diverging"], dtype=bool)
        return samples, diverging

    def fit(self, model: Any, train: ModelData, *, seed: int) -> Fit:
        param_bounds = _all_param_bounds(model)
        if not param_bounds:
            return Fit({}, float(np.sum(model.pointwise_loglik({}, train))), True, "", draws={})

        samples, diverging = self._run_nuts(model, train, seed=seed, target_accept_prob=self.target_accept_prob)
        diag = mcmc_diagnostics(samples, diverging)
        problems = mcmc_convergence_problems(diag)

        if (
            problems
            and self.num_chains >= 2
            and self.target_accept_prob < MCMC_ESCALATED_TARGET_ACCEPT
            and is_mcmc_near_miss(diag)
        ):
            samples, diverging = self._run_nuts(
                model, train, seed=_refit_seed(seed), target_accept_prob=MCMC_ESCALATED_TARGET_ACCEPT
            )
            diag = mcmc_diagnostics(samples, diverging)
            problems = mcmc_convergence_problems(diag)

        flat = {k: np.asarray(v, dtype=float).reshape(-1) for k, v in samples.items()}
        means = {k: float(np.mean(v)) for k, v in flat.items()}
        keep = np.linspace(0, len(next(iter(flat.values()))) - 1, self.predictive_draws).astype(int)
        jax, _ = _require_jax(self.name)
        with jax.enable_x64():
            train_ll = float(np.sum(model.pointwise_loglik(means, train)))
        return Fit(means, train_ll, not problems, "; ".join(problems),
                   draws={k: [float(x) for x in v[keep]] for k, v in flat.items()})

    def predict(self, model: Any, params: Mapping[str, float], context: Any, n: int) -> Any:
        jax, _ = _require_jax(self.name)
        with jax.enable_x64():  # a jax.numpy model would otherwise predict in float32
            return model.predict(params, context, n)


def assess(train_loglik: float, converged: bool, note: str,
           heldout_pointwise: np.ndarray, *, is_discrete: bool = True) -> tuple[bool, str, str]:
    """Whether a fit can be trusted, a reason that may be shown to agents, and
    a detail for the harness only: it converged and every log-likelihood is
    finite (and at most 0 when ``is_discrete=True``; continuous log-densities
    may be positive). The reason never describes held-out rows (how many are
    non-finite would reveal responses)."""
    if not np.isfinite(train_loglik):
        reason = "the in-sample log-likelihood is not finite at any start"
        return False, reason, reason
    if not np.all(np.isfinite(heldout_pointwise)):
        return (False, "the held-out log-likelihood is not finite",
                f"{int(np.sum(~np.isfinite(heldout_pointwise)))} held-out log-likelihoods are not finite")
    if is_discrete and np.any(heldout_pointwise > 1e-9):
        return (False, "a held-out log-probability is above 0, which is impossible",
                f"{int(np.sum(heldout_pointwise > 1e-9))} held-out log-probabilities are above 0")
    if not converged:
        return False, note, note
    return True, "", ""


# The most combinations of integer-parameter levels `jax_mle_screened` enumerates (think-aloud's
# int seeds have 4); a wider grid is the model's failure, refused when the model loads.
MAX_INT_COMBINATIONS = 64


def int_combinations(bounds, types) -> int:
    """How many combinations of integer levels the bounds of the ``"int"`` parameters span."""
    return math.prod(int(round(hi)) - int(round(lo)) + 1 for (lo, hi), t in zip(bounds, types) if t == "int")


def check_int_grid(bounds, types) -> None:
    """Raise ``ContractViolation`` if the integer grid exceeds ``MAX_INT_COMBINATIONS``."""
    n = int_combinations(bounds, types)
    if n > MAX_INT_COMBINATIONS:
        raise ContractViolation(
            f"the integer parameters span {n} combinations of levels, and the fit is repeated for each; "
            f"at most {MAX_INT_COMBINATIONS} are allowed: narrow their bounds or make one a float")


class _Coordinates:
    """Float parameters mapped to [0, 1] across their bounds: linearly, or by log where
    ``spacing`` says ``"log"`` (``None``: log where a parameter is positive and its bounds span a
    factor of 10 or more). Only the search moves this way; the model gets the value."""

    def __init__(self, bounds, spacing=None):
        lo, hi = np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float)
        default = (lo > 0) & (hi >= 10 * np.where(lo > 0, lo, 1.0))
        spacing = spacing or [None] * len(bounds)
        self.log = np.array([d if s is None else s == "log" for d, s in zip(default, spacing)], dtype=bool)
        if (self.log & (lo <= 0)).any():
            raise ValueError(f"log spacing needs a positive lower bound; bounds {bounds}, spacing {spacing}")
        self.lo = np.where(self.log, np.log(np.where(self.log, lo, 1.0)), lo)
        self.width = np.where(self.log, np.log(np.where(self.log, hi, 1.0)), hi) - self.lo

    def to_x(self, u):
        z = self.lo + np.asarray(u) * self.width
        return np.where(self.log, np.exp(z), z)

    def jacobian(self, u):
        """dx/du, per coordinate."""
        return self.width * np.where(self.log, self.to_x(u), 1.0)


class ScreenedJaxMLEFitter:
    """Think-aloud's maximum likelihood (``disco_loop/fitting.py`` at commit 62c68ec9b, run with
    one worker): exact JAX gradients, every combination of integer parameters enumerated, and per
    combination ``min(max_starts, starts_per_dim * n_float)`` uniform starts in normalized
    coordinates (log spacing per ``model.search_spacing``) that each take ``screen_iters``
    L-BFGS-B iterations on a screen of whole groups (``screen_share`` of them, drawn by the
    seed from the groups in sorted order), the ``polished`` best then run to convergence on all
    the data. The objective is the negative mean log-likelihood per step. If every start of a
    model with two or more float parameters ends in the same corner of the box, the fit fails, as
    does one whose integer grid exceeds ``MAX_INT_COMBINATIONS`` (64). Deterministic: the same
    seed and data give the same fit. One draw: the estimate. Converged: the winning polish's L-BFGS-B reported success.

    The model provides ``param_names``, ``param_bounds`` (a list), ``param_types``,
    ``search_spacing``, ``canonicalize(values)`` and ``objective(train, groups=None)``, whose
    ``value_and_grad(params)`` gives the summed log-likelihood and its gradient,
    ``per_trace(params)`` the log-likelihood per trace and ``n_steps`` the steps it averages over
    (the ``sequential_step`` contract's models)."""

    name = "jax_mle_screened"
    predictive_draws = 1

    def __init__(self, starts_per_dim: int = 8, max_starts: int = 32, screen_iters: int = 15,
                 screen_share: float = 0.15, polished: int = 3) -> None:
        self.starts_per_dim = _positive_int("starts_per_dim", starts_per_dim)
        self.max_starts = _positive_int("max_starts", max_starts)
        self.screen_iters = _positive_int("screen_iters", screen_iters)
        self.polished = _positive_int("polished", polished)
        if not (isinstance(screen_share, (int, float)) and 0 < float(screen_share) <= 1):
            raise ValueError(f"screen_share must lie in (0, 1]; got {screen_share!r}")
        self.screen_share = float(screen_share)

    def screen_groups(self, groups, seed: int) -> list:
        """The screen: ``screen_share`` of the groups (at least one), drawn by ``seed``."""
        ordered = sorted(set(np.asarray(groups).tolist()))
        order = np.random.default_rng(seed).permutation(len(ordered))
        return [ordered[i] for i in order[:max(1, math.ceil(self.screen_share * len(ordered)))]]

    def fit(self, model: Any, train: ModelData, *, seed: int) -> Fit:
        import itertools

        _require_jax(self.name)
        bounds, types = list(model.param_bounds), list(model.param_types)
        check_int_grid(bounds, types)
        full = model.objective(train)
        screen = model.objective(train, groups=self.screen_groups(train.groups, seed))

        def value_and_gradient(objective, x, dims):
            value, grad = objective.value_and_grad(model.canonicalize([float(v) for v in np.atleast_1d(x)]))
            return -value / objective.n_steps, -np.asarray(grad, float)[list(dims)] / objective.n_steps

        int_dims = [i for i, t in enumerate(types) if t == "int"]
        cont_dims = [i for i, t in enumerate(types) if t == "float"]
        combos = list(itertools.product(*[range(int(round(bounds[i][0])), int(round(bounds[i][1])) + 1)
                                          for i in int_dims]))

        def assemble(combo, cont) -> list[float]:
            x = np.zeros(len(bounds))
            x[int_dims], x[cont_dims] = combo, cont
            return x.tolist()

        coords = _Coordinates([bounds[i] for i in cont_dims], model.search_spacing)
        unit = [(0.0, 1.0)] * len(cont_dims)
        rng = np.random.default_rng(seed)
        candidates = []   # (value, x, success, message)
        for combo in combos:
            if not cont_dims:
                x = assemble(combo, [])
                candidates.append((value_and_gradient(full, x, [])[0], x, True, ""))
                continue

            def on(objective):
                def f(w):
                    value, grad = value_and_gradient(objective, assemble(combo, coords.to_x(w)), cont_dims)
                    return value, grad * coords.jacobian(w)
                return f

            n_starts = min(self.max_starts, self.starts_per_dim * len(cont_dims))
            screened = [minimize(on(screen), u, jac=True, method="L-BFGS-B", bounds=unit,
                                 options={"maxiter": self.screen_iters})
                        for u in rng.uniform(size=(n_starts, len(cont_dims)))]
            ends = np.array([r.x for r in screened])
            if len(cont_dims) > 1 and np.ptp(ends, axis=0).max() < 1e-9 and \
                    np.minimum(ends[0], 1 - ends[0]).max() < 1e-9:
                corner = dict(zip([model.param_names[i] for i in cont_dims], coords.to_x(ends[0]).tolist()))
                raise ModelFailure(
                    f"the fit's screen threw every start to the same corner of the parameter box ({corner}): a "
                    "gradient that steep is a wall in the likelihood at a bound, not an optimum. Reparametrize the "
                    "parameter that approaches a limit, e.g. fit its distance from the limit on a log scale")
            for start in sorted(screened, key=lambda r: r.fun)[:self.polished]:
                result = minimize(on(full), start.x, jac=True, method="L-BFGS-B", bounds=unit)
                candidates.append((result.fun, assemble(combo, coords.to_x(result.x)), bool(result.success),
                                   str(result.message)))
        _, x, success, message = min(candidates, key=lambda c: c[0])
        best = model.canonicalize(x)
        train_ll = math.fsum(full.per_trace(best).tolist())
        note = "" if success else f"the optimizer did not converge: {message}"
        return Fit(dict(zip(model.param_names, best)), train_ll, success, note)

    def predict(self, model: Any, params: Mapping[str, float], context: Any, n: int) -> Any:
        return model.predict(params, context, n)


FITTERS = {
    "mle": MLEFitter,
    "jax_mle": JaxMLEFitter,
    "jax_mle_screened": ScreenedJaxMLEFitter,
    "numpyro_nuts": NumPyroNUTSFitter,
    "torch_mle": TorchMLEFitter,
}


def get_fitter(name: str, **options: Any) -> Fitter:
    if name not in FITTERS:
        raise KeyError(f"no fitter named {name!r}; known: {sorted(FITTERS)}")
    return FITTERS[name](**options)
