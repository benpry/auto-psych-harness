"""Fitters, and the record of a scored fit.

A ``Fitter`` runs in the model worker (``worker.py``), next to the model's
code, and never sees held-out responses. It has a ``name`` and two methods:

- ``fit(model, train, *, seed) -> Fit``: fit on the visible rows (with their
  responses) and report the parameters, the in-sample log-likelihood and
  whether the optimizer converged;
- ``predict(model, params, context, n)``: the family's prediction for ``n``
  trials described by ``context`` (held-out trials come without responses).

The harness, which loads no model code, recomputes the in-sample
log-likelihood from the worker's visible predictions (it does not trust the
fitter's ``train_loglik``) and turns held-out predictions into a
``FitResult`` with ``family.log_prob`` and ``assess``.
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
from auto_psych_harness.families import nuisance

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


@dataclass(frozen=True)
class FitResult:
    """A scored fit, assembled by the harness: parameters, in-sample log-lik,
    pointwise held-out log-lik with group ids, and trust. ``score`` is the
    summed held-out log-lik."""

    params: dict[str, float]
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
    """What a fitter reports from the worker: no held-out numbers."""

    params: dict[str, float]
    train_loglik: float
    converged: bool
    note: str  # why it did not converge ("" if it did)


class Fitter(Protocol):
    name: str

    def fit(self, model: Any, train: ModelData, *, seed: int) -> Fit: ...

    def predict(self, model: Any, params: Mapping[str, float], context: Any, n: int) -> Any: ...


def _all_param_bounds(model: Any) -> Mapping[str, tuple[float, float]]:
    """Model parameter bounds plus any family nuisance parameter bounds."""
    return getattr(model, "all_param_bounds", model.param_bounds)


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


class MLEFitter:
    """Maximum likelihood by L-BFGS-B (finite-difference gradients) from
    ``n_starts`` uniform starts within the bounds; the best start wins and
    must report convergence. Optimizes both model parameters and any family
    nuisance parameters (``all_param_bounds``)."""

    name = "mle"

    def __init__(self, n_starts: int = 4, maxiter: int = 500) -> None:
        self.n_starts = n_starts
        self.maxiter = maxiter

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
    parameters and any family nuisance parameters."""

    name = "jax_mle"

    def __init__(self, n_starts: int = 4, maxiter: int = 500) -> None:
        self.n_starts = n_starts
        self.maxiter = maxiter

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
    ``target_accept_prob = 0.95`` using a derived seed. Posterior draws are
    cached on the fitter during ``fit()`` so ``predict()`` returns the
    posterior-mean predictive distribution; calling ``predict()`` with explicit
    point parameters and no cached draws falls back to evaluating at ``params``.
    """

    name = "numpyro_nuts"

    def __init__(
        self,
        num_warmup: int = 500,
        num_samples: int = 500,
        num_chains: int = 4,
        target_accept_prob: float = 0.85,
        max_predict_draws: int = 200,
    ) -> None:
        self.num_warmup = num_warmup
        self.num_samples = num_samples
        self.num_chains = num_chains
        self.target_accept_prob = target_accept_prob
        self.max_predict_draws = max_predict_draws
        self._posterior_draws: dict[str, np.ndarray] | None = None
        self._posterior_means: dict[str, float] | None = None
        self._fitted_model: Any = None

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
            self._posterior_draws = None
            self._posterior_means = {}
            self._fitted_model = model
            return Fit({}, float(np.sum(model.pointwise_loglik({}, train))), True, "")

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

        self._posterior_draws = {k: np.asarray(v, dtype=float).reshape(-1) for k, v in samples.items()}
        self._posterior_means = {k: float(np.mean(v)) for k, v in self._posterior_draws.items()}
        self._fitted_model = model

        jax, _ = _require_jax(self.name)
        sizes = model.family.prediction_sizes(train.context, len(train))
        with jax.enable_x64():
            train_pred = self.predict(model, self._posterior_means, train.context, len(train))
        train_ll = float(np.sum(model.family.log_prob(
            train.y, train_pred, sizes, nuisance(model.family, self._posterior_means)
        )))
        return Fit(dict(self._posterior_means), train_ll, not problems, "; ".join(problems))

    def _matches_cached_means(self, params: Mapping[str, float]) -> bool:
        if self._posterior_means is None or set(params) != set(self._posterior_means):
            return False
        return all(
            np.isclose(float(params[k]), self._posterior_means[k], rtol=1e-9, atol=1e-12)
            for k in self._posterior_means
        )

    def predict(self, model: Any, params: Mapping[str, float], context: Any, n: int) -> Any:
        if (
            self._posterior_draws is None
            or model is not self._fitted_model
            or not self._matches_cached_means(params)
        ):
            return model.predict(params, context, n)
        if n == 0:
            return model.predict(params, context, 0)
        n_total = len(next(iter(self._posterior_draws.values())))
        n_use = min(self.max_predict_draws, n_total)
        indices = np.linspace(0, n_total - 1, n_use).astype(int)
        preds = [
            model.predict({k: float(v[i]) for k, v in self._posterior_draws.items()}, context, n)
            for i in indices
        ]
        return np.mean(preds, axis=0)


def assess(train_loglik: float, converged: bool, note: str,
           heldout_pointwise: np.ndarray) -> tuple[bool, str, str]:
    """Whether a fit can be trusted, a reason that may be shown to agents, and
    a detail for the harness only: it converged and every log-likelihood is
    finite and (the families being discrete) at most 0. The reason never
    describes held-out rows (how many are non-finite would reveal responses)."""
    if not np.isfinite(train_loglik):
        reason = "the in-sample log-likelihood is not finite at any start"
        return False, reason, reason
    if not np.all(np.isfinite(heldout_pointwise)):
        return (False, "the held-out log-likelihood is not finite",
                f"{int(np.sum(~np.isfinite(heldout_pointwise)))} held-out log-likelihoods are not finite")
    if np.any(heldout_pointwise > 1e-9):
        return (False, "a held-out log-probability is above 0, which is impossible",
                f"{int(np.sum(heldout_pointwise > 1e-9))} held-out log-probabilities are above 0")
    if not converged:
        return False, note, note
    return True, "", ""


FITTERS = {
    "mle": MLEFitter,
    "jax_mle": JaxMLEFitter,
    "numpyro_nuts": NumPyroNUTSFitter,
}


def get_fitter(name: str, **options: Any) -> Fitter:
    if name not in FITTERS:
        raise KeyError(f"no fitter named {name!r}; known: {sorted(FITTERS)}")
    return FITTERS[name](**options)
