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

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import numpy as np
from scipy.optimize import minimize

from auto_psych_harness.data import ModelData

# The objective at a point where the log-likelihood is not finite.
NON_FINITE_PENALTY = 1e10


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


class MLEFitter:
    """Maximum likelihood by L-BFGS-B (finite-difference gradients) from
    ``n_starts`` uniform starts within the bounds; the best start wins and
    must report convergence. Fits models with ``param_bounds``,
    ``pointwise_loglik(params, data)`` and ``predict(params, context, n)``
    (the ``predictive`` contract)."""

    name = "mle"

    def __init__(self, n_starts: int = 4, maxiter: int = 500) -> None:
        self.n_starts = n_starts
        self.maxiter = maxiter

    def fit(self, model: Any, train: ModelData, *, seed: int) -> Fit:
        names = list(model.param_bounds)
        bounds = [model.param_bounds[n] for n in names]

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


FITTERS = {"mle": MLEFitter}


def get_fitter(name: str, **options: Any) -> Fitter:
    if name not in FITTERS:
        raise KeyError(f"no fitter named {name!r}; known: {sorted(FITTERS)}")
    return FITTERS[name](**options)
