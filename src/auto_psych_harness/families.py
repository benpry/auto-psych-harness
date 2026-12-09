"""Response families: how a model's prediction becomes a likelihood.

Under the ``predictive`` contract the agent writes the prediction and the
family owns the likelihood. A family

- ``check_prediction(prediction, n)`` validates a model's prediction for
  ``n`` trials and returns it in canonical form, or raises
  ``ContractViolation`` with a reason an agent can act on;
- ``log_prob(y, prediction)`` gives the pointwise log-likelihood (length n);
- ``sample(prediction, rng)`` draws responses (for simulation).

Families are found by name (``get_family``); a task names its family.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from auto_psych_harness.errors import ContractViolation


class ResponseFamily(Protocol):
    name: str

    def check_prediction(self, prediction: Any, n: int) -> Any: ...

    def log_prob(self, y: np.ndarray, prediction: Any) -> np.ndarray: ...

    def sample(self, prediction: Any, rng: np.random.Generator) -> np.ndarray: ...


class Bernoulli:
    """A binary response; the prediction is P(y = 1) for each trial."""

    name = "bernoulli"

    def check_prediction(self, prediction: Any, n: int) -> np.ndarray:
        try:
            p = np.asarray(prediction, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ContractViolation(
                f"the prediction must be an array of numbers (P(y = 1) per trial); {exc}"
            ) from None
        if p.shape != (n,):
            raise ContractViolation(
                f"the prediction must be a 1-D array of length {n} (one P(y = 1) per trial); "
                f"got shape {p.shape}"
            )
        if not np.all(np.isfinite(p)):
            raise ContractViolation(f"the prediction has {int(np.sum(~np.isfinite(p)))} values that are not finite")
        if np.any((p < 0) | (p > 1)):
            raise ContractViolation(
                f"the prediction must lie in [0, 1]; got values from {p.min():.4g} to {p.max():.4g}"
            )
        return p

    def log_prob(self, y: np.ndarray, prediction: np.ndarray) -> np.ndarray:
        y = np.asarray(y)
        with np.errstate(divide="ignore"):
            return np.where(y == 1, np.log(prediction), np.log1p(-prediction))

    def sample(self, prediction: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return (rng.random(len(prediction)) < prediction).astype(int)


FAMILIES: dict[str, ResponseFamily] = {"bernoulli": Bernoulli()}


def get_family(name: str) -> ResponseFamily:
    if name not in FAMILIES:
        raise KeyError(f"no response family named {name!r}; known: {sorted(FAMILIES)}")
    return FAMILIES[name]
