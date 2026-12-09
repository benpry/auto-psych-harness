"""Response families: how a model's prediction becomes a likelihood.

Under the ``predictive`` contract the agent writes the prediction and the
family owns the likelihood. A prediction may hold a different number of
values on each trial (a probability vector over a trial's options, say), so
a family

- ``prediction_sizes(context, n)`` gives how many numbers it predicts for
  each of ``n`` trials (computed by the harness from the trusted context;
  all ones for ``bernoulli``);
- ``check_prediction(prediction, sizes)`` validates a model's prediction and
  returns its canonical form, a flat float array of ``sizes.sum()`` values,
  trial after trial, or raises ``ContractViolation`` with a reason an agent
  can act on. It accepts its own canonical form too;
- ``log_prob(y, prediction, sizes, nuisance)`` gives the pointwise
  log-likelihood (length n); ``nuisance`` holds the fitted values of the
  family's ``nuisance_params`` (a dispersion, say; ``bernoulli`` has none);
- ``sample(prediction, sizes, rng)`` draws responses (for simulation).

Families are found by name (``get_family``), or by ``module:attribute`` for
a family a task or test brings; a task names its family.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping, Protocol

import numpy as np

from auto_psych_harness.errors import ContractViolation


class ResponseFamily(Protocol):
    name: str
    nuisance_params: tuple[str, ...]

    def prediction_sizes(self, context: Any, n: int) -> np.ndarray: ...

    def check_prediction(self, prediction: Any, sizes: np.ndarray) -> np.ndarray: ...

    def log_prob(self, y: np.ndarray, prediction: np.ndarray, sizes: np.ndarray,
                 nuisance: Mapping[str, float]) -> np.ndarray: ...

    def sample(self, prediction: np.ndarray, sizes: np.ndarray, rng: np.random.Generator) -> np.ndarray: ...


class Bernoulli:
    """A binary response; the prediction is P(y = 1) for each trial."""

    name = "bernoulli"
    nuisance_params: tuple[str, ...] = ()
    prediction_description = ("The response is binary, so the prediction is a NumPy array with "
                              "P(response = 1) for each trial, a number in [0, 1].")

    def prediction_sizes(self, context: Any, n: int) -> np.ndarray:
        return np.ones(n, dtype=int)

    def check_prediction(self, prediction: Any, sizes: np.ndarray) -> np.ndarray:
        n = len(sizes)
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

    def log_prob(self, y: np.ndarray, prediction: np.ndarray, sizes: np.ndarray,
                 nuisance: Mapping[str, float]) -> np.ndarray:
        y = np.asarray(y)
        with np.errstate(divide="ignore"):
            return np.where(y == 1, np.log(prediction), np.log1p(-prediction))

    def sample(self, prediction: np.ndarray, sizes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return (rng.random(len(prediction)) < prediction).astype(int)


FAMILIES: dict[str, ResponseFamily] = {"bernoulli": Bernoulli()}


def get_family(name: str) -> ResponseFamily:
    """A registered family, or ``module:attribute`` (a family the task brings)."""
    if ":" in name:
        module, attribute = name.split(":", 1)
        return getattr(importlib.import_module(module), attribute)
    if name not in FAMILIES:
        raise KeyError(f"no response family named {name!r}; known: {sorted(FAMILIES)}")
    return FAMILIES[name]


def nuisance(family: ResponseFamily, params: Mapping[str, float]) -> dict[str, float]:
    """The family's nuisance parameters among fitted ``params``."""
    return {k: params[k] for k in family.nuisance_params}
