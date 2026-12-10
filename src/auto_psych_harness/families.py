"""Response families: how a model's prediction becomes a likelihood.

Under the ``predictive`` contract the agent writes the prediction and the
family owns the likelihood. A prediction may hold a different number of
values on each trial (a probability vector over a trial's options, say), so
a family defines:

- ``prediction_description``: plain-text description of a prediction for
  the contract's prompt;
- ``nuisance_params`` and ``nuisance_param_bounds``: family-level nuisance
  parameters (such as negative-binomial ``dispersion``) fitted alongside a
  model's own parameters;
- ``prediction_sizes(context, n)``: how many numbers it predicts for each
  of ``n`` trials (computed by the harness from the trusted context);
- ``check_prediction(prediction, sizes)``: validates a model's prediction
  and returns its canonical flat float array of ``sizes.sum()`` values,
  trial after trial, or raises ``ContractViolation`` with an actionable
  reason. It accepts its own canonical form too;
- ``valid_responses(y, sizes)``: whether each response is one the family
  can score, given its trial's size (checked when a run opens);
- ``log_prob(y, prediction, sizes, nuisance)``: pointwise log-likelihood
  (length ``n``), supporting both NumPy arrays and JAX tracers for exact
  automatic differentiation;
- ``sample(prediction, sizes, rng, nuisance=None)``: draws responses for
  simulation and simulate-and-refit checks.

``log_posterior_predictive`` turns per-draw predictions into each trial's
held-out score, ``log mean_s p(y | theta_s)``.

Families are found by name (``get_family``), or by ``module:attribute`` for
a family a task or test brings; a task names its family.
"""

from __future__ import annotations

import importlib
import math
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

from auto_psych_harness.errors import ContractViolation

SIMPLEX_TOLERANCE = 1e-5
NB_DISPERSION_BOUNDS = (1e-3, 100.0)


class ResponseFamily(Protocol):
    name: str
    nuisance_params: tuple[str, ...]
    nuisance_param_bounds: Mapping[str, tuple[float, float]]
    prediction_description: str
    is_discrete: bool | None

    def prediction_sizes(self, context: Any, n: int) -> np.ndarray: ...

    def check_prediction(self, prediction: Any, sizes: np.ndarray) -> np.ndarray: ...

    def valid_responses(self, y: np.ndarray, sizes: np.ndarray) -> np.ndarray: ...

    def log_prob(self, y: np.ndarray, prediction: np.ndarray, sizes: np.ndarray,
                 nuisance: Mapping[str, float]) -> np.ndarray: ...

    def sample(self, prediction: np.ndarray, sizes: np.ndarray, rng: np.random.Generator,
               nuisance: Mapping[str, float] | None = None) -> np.ndarray: ...


def _is_jax_value(value: Any) -> bool:
    return type(value).__module__.startswith("jax")


def _use_jax(prediction: Any, nuisance_values: Mapping[str, Any]) -> bool:
    if _is_jax_value(prediction):
        return True
    if any(_is_jax_value(v) for v in nuisance_values.values()):
        return True
    if isinstance(prediction, (list, tuple)) and any(_is_jax_value(p) for p in prediction):
        return True
    return False


def _starts(sizes: np.ndarray) -> np.ndarray:
    if len(sizes) == 0:
        return np.zeros(0, dtype=int)
    return np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)


def _flatten_jax(prediction: Any, sizes: np.ndarray, jnp: Any) -> Any:
    if len(sizes) == 0:
        return jnp.zeros(0)
    if _is_jax_value(prediction) or isinstance(prediction, np.ndarray):
        arr = jnp.asarray(prediction)
        return arr if arr.ndim == 1 else arr.reshape(-1)
    return jnp.concatenate([jnp.asarray(p) for p in prediction])


def _validate_choice_indices(y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    y_int = np.asarray(y, dtype=int)
    if y_int.shape != (len(sizes),):
        raise ValueError(f"expected {len(sizes)} choice indices; got shape {y_int.shape}")
    if len(sizes) and (np.any(y_int < 0) or np.any(y_int >= sizes)):
        raise ValueError("choice index out of range for its trial's option set")
    return y_int


def _read_sizes(context: Any, n: int, *, size_keys: Sequence[str], set_keys: Sequence[str] = ()) -> np.ndarray:
    for key in size_keys:
        if key in context:
            sizes = np.asarray(context[key], dtype=int)
            break
    else:
        for key in set_keys:
            if key in context:
                sizes = np.asarray([len(s) for s in context[key]], dtype=int)
                break
        else:
            expected = ", ".join([*size_keys, *set_keys])
            raise KeyError(f"context must provide one of ({expected}) to determine per-trial prediction sizes")
    if sizes.shape != (n,):
        raise ValueError(f"expected {n} per-trial sizes; got shape {sizes.shape}")
    if np.any(sizes < 1):
        raise ValueError("every trial must have at least 1 option")
    return sizes


def _whole_numbers(y: Any) -> tuple[np.ndarray, np.ndarray]:
    """``y`` as floats (anything not a number becomes NaN) and whether each is a finite whole number."""
    values = np.asarray(pd.to_numeric(pd.Series(np.asarray(y, dtype=object)), errors="coerce"), dtype=float)
    with np.errstate(invalid="ignore"):
        return values, np.isfinite(values) & (values == np.round(values))


def _valid_indices(y: Any, sizes: np.ndarray) -> np.ndarray:
    values, whole = _whole_numbers(y)
    with np.errstate(invalid="ignore"):
        return whole & (values >= 0) & (values < np.asarray(sizes))


def _valid_counts(y: Any, sizes: np.ndarray) -> np.ndarray:
    values, whole = _whole_numbers(y)
    with np.errstate(invalid="ignore"):
        return whole & (values >= 0)


def _check_ragged_simplex(prediction: Any, sizes: np.ndarray, what: str) -> np.ndarray:
    sizes = np.asarray(sizes, dtype=int)
    n = len(sizes)
    total = int(sizes.sum())
    is_flat_array = (
        (isinstance(prediction, np.ndarray) or _is_jax_value(prediction))
        and getattr(prediction, "ndim", None) == 1
        and len(prediction) == total
    )
    if is_flat_array:
        try:
            flat = np.asarray(prediction, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ContractViolation(f"the prediction must be one probability vector per {what}; {exc}") from None
    else:
        if isinstance(prediction, (str, bytes)):
            raise ContractViolation(f"the prediction must be one probability vector per {what}")
        try:
            parts = [np.asarray(p, dtype=float) for p in prediction]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ContractViolation(f"the prediction must be one probability vector per {what}; {exc}") from None
        if len(parts) != n:
            raise ContractViolation(f"expected {n} probability vectors (one per {what}); got {len(parts)}")
        for i, (p, k) in enumerate(zip(parts, sizes)):
            if p.shape != (int(k),):
                raise ContractViolation(
                    f"{what} {i}: expected a 1-D probability vector of length {int(k)}; got shape {p.shape}"
                )
        flat = np.concatenate(parts) if parts else np.zeros(0, dtype=float)
    if not np.all(np.isfinite(flat)):
        raise ContractViolation(f"the prediction has {int(np.sum(~np.isfinite(flat)))} values that are not finite")
    if np.any(flat < 0):
        raise ContractViolation(f"probabilities must be non-negative; got minimum {flat.min():.4g}")
    if n > 0:
        sums = np.add.reduceat(flat, _starts(sizes))
        worst = float(np.max(np.abs(sums - 1.0)))
        if worst > SIMPLEX_TOLERANCE:
            raise ContractViolation(f"each {what}'s probabilities must sum to 1 (worst error {worst:.4g})")
    return flat


def _check_positive_rates(prediction: Any, sizes: np.ndarray, what: str) -> np.ndarray:
    n = len(sizes)
    try:
        rates = np.asarray(prediction, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractViolation(f"the prediction must be an array of numbers ({what}); {exc}") from None
    if rates.shape != (n,):
        raise ContractViolation(f"the prediction must be a 1-D array of length {n} ({what}); got shape {rates.shape}")
    if not np.all(np.isfinite(rates)):
        raise ContractViolation(f"the prediction has {int(np.sum(~np.isfinite(rates)))} values that are not finite")
    if np.any(rates <= 0):
        raise ContractViolation(f"predicted rates must be strictly positive (> 0); got minimum {rates.min():.4g}")
    return rates


class Bernoulli:
    """A binary response; the prediction is P(y = 1) for each trial."""

    name = "bernoulli"
    is_discrete: bool = True
    nuisance_params: tuple[str, ...] = ()
    nuisance_param_bounds: Mapping[str, tuple[float, float]] = {}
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

    def valid_responses(self, y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        """0 or 1."""
        values, whole = _whole_numbers(y)
        return whole & ((values == 0) | (values == 1))

    def log_prob(self, y: np.ndarray, prediction: np.ndarray, sizes: np.ndarray,
                 nuisance: Mapping[str, float]) -> np.ndarray:
        if _use_jax(prediction, nuisance):
            import jax.numpy as jnp

            y_is_1 = jnp.asarray(np.asarray(y) == 1)
            p = jnp.asarray(prediction)
            safe_p = jnp.where(y_is_1 & (p > 0), p, 1.0)
            safe_q = jnp.where((~y_is_1) & (p < 1.0), p, 0.0)
            return jnp.where(
                y_is_1,
                jnp.where(p > 0, jnp.log(safe_p), -jnp.inf),
                jnp.where(p < 1.0, jnp.log1p(-safe_q), -jnp.inf),
            )
        y = np.asarray(y)
        with np.errstate(divide="ignore"):
            return np.where(y == 1, np.log(prediction), np.log1p(-prediction))

    def sample(self, prediction: np.ndarray, sizes: np.ndarray, rng: np.random.Generator,
               nuisance: Mapping[str, float] | None = None) -> np.ndarray:
        return (rng.random(len(prediction)) < prediction).astype(int)


class CategoricalVarying:
    """Categorical choice over a per-trial option set of varying size.

    Reads option-set lengths from ``context["option_sizes"]``,
    ``context["option_sets"]``, or ``context["option_set"]``. The response
    ``y`` is the chosen option's 0-based index in ``[0, sizes[i])``.
    """

    name = "categorical_varying"
    is_discrete: bool = True
    nuisance_params: tuple[str, ...] = ()
    nuisance_param_bounds: Mapping[str, tuple[float, float]] = {}
    prediction_description = (
        "The response is the 0-based index of the chosen option from each trial's variable-length option set. "
        "Return either a sequence of 1-D probability vectors (one per trial, matching that trial's option count, "
        "non-negative and summing to 1) or their flat concatenation."
    )

    def prediction_sizes(self, context: Any, n: int) -> np.ndarray:
        return _read_sizes(context, n, size_keys=("option_sizes",), set_keys=("option_sets", "option_set"))

    def check_prediction(self, prediction: Any, sizes: np.ndarray) -> np.ndarray:
        return _check_ragged_simplex(prediction, sizes, what="trial")

    def valid_responses(self, y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        """A whole number in ``[0, sizes[i])``: an option of the trial's set."""
        return _valid_indices(y, sizes)

    def log_prob(self, y: np.ndarray, prediction: np.ndarray, sizes: np.ndarray,
                 nuisance: Mapping[str, float]) -> np.ndarray:
        sizes = np.asarray(sizes, dtype=int)
        y_int = _validate_choice_indices(y, sizes)
        idx = _starts(sizes) + y_int
        if _use_jax(prediction, nuisance):
            import jax.numpy as jnp

            if len(sizes) == 0:
                return jnp.zeros(0)
            flat = _flatten_jax(prediction, sizes, jnp)
            p_chosen = flat[idx]
            positive = p_chosen > 0
            return jnp.where(positive, jnp.log(jnp.where(positive, p_chosen, 1.0)), -jnp.inf)
        if len(sizes) == 0:
            return np.zeros(0, dtype=float)
        flat = np.asarray(prediction, dtype=float)
        with np.errstate(divide="ignore"):
            return np.log(flat[idx])

    def sample(self, prediction: np.ndarray, sizes: np.ndarray, rng: np.random.Generator,
               nuisance: Mapping[str, float] | None = None) -> np.ndarray:
        sizes = np.asarray(sizes, dtype=int)
        flat = np.asarray(prediction, dtype=float)
        starts = _starts(sizes)
        out = np.empty(len(sizes), dtype=int)
        for i, (s, k) in enumerate(zip(starts, sizes)):
            p = flat[s:s + k]
            p = p / p.sum()
            out[i] = int(rng.choice(k, p=p))
        return out


class Poisson:
    """Non-negative integer count response with predicted positive rate ``lambda > 0``."""

    name = "poisson"
    is_discrete: bool = True
    nuisance_params: tuple[str, ...] = ()
    nuisance_param_bounds: Mapping[str, tuple[float, float]] = {}
    prediction_description = (
        "The response is a non-negative integer count, so the prediction is a 1-D array of positive "
        "Poisson rates lambda > 0 (one per trial)."
    )

    def prediction_sizes(self, context: Any, n: int) -> np.ndarray:
        return np.ones(n, dtype=int)

    def check_prediction(self, prediction: Any, sizes: np.ndarray) -> np.ndarray:
        return _check_positive_rates(prediction, sizes, what="positive rate lambda > 0 per trial")

    def valid_responses(self, y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        """A whole number >= 0."""
        return _valid_counts(y, sizes)

    def log_prob(self, y: np.ndarray, prediction: np.ndarray, sizes: np.ndarray,
                 nuisance: Mapping[str, float]) -> np.ndarray:
        if _use_jax(prediction, nuisance):
            import jax.numpy as jnp
            import jax.scipy.special as jsp

            lam = jnp.asarray(prediction)
            y_arr = jnp.asarray(np.asarray(y), dtype=lam.dtype)
            valid = lam > 0
            safe_lam = jnp.where(valid, lam, 1.0)
            return jnp.where(valid, y_arr * jnp.log(safe_lam) - safe_lam - jsp.gammaln(y_arr + 1.0), -jnp.inf)
        y_arr = np.asarray(y, dtype=float)
        lam = np.asarray(prediction, dtype=float)
        valid = lam > 0
        safe_lam = np.where(valid, lam, 1.0)
        return np.where(valid, y_arr * np.log(safe_lam) - safe_lam - gammaln(y_arr + 1.0), -np.inf)

    def sample(self, prediction: np.ndarray, sizes: np.ndarray, rng: np.random.Generator,
               nuisance: Mapping[str, float] | None = None) -> np.ndarray:
        return rng.poisson(np.asarray(prediction, dtype=float)).astype(int)


class NegativeBinomial:
    """Overdispersed count response with predicted mean ``mu > 0`` and nuisance
    parameter ``dispersion`` (``r > 0``, variance ``mu + mu**2 / r``).

    ``dispersion`` is bounded in ``(1e-3, 100.0)``: ``r = 1e-3`` accommodates
    extreme overdispersion while ``r = 100`` approaches the Poisson limit
    (within 1% variance inflation for unit-scale counts) and remains
    well-conditioned for both L-BFGS-B and uniform-prior NUTS.
    """

    name = "negative_binomial"
    is_discrete: bool = True
    nuisance_params: tuple[str, ...] = ("dispersion",)
    nuisance_param_bounds: Mapping[str, tuple[float, float]] = {"dispersion": NB_DISPERSION_BOUNDS}
    prediction_description = (
        "The response is a non-negative integer count modeled by a negative binomial distribution "
        "(whose dispersion parameter is fitted automatically by the harness). Return a 1-D array of "
        "positive predicted means mu > 0 (one per trial)."
    )

    def prediction_sizes(self, context: Any, n: int) -> np.ndarray:
        return np.ones(n, dtype=int)

    def check_prediction(self, prediction: Any, sizes: np.ndarray) -> np.ndarray:
        return _check_positive_rates(prediction, sizes, what="positive mean mu > 0 per trial")

    def valid_responses(self, y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        """A whole number >= 0."""
        return _valid_counts(y, sizes)

    def log_prob(self, y: np.ndarray, prediction: np.ndarray, sizes: np.ndarray,
                 nuisance: Mapping[str, float]) -> np.ndarray:
        r = nuisance["dispersion"]
        if _use_jax(prediction, nuisance):
            import jax.numpy as jnp
            import jax.scipy.special as jsp

            mu = jnp.asarray(prediction)
            r_arr = jnp.asarray(r)
            dtype = jnp.result_type(mu, r_arr, jnp.float32)
            mu = jnp.asarray(mu, dtype=dtype)
            r_arr = jnp.asarray(r_arr, dtype=dtype)
            y_arr = jnp.asarray(np.asarray(y), dtype=dtype)
            valid = (mu > 0) & (r_arr > 0)
            safe_mu = jnp.where(valid, mu, 1.0)
            safe_r = jnp.where(valid, r_arr, 1.0)
            log_sum = jnp.log(safe_r + safe_mu)
            ll = (
                jsp.gammaln(y_arr + safe_r)
                - jsp.gammaln(safe_r)
                - jsp.gammaln(y_arr + 1.0)
                + safe_r * (jnp.log(safe_r) - log_sum)
                + y_arr * (jnp.log(safe_mu) - log_sum)
            )
            return jnp.where(valid, ll, -jnp.inf)
        y_arr = np.asarray(y, dtype=float)
        mu = np.asarray(prediction, dtype=float)
        r_val = float(r)
        valid = (mu > 0) & (r_val > 0)
        safe_mu = np.where(valid, mu, 1.0)
        safe_r = r_val if r_val > 0 else 1.0
        log_sum = np.log(safe_r + safe_mu)
        ll = (
            gammaln(y_arr + safe_r)
            - gammaln(safe_r)
            - gammaln(y_arr + 1.0)
            + safe_r * (np.log(safe_r) - log_sum)
            + y_arr * (np.log(safe_mu) - log_sum)
        )
        return np.where(valid, ll, -np.inf)

    def sample(self, prediction: np.ndarray, sizes: np.ndarray, rng: np.random.Generator,
               nuisance: Mapping[str, float] | None = None) -> np.ndarray:
        if nuisance is None or "dispersion" not in nuisance:
            raise ValueError("negative_binomial.sample requires nuisance={'dispersion': r}")
        mu = np.asarray(prediction, dtype=float)
        r = float(nuisance["dispersion"])
        if r <= 0:
            raise ValueError(f"dispersion must be positive; got {r}")
        rates = rng.gamma(shape=r, scale=mu / r)
        return rng.poisson(rates).astype(int)


class SequentialAction:
    """Choice over a variable number of legal actions per step, with optional
    fixed uniform lapse ``lapse`` in ``[0, 1)``.

    Reads legal-action counts from ``context["n_legal"]``,
    ``context["legal_sizes"]``, or ``context["option_sizes"]``. The response
    ``y`` is the chosen legal action's 0-based index in ``[0, sizes[i])``.
    """

    name = "sequential_action"
    is_discrete: bool = True
    nuisance_params: tuple[str, ...] = ()
    nuisance_param_bounds: Mapping[str, tuple[float, float]] = {}
    prediction_description = (
        "The response is the 0-based index of the chosen action among each step's legal actions. "
        "Return either a sequence of 1-D probability vectors (one per step, matching that step's "
        "number of legal actions, non-negative and summing to 1) or their flat concatenation."
    )

    def __init__(self, lapse: float = 0.0) -> None:
        if not (0.0 <= lapse < 1.0):
            raise ValueError(f"lapse must lie in [0, 1); got {lapse}")
        self.lapse = float(lapse)

    def prediction_sizes(self, context: Any, n: int) -> np.ndarray:
        return _read_sizes(context, n, size_keys=("n_legal", "legal_sizes", "option_sizes"))

    def check_prediction(self, prediction: Any, sizes: np.ndarray) -> np.ndarray:
        return _check_ragged_simplex(prediction, sizes, what="step")

    def valid_responses(self, y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        """A whole number in ``[0, sizes[i])``: one of the step's legal actions."""
        return _valid_indices(y, sizes)

    def log_prob(self, y: np.ndarray, prediction: np.ndarray, sizes: np.ndarray,
                 nuisance: Mapping[str, float]) -> np.ndarray:
        sizes = np.asarray(sizes, dtype=int)
        y_int = _validate_choice_indices(y, sizes)
        idx = _starts(sizes) + y_int
        if _use_jax(prediction, nuisance):
            import jax.numpy as jnp

            if len(sizes) == 0:
                return jnp.zeros(0)
            flat = _flatten_jax(prediction, sizes, jnp)
            p_chosen = flat[idx]
            if self.lapse > 0.0:
                p_chosen = (1.0 - self.lapse) * p_chosen + self.lapse / jnp.asarray(sizes, dtype=p_chosen.dtype)
            positive = p_chosen > 0
            return jnp.where(positive, jnp.log(jnp.where(positive, p_chosen, 1.0)), -jnp.inf)
        if len(sizes) == 0:
            return np.zeros(0, dtype=float)
        flat = np.asarray(prediction, dtype=float)
        p_chosen = flat[idx]
        if self.lapse > 0.0:
            p_chosen = (1.0 - self.lapse) * p_chosen + self.lapse / sizes.astype(float)
        with np.errstate(divide="ignore"):
            return np.log(p_chosen)

    def sample(self, prediction: np.ndarray, sizes: np.ndarray, rng: np.random.Generator,
               nuisance: Mapping[str, float] | None = None) -> np.ndarray:
        sizes = np.asarray(sizes, dtype=int)
        flat = np.asarray(prediction, dtype=float)
        starts = _starts(sizes)
        out = np.empty(len(sizes), dtype=int)
        for i, (s, k) in enumerate(zip(starts, sizes)):
            p = flat[s:s + k]
            p = p / p.sum()
            if self.lapse > 0.0:
                p = (1.0 - self.lapse) * p + self.lapse / float(k)
            out[i] = int(rng.choice(k, p=p))
        return out


class SequentialStep:
    """One action of a sequential task among its step's candidate actions,
    scored with a fixed lapse ``lapse`` whose denominator the response carries
    (think-aloud's objective; used with the ``sequential_step`` contract).

    Sizes come from ``context["n_options"]``, the number of candidate actions
    the task lists for each step. A prediction gives each candidate's
    probability; a step's probabilities sum to 1, or to 0 when the model
    predicts nothing more there. A response is a pair ``(index, n_lapse)``:
    the observed action's index among the candidates (``index == size`` for
    an action outside them, to which a model gives 0), and how many actions
    the lapse spreads over for it, which the task computes from the data. The
    log-probability is ``log((1 - lapse) * p[index] + lapse / n_lapse)``. A
    response depends on the observed action, so the task's context never
    holds it; the harness scores it."""

    name = "sequential_step"
    is_discrete: bool = True
    nuisance_params: tuple[str, ...] = ()
    nuisance_param_bounds: Mapping[str, tuple[float, float]] = {}
    prediction_description = (
        "The response is the action taken at each step, among the task's candidate actions for "
        "that step. Return each step's probability for every candidate, in the task's order; they "
        "sum to 1, or to 0 when the model predicts nothing more at that step."
    )

    def __init__(self, lapse: float = 0.01) -> None:
        if not (0.0 <= lapse < 1.0):
            raise ValueError(f"lapse must lie in [0, 1); got {lapse}")
        self.lapse = float(lapse)

    def prediction_sizes(self, context: Any, n: int) -> np.ndarray:
        return _read_sizes(context, n, size_keys=("n_options",))

    def check_prediction(self, prediction: Any, sizes: np.ndarray) -> np.ndarray:
        """The flat prediction; each step's probabilities are finite,
        non-negative and sum to 1 (within 1e-6) or to less than 1e-12."""
        sizes = np.asarray(sizes, dtype=int)
        try:
            if _is_jax_value(prediction) or (isinstance(prediction, np.ndarray) and prediction.ndim == 1):
                flat = np.asarray(prediction, dtype=float)
            else:
                flat = (np.concatenate([np.asarray(p, dtype=float).ravel() for p in prediction])
                        if len(prediction) else np.zeros(0))
        except (TypeError, ValueError) as exc:
            raise ContractViolation(f"a step prediction must be numeric vectors: {exc}") from None
        if flat.shape != (int(sizes.sum()),):
            raise ContractViolation(f"expected {int(sizes.sum())} probabilities for {len(sizes)} steps; "
                                    f"got shape {flat.shape}")
        if not np.all(np.isfinite(flat)) or np.any(flat < 0):
            raise ContractViolation("step probabilities must be finite and non-negative")
        totals = np.add.reduceat(flat, _starts(sizes)) if len(sizes) else np.zeros(0)
        bad = ~((np.abs(totals - 1.0) <= 1e-6) | (totals < 1e-12))
        if np.any(bad):
            i = int(np.flatnonzero(bad)[0])
            raise ContractViolation(f"a step's probabilities must sum to 1 or to 0; step {i} sums to {totals[i]}")
        return flat

    @staticmethod
    def _pair(value: Any) -> tuple[int, int] | None:
        """One response as ``(index, n_lapse)``, or ``None`` if it is not two whole numbers."""
        try:
            a, b = (float(v) for v in value)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(a) and math.isfinite(b) and a.is_integer() and b.is_integer()):
            return None
        return int(a), int(b)

    def valid_responses(self, y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        """A pair of whole numbers: an index in ``[0, sizes[i]]`` and a lapse count of at least 1."""
        sizes = np.asarray(sizes, dtype=int)
        pairs = [self._pair(v) for v in y]
        return np.array([p is not None and 0 <= p[0] <= k and p[1] >= 1 for p, k in zip(pairs, sizes)], dtype=bool)

    def log_prob(self, y: np.ndarray, prediction: np.ndarray, sizes: np.ndarray,
                 nuisance: Mapping[str, float]) -> np.ndarray:
        sizes = np.asarray(sizes, dtype=int)
        if len(y) != len(sizes) or not np.all(self.valid_responses(y, sizes)):
            raise ValueError("expected one valid (index, n_lapse) pair per step")
        arr = np.array([self._pair(v) for v in y], dtype=int).reshape(len(sizes), 2)
        flat = np.asarray(prediction, dtype=float)
        index, n_lapse = arr[:, 0], arr[:, 1].astype(float)
        on_list = index < sizes
        p = np.zeros(len(sizes))
        p[on_list] = flat[_starts(sizes)[on_list] + index[on_list]]
        with np.errstate(divide="ignore"):
            return np.log((1.0 - self.lapse) * p + self.lapse / n_lapse)

    def sample(self, prediction: np.ndarray, sizes: np.ndarray, rng: np.random.Generator,
               nuisance: Mapping[str, float] | None = None) -> np.ndarray:
        raise NotImplementedError("a sequential_step response depends on the task's state; simulate the task "
                                  "forward with its own sampler")


def _try_float_array(value: Any) -> np.ndarray | None:
    """Convert one trial's response (scalar, list, tuple, or ndarray) to a
    contiguous float64 ndarray, rejecting strings, bytes, None, and booleans."""
    if value is None or isinstance(value, (str, bytes, bool, np.bool_)):
        return None
    if isinstance(value, np.ndarray) and value.dtype == bool:
        return None
    if isinstance(value, (list, tuple)) and any(isinstance(v, (bool, np.bool_, str, bytes, type(None))) for v in value):
        return None
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if arr.dtype != np.float64:
        return None
    return np.ascontiguousarray(arr, dtype=np.float64)


class TorchDistributionFamily:
    """Response family for the ``torch_distribution`` contract.

    Supports scalar responses and vector/tensor responses (e.g. precomputed
    utterance embeddings stored as per-row lists or arrays in a DataFrame
    column). Tasks may use ``"torch_distribution"`` directly or expose a
    configured instance via ``module:attribute`` (e.g.
    ``TorchDistributionFamily(event_shape=(d,), min_scale=0.05)``).

    The run config's ``is_discrete`` contract option fixes the run's
    discreteness; a family's ``is_discrete``, if set, only declares it, and a
    run that contradicts it is a ``TaskError``. ``min_scale`` here can only
    tighten the contract's.
    """

    name = "torch_distribution"
    nuisance_params: tuple[str, ...] = ()
    nuisance_param_bounds: Mapping[str, tuple[float, float]] = {}

    def __init__(
        self,
        *,
        event_shape: Sequence[int] | None = None,
        is_discrete: bool | None = None,
        min_scale: float | None = None,
        prediction_description: str | None = None,
    ) -> None:
        if is_discrete is not None and not isinstance(is_discrete, bool):
            raise ValueError(f"is_discrete must be a bool or None; got {is_discrete!r}")
        if event_shape is not None:
            if isinstance(event_shape, (str, bytes)) or not isinstance(event_shape, Sequence):
                raise ValueError(f"event_shape must be a sequence of positive integers; got {event_shape!r}")
            dims: list[int] = []
            for d in event_shape:
                if isinstance(d, bool) or not isinstance(d, int) or d < 1:
                    raise ValueError(f"event_shape dimensions must be positive integers; got {event_shape!r}")
                dims.append(d)
            parsed_shape: tuple[int, ...] | None = tuple(dims)
        else:
            parsed_shape = None
        if min_scale is not None:
            if (
                isinstance(min_scale, bool)
                or not isinstance(min_scale, (int, float))
                or not math.isfinite(min_scale)
                or min_scale <= 0.0
            ):
                raise ValueError(f"min_scale must be a positive finite float; got {min_scale!r}")
            parsed_min_scale: float | None = float(min_scale)
        else:
            parsed_min_scale = None
        self.event_shape = parsed_shape
        self.is_discrete = is_discrete
        self.min_scale = parsed_min_scale
        if prediction_description is not None:
            self.prediction_description = prediction_description
        else:
            shape_note = f" with event_shape {parsed_shape}" if parsed_shape is not None else ""
            scale_note = f" and continuous scale >= {parsed_min_scale:g}" if parsed_min_scale is not None else ""
            self.prediction_description = (
                f"Return an allowlisted torch.distributions.Distribution with batch_shape == (n,){shape_note}{scale_note}."
            )

    def prediction_sizes(self, context: Any, n: int) -> np.ndarray:
        return np.ones(n, dtype=int)

    def stack_responses(self, y: Any) -> np.ndarray:
        """Convert scalar or per-row vector/tensor responses to a contiguous float64 ndarray."""
        arr = np.asarray(y)
        n = len(arr)
        if n == 0:
            shape = (0, *self.event_shape) if self.event_shape is not None else (0,)
            return np.zeros(shape, dtype=np.float64)
        if arr.dtype != object:
            if arr.dtype == bool:
                raise ValueError("responses cannot be booleans")
            out = np.ascontiguousarray(arr, dtype=np.float64)
        else:
            parts: list[np.ndarray] = []
            for i, item in enumerate(arr):
                part = _try_float_array(item)
                if part is None:
                    raise ValueError(f"trial {i} response is not a numeric scalar or array: {item!r}")
                parts.append(part)
            first_shape = parts[0].shape
            for i, part in enumerate(parts[1:], start=1):
                if part.shape != first_shape:
                    raise ValueError(f"trial {i} response has shape {part.shape}; expected {first_shape}")
            out = np.ascontiguousarray(np.stack(parts, axis=0), dtype=np.float64)
        if self.event_shape is not None and out.shape[1:] != self.event_shape:
            raise ValueError(f"expected response event_shape {self.event_shape}; got {out.shape[1:]}")
        return out

    def valid_responses(self, y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        """Every trial response must be finite and match ``event_shape`` (or a shared shape)."""
        arr = np.asarray(y)
        n = len(sizes)
        if len(arr) != n:
            return np.zeros(n, dtype=bool)
        if n == 0:
            return np.zeros(0, dtype=bool)
        if arr.dtype != object:
            if arr.dtype == bool:
                return np.zeros(n, dtype=bool)
            try:
                num = np.asarray(arr, dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                return np.zeros(n, dtype=bool)
            if self.event_shape is not None and num.shape[1:] != self.event_shape:
                return np.zeros(n, dtype=bool)
            if num.ndim == 1:
                return np.isfinite(num)
            return np.all(np.isfinite(num), axis=tuple(range(1, num.ndim)))

        ok = np.zeros(n, dtype=bool)
        expected_shape = self.event_shape
        for i, item in enumerate(arr):
            part = _try_float_array(item)
            if part is None or not bool(np.all(np.isfinite(part))):
                continue
            if expected_shape is None:
                expected_shape = part.shape
            if part.shape == expected_shape:
                ok[i] = True
        return ok

    def check_prediction(self, prediction: Any, sizes: np.ndarray) -> np.ndarray:
        raise ContractViolation("the torch_distribution family requires the torch_distribution contract")

    def log_prob(self, y: np.ndarray, prediction: np.ndarray, sizes: np.ndarray,
                 nuisance: Mapping[str, float]) -> np.ndarray:
        raise ContractViolation("the torch_distribution family requires the torch_distribution contract")

    def sample(self, prediction: np.ndarray, sizes: np.ndarray, rng: np.random.Generator,
               nuisance: Mapping[str, float] | None = None) -> np.ndarray:
        raise NotImplementedError("sample responses directly from the torch.distributions.Distribution")


FAMILIES: dict[str, ResponseFamily] = {
    "bernoulli": Bernoulli(),
    "categorical_varying": CategoricalVarying(),
    "poisson": Poisson(),
    "negative_binomial": NegativeBinomial(),
    "sequential_action": SequentialAction(),
    "sequential_step": SequentialStep(),
    "torch_distribution": TorchDistributionFamily(),
}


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


def log_posterior_predictive(family: ResponseFamily, y: np.ndarray, predictions: np.ndarray, sizes: np.ndarray,
                             draws: Mapping[str, Sequence[float]]) -> np.ndarray:
    """Each trial's log posterior predictive, ``log mean_s p(y | theta_s)``.

    ``predictions`` has one row per draw s, each the family's prediction for
    every trial (checked with ``check_prediction``, which raises
    ``ContractViolation``); ``draws`` gives each parameter's value at every
    draw, and draw s's nuisance values enter its own term, so a count family
    is scored as a mixture, never at an averaged prediction. With one draw it
    is ``log p(y | theta)``."""
    predictions = np.asarray(predictions, dtype=float)
    if predictions.ndim != 2 or len(predictions) < 1:
        raise ContractViolation(f"expected one prediction row per draw; got shape {predictions.shape}")
    terms = [np.asarray(family.log_prob(y, family.check_prediction(row, sizes), sizes,
                                        {k: float(draws[k][s]) for k in family.nuisance_params}), dtype=float)
             for s, row in enumerate(predictions)]
    with np.errstate(divide="ignore"):
        return logsumexp(np.stack(terms), axis=0) - np.log(len(terms))
