"""Statistical scoring for posterior predictive critic checks.

All statistics are scored in the harness process from raw scalar outputs
produced by isolated statistic workers:

- Two-sided rank-based p-value: ``p = min(1, 2 * min(n_le + 1, n_ge + 1) / (n_rep + 1))``.
- Effect size relative to human sampling uncertainty:
  ``gap_human_sds = (human_value - model_mean) / human_boot_sd``,
  where human bootstrap resamples always draw whole groups (clustered by
  ``group_column``), never individual trials.
- Multiplicity control: exact Benjamini-Hochberg step-up q-values across all
  computed (non-failed) statistics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


def _is_real_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _encode_json_float(value: float | None) -> float | str | None:
    """Encode a float for strict RFC 8259 JSON (no bare NaN/Infinity tokens)."""
    if value is None:
        return None
    val = float(value)
    if math.isnan(val):
        return None
    if math.isinf(val):
        return "+inf" if val > 0 else "-inf"
    return val


def _decode_json_float(value: Any, field_name: str) -> float | None:
    """Decode a float encoded by :func:`_encode_json_float`."""
    if value is None:
        return None
    if value == "+inf":
        return math.inf
    if value == "-inf":
        return -math.inf
    if _is_real_number(value):
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"{field_name}: non-finite float {value!r}")
        return val
    raise ValueError(f"{field_name}: expected float, '+inf', '-inf', or null; got {value!r}")


@dataclass(frozen=True)
class StatisticResult:
    """Result of evaluating one critic statistic against human data and model replicates."""

    name: str
    description: str
    direction: str = ""
    human_value: float | None = None
    model_mean: float | None = None
    model_sd: float | None = None
    human_boot_sd: float | None = None
    gap_human_sds: float | None = None
    p_value: float | None = None
    q_value: float | None = None
    significant: bool = False
    error: str = ""

    def to_record(self) -> dict[str, Any]:
        """Serialize to a strict-JSON-safe dictionary (no NaN or Infinity floats)."""
        return {
            "name": self.name,
            "description": self.description,
            "direction": self.direction,
            "human_value": _encode_json_float(self.human_value),
            "model_mean": _encode_json_float(self.model_mean),
            "model_sd": _encode_json_float(self.model_sd),
            "human_boot_sd": _encode_json_float(self.human_boot_sd),
            "gap_human_sds": _encode_json_float(self.gap_human_sds),
            "p_value": _encode_json_float(self.p_value),
            "q_value": _encode_json_float(self.q_value),
            "significant": bool(self.significant),
            "error": self.error,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> StatisticResult:
        """Reconstruct a :class:`StatisticResult` from :meth:`to_record`."""
        if not isinstance(record, Mapping):
            raise ValueError(f"expected mapping for StatisticResult, got {type(record).__name__}")
        name = record.get("name")
        description = record.get("description")
        direction = record.get("direction", "")
        error = record.get("error", "")
        significant = record.get("significant", False)
        if not isinstance(name, str) or not isinstance(description, str):
            raise ValueError("StatisticResult requires string 'name' and 'description'")
        if not isinstance(direction, str) or not isinstance(error, str):
            raise ValueError("StatisticResult requires string 'direction' and 'error'")
        if not isinstance(significant, bool):
            raise ValueError("StatisticResult requires bool 'significant'")
        return cls(
            name=name,
            description=description,
            direction=direction,
            human_value=_decode_json_float(record.get("human_value"), "human_value"),
            model_mean=_decode_json_float(record.get("model_mean"), "model_mean"),
            model_sd=_decode_json_float(record.get("model_sd"), "model_sd"),
            human_boot_sd=_decode_json_float(record.get("human_boot_sd"), "human_boot_sd"),
            gap_human_sds=_decode_json_float(record.get("gap_human_sds"), "gap_human_sds"),
            p_value=_decode_json_float(record.get("p_value"), "p_value"),
            q_value=_decode_json_float(record.get("q_value"), "q_value"),
            significant=significant,
            error=error,
        )


def validate_critic_params(n_replicates: int, alpha: float, n_bootstrap: int) -> None:
    """Validate critic evaluation parameters, refusing replicate counts whose
    minimum two-sided rank p-value ``2 / (n_replicates + 1)`` is ``>= alpha``."""
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, int) or n_replicates < 2:
        raise ValueError(f"n_replicates must be an integer >= 2, got {n_replicates!r}")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 2:
        raise ValueError(f"n_bootstrap must be an integer >= 2, got {n_bootstrap!r}")
    if not _is_real_number(alpha) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be a finite float in (0, 1), got {alpha!r}")
    alpha_f = float(alpha)
    min_p = 2.0 / (n_replicates + 1)
    if min_p >= alpha_f:
        min_needed = max(2, math.floor(2.0 / alpha_f))
        raise ValueError(
            f"n_replicates={n_replicates} has minimum two-sided rank p-value "
            f"{min_p:.4g} >= alpha={alpha_f:g}; need at least {min_needed} replicates"
        )


def _finite_array(values: Sequence[float], label: str) -> np.ndarray:
    items = list(values)
    if len(items) < 2:
        raise ValueError(f"{label} requires at least 2 values, got {len(items)}")
    if any(isinstance(v, (bool, np.bool_)) for v in items):
        raise ValueError(f"{label} must contain numeric floats, not booleans")
    arr = np.asarray(items, dtype=np.float64)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must be a 1-D sequence of finite floats")
    return arr


def score_statistic(
    human_value: float,
    replicate_values: Sequence[float],
    boot_values: Sequence[float],
) -> tuple[float, float, float, float, float]:
    """Score one statistic from its human, replicate, and human-bootstrap values.

    Returns ``(model_mean, model_sd, human_boot_sd, gap_human_sds, p_value)``:

    - ``model_mean`` and ``model_sd``: mean and sample SD (``ddof=1``) across replicates.
    - ``human_boot_sd``: sample SD (``ddof=1``) across human bootstrap resamples.
    - ``gap_human_sds``: ``(human_value - model_mean) / human_boot_sd``. When
      ``human_boot_sd == 0``, returns ``0.0`` if ``human_value == model_mean``,
      else signed ``inf`` (``+inf`` or ``-inf``).
    - ``p_value``: two-sided rank p-value ``min(1.0, 2 * min(n_le + 1, n_ge + 1) / (n_rep + 1))``.
    """
    if isinstance(human_value, (bool, np.bool_)) or not isinstance(
        human_value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"human_value must be a finite float, got {human_value!r}")
    h = float(human_value)
    if not math.isfinite(h):
        raise ValueError(f"human_value must be finite, got {human_value!r}")

    rep = _finite_array(replicate_values, "replicate_values")
    boot = _finite_array(boot_values, "boot_values")

    n_rep = len(rep)
    n_le = int(np.sum(rep <= h))
    n_ge = int(np.sum(rep >= h))
    p_value = min(1.0, 2.0 * min(n_le + 1, n_ge + 1) / (n_rep + 1))

    model_mean = float(np.mean(rep))
    model_sd = float(np.std(rep, ddof=1))
    human_boot_sd = float(np.std(boot, ddof=1))

    diff = h - model_mean
    if human_boot_sd == 0.0:
        gap_human_sds = 0.0 if diff == 0.0 else math.copysign(math.inf, diff)
    else:
        gap_human_sds = diff / human_boot_sd

    return model_mean, model_sd, human_boot_sd, gap_human_sds, p_value


def benjamini_hochberg(
    p_values: Sequence[float | None],
    alpha: float = 0.05,
) -> tuple[list[float | None], list[bool]]:
    """Exact Benjamini-Hochberg step-up adjusted q-values and significance flags.

    Entries that are ``None`` (failed statistics) are excluded from the test
    count ``m`` and receive ``(None, False)``.
    """
    if not _is_real_number(alpha) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be a finite float in (0, 1), got {alpha!r}")
    alpha_f = float(alpha)

    n = len(p_values)
    q_values: list[float | None] = [None] * n
    significant: list[bool] = [False] * n

    valid: list[tuple[int, float]] = []
    for idx, p in enumerate(p_values):
        if p is None:
            continue
        if isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, float, np.integer, np.floating)):
            raise ValueError(f"p_values[{idx}] must be a float in [0, 1] or None, got {p!r}")
        pf = float(p)
        if not math.isfinite(pf) or not (0.0 <= pf <= 1.0):
            raise ValueError(f"p_values[{idx}] must be in [0, 1], got {p!r}")
        valid.append((idx, pf))

    m = len(valid)
    if m == 0:
        return q_values, significant

    valid.sort(key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        raw_q = valid[rank_idx][1] * m / rank
        running_min = min(running_min, raw_q, 1.0)
        adjusted[rank_idx] = running_min

    for rank_idx, (orig_idx, _) in enumerate(valid):
        q = adjusted[rank_idx]
        q_values[orig_idx] = q
        significant[orig_idx] = q <= alpha_f

    return q_values, significant


def group_bootstrap_indices(
    groups: Sequence[str],
    n_bootstrap: int,
    seed: int,
) -> list[np.ndarray]:
    """Return ``n_bootstrap`` index arrays resampling whole groups with replacement.

    Every group moves intact (never splitting trials within a group). Deterministic
    given ``seed``.
    """
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be a positive integer, got {n_bootstrap!r}")
    if len(groups) == 0:
        raise ValueError("groups must be non-empty")

    grouped_rows: dict[str, list[int]] = {}
    for row_idx, g in enumerate(groups):
        key = str(g)
        grouped_rows.setdefault(key, []).append(row_idx)

    ordered_keys = sorted(grouped_rows)
    row_arrays = [np.asarray(grouped_rows[k], dtype=np.intp) for k in ordered_keys]
    n_groups = len(row_arrays)

    rng = np.random.default_rng(seed)
    draws: list[np.ndarray] = []
    for _ in range(n_bootstrap):
        chosen = rng.integers(0, n_groups, size=n_groups)
        draws.append(np.concatenate([row_arrays[int(c)] for c in chosen]))
    return draws
