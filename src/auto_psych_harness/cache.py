"""Content-addressed fit cache for completed, trusted evaluations.

Entries live in ``<run_dir>/fit_cache/<sha256>.json`` (written atomically via
:func:`auto_psych_harness.records.write_json` with ``schema_version: 1``). Each
key is the SHA-256 of the model source bytes, data hash, split assignment hash,
contract and options, family, fitter and options, fit seed, and split mode
(``"eval"`` or ``"lockbox"``).

Only successful, converged, trusted, finite fits are ever cached. Failures and
untrusted fits are never cached, and the loop runs admission gates
(``no_hand_set_numbers`` before lookup, ``duplicate_of`` after lookup) on every
candidate so the cache only avoids redundant worker fitting.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from auto_psych_harness.fitting import FitResult
from auto_psych_harness.records import read_json, write_json

SPLIT_MODES = ("eval", "lockbox")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class CachedFit:
    """A cached scored evaluation (works for both ``predictive`` and ``torch_distribution``)."""

    fit: FitResult
    is_discrete: bool = True


def fit_cache_key(
    *,
    model_source: bytes,
    data_hash: str,
    split_json_hash: str,
    contract: str,
    contract_options: Mapping[str, Any],
    family: str,
    fitter: str,
    fitter_options: Mapping[str, Any],
    seed: int,
    split_mode: str = "eval",
    draws: Mapping[str, Sequence[float]] | None = None,
) -> str:
    """Compute the SHA-256 content key for one model evaluation or lockbox job."""
    if split_mode not in SPLIT_MODES:
        raise ValueError(f"split_mode must be one of {SPLIT_MODES}; got {split_mode!r}")
    payload: dict[str, Any] = {
        "model_source_sha256": hashlib.sha256(model_source).hexdigest(),
        "data_hash": data_hash,
        "split_json_hash": split_json_hash,
        "contract": contract,
        "contract_options": dict(contract_options),
        "family": family,
        "fitter": fitter,
        "fitter_options": dict(fitter_options),
        "seed": int(seed),
        "split_mode": split_mode,
    }
    if draws is not None:
        payload["draws"] = {k: [float(x) for x in v] for k, v in sorted(draws.items())}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_cacheable_fit(fit: FitResult) -> bool:
    return (
        bool(fit.trusted)
        and bool(fit.converged)
        and math.isfinite(fit.train_loglik)
        and bool(np.all(np.isfinite(fit.heldout_pointwise)))
    )


class FitCache:
    """Atomic, schema-versioned content-addressed cache of trusted fits."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    def _entry_path(self, key: str) -> Path:
        if not isinstance(key, str) or not _SHA256_RE.match(key):
            raise ValueError(f"invalid cache key {key!r}")
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> CachedFit | None:
        """Return the cached :class:`CachedFit` for ``key``, or ``None`` on miss or corruption."""
        path = self._entry_path(key)
        if not path.exists():
            return None
        try:
            record = read_json(path)
            if "fit" not in record or not isinstance(record["fit"], dict):
                return None
            fit = FitResult.from_record(record["fit"])
            if not _is_cacheable_fit(fit):
                return None
            is_discrete = bool(record.get("is_discrete", True))
            return CachedFit(fit=fit, is_discrete=is_discrete)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def put(self, key: str, fit: FitResult, *, is_discrete: bool = True) -> bool:
        """Store a completed, trusted fit atomically. Returns ``False`` without writing if untrusted."""
        if not _is_cacheable_fit(fit):
            return False
        path = self._entry_path(key)
        write_json(
            path,
            {
                "split_mode": "eval",
                "fit": fit.to_record(),
                "draws": fit.draws,
                "is_discrete": bool(is_discrete),
            },
        )
        return True

    def get_lockbox(self, key: str) -> float | None:
        """Return a cached finite lockbox score for ``key``, or ``None`` on miss or corruption."""
        path = self._entry_path(key)
        if not path.exists():
            return None
        try:
            record = read_json(path)
            if record.get("split_mode") != "lockbox":
                return None
            score = float(record["score"])
            return score if math.isfinite(score) else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def put_lockbox(self, key: str, score: float) -> bool:
        """Store a finite lockbox score atomically. Returns ``False`` if non-finite."""
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            return False
        path = self._entry_path(key)
        write_json(path, {"split_mode": "lockbox", "score": float(score)})
        return True
