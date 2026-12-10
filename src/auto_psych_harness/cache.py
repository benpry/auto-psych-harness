"""Content-addressed fit cache for completed, trusted evaluations.

Entries live in ``<run_dir>/fit_cache/<sha256>.json`` (written atomically via
:func:`auto_psych_harness.records.write_json` with ``schema_version: 1``). Each
key is the SHA-256 of the model source bytes, data hash, split assignment hash,
contract and options, family, fitter and options, fit seed, and the hashes of the
copied task code (whose contexts the model sees). Lockbox scores are not cached:
``final/lockbox/`` already records each entry's score once.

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
from typing import Any, Mapping

import numpy as np

from auto_psych_harness.fitting import FitResult
from auto_psych_harness.records import read_json, write_json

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
    task_code: Mapping[str, str],
) -> str:
    """Compute the SHA-256 content key for one model evaluation. ``task_code`` maps each
    copied task-code file's name to its SHA-256."""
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
        "task_code": dict(task_code),
    }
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
            {"fit": fit.to_record(), "is_discrete": bool(is_discrete)},
        )
        return True
