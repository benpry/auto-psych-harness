"""Per-call token usage logging, cost estimation, and budget enforcement.

Every agent call appends one versioned (``schema_version: 1``) JSONL record to
``<run_dir>/token_usage.jsonl`` via :func:`auto_psych_harness.records.append_jsonl`.
When a CLI reports ``cost_usd`` directly, that reported value is used;
otherwise the cost is estimated from :data:`MODEL_PRICES`. Unknown models are
explicitly flagged with ``price_unknown: True`` and ``cost_usd: None`` rather
than silently recorded as ``$0``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from auto_psych_harness.agents import TokenUsage
from auto_psych_harness.errors import InfrastructureError
from auto_psych_harness.records import append_jsonl, read_jsonl

_DATE_SUFFIX = re.compile(r"-\d{8}$")


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1,000,000 tokens (disjoint components)."""

    input_per_m: float
    output_per_m: float
    cache_read_per_m: float = 0.0
    cache_write_per_m: float = 0.0

    def cost(self, usage: TokenUsage) -> float:
        return (
            usage.input_tokens * self.input_per_m
            + usage.output_tokens * self.output_per_m
            + usage.cache_read_tokens * self.cache_read_per_m
            + usage.cache_write_tokens * self.cache_write_per_m
        ) / 1_000_000.0


# Reference USD / 1M token prices. Unknown models return None rather than $0.
MODEL_PRICES: dict[str, ModelPrice] = {
    # Anthropic Claude
    "claude-opus-4-6": ModelPrice(15.0, 75.0, 1.5, 18.75),
    "claude-opus-4-5": ModelPrice(15.0, 75.0, 1.5, 18.75),
    "claude-opus-4-1": ModelPrice(15.0, 75.0, 1.5, 18.75),
    "claude-opus-4": ModelPrice(15.0, 75.0, 1.5, 18.75),
    "claude-sonnet-4-6": ModelPrice(3.0, 15.0, 0.3, 3.75),
    "claude-sonnet-4-5": ModelPrice(3.0, 15.0, 0.3, 3.75),
    "claude-sonnet-4": ModelPrice(3.0, 15.0, 0.3, 3.75),
    "claude-haiku-4-5": ModelPrice(1.0, 5.0, 0.1, 1.25),
    "claude-3-7-sonnet": ModelPrice(3.0, 15.0, 0.3, 3.75),
    "claude-3-5-sonnet": ModelPrice(3.0, 15.0, 0.3, 3.75),
    "claude-3-5-haiku": ModelPrice(0.8, 4.0, 0.08, 1.0),
    # OpenAI
    "gpt-5": ModelPrice(1.25, 10.0, 0.125, 1.25),
    "gpt-5-mini": ModelPrice(0.25, 2.0, 0.025, 0.25),
    "gpt-5.4": ModelPrice(2.5, 15.0, 0.25, 2.5),
    "gpt-4.1": ModelPrice(2.0, 8.0, 0.5, 2.0),
    "gpt-4.1-mini": ModelPrice(0.4, 1.6, 0.1, 0.4),
    "o3": ModelPrice(2.0, 8.0, 0.5, 2.0),
    "o4-mini": ModelPrice(1.1, 4.4, 0.275, 1.1),
    "codex-mini": ModelPrice(1.5, 6.0, 0.375, 1.5),
    # Google Gemini
    "gemini-2.5-pro": ModelPrice(1.25, 10.0, 0.3125, 1.25),
    "gemini-2.5-flash": ModelPrice(0.15, 0.60, 0.0375, 0.15),
    "gemini-3.1-pro-preview": ModelPrice(2.0, 12.0, 0.5, 2.0),
    "gemini-3-flash-preview": ModelPrice(0.5, 3.0, 0.125, 0.5),
}


def _normalize_model(model: str) -> str:
    name = model.strip().lower()
    if "/" in name:
        name = name.rsplit("/", 1)[1]
    return _DATE_SUFFIX.sub("", name)


def lookup_price(model: str | None) -> ModelPrice | None:
    """Return the :class:`ModelPrice` for ``model``, or ``None`` if unknown."""
    if not model:
        return None
    normalized = _normalize_model(model)
    if normalized in MODEL_PRICES:
        return MODEL_PRICES[normalized]
    # Prefix match for dated/suffixed variants (longest match wins).
    for key in sorted(MODEL_PRICES, key=len, reverse=True):
        if normalized.startswith(f"{key}-") or normalized.startswith(f"{key}:"):
            return MODEL_PRICES[key]
    return None


def estimate_cost(model: str | None, usage: TokenUsage) -> float | None:
    """Estimate USD cost for ``usage`` under ``model``, or ``None`` if model price is unknown."""
    price = lookup_price(model)
    if price is None:
        return None
    return price.cost(usage)


class SpendTracker:
    """Tracks token usage and USD spend for one run directory."""

    def __init__(self, run_dir: Path) -> None:
        self.path = Path(run_dir) / "token_usage.jsonl"

    def record(
        self,
        *,
        call_id: str,
        backend: str,
        model: str | None,
        status: str,
        usage: TokenUsage,
    ) -> dict[str, Any]:
        """Append one versioned usage record to ``token_usage.jsonl`` and return it."""
        reported = usage.cost_usd
        estimated = None if usage.usage_missing else estimate_cost(model, usage)
        cost = reported if reported is not None else estimated
        price_unknown = cost is None and not usage.usage_missing
        entry: dict[str, Any] = {
            "call_id": call_id,
            "backend": backend,
            "model": model,
            "status": status,
            "input_tokens": int(usage.input_tokens),
            "output_tokens": int(usage.output_tokens),
            "cache_read_tokens": int(usage.cache_read_tokens),
            "cache_write_tokens": int(usage.cache_write_tokens),
            "reported_cost_usd": reported,
            "estimated_cost_usd": estimated,
            "cost_usd": cost,
            "price_unknown": price_unknown,
            "usage_missing": bool(usage.usage_missing),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        append_jsonl(self.path, entry)
        return entry

    def records(self) -> list[dict[str, Any]]:
        return read_jsonl(self.path)

    def summary(self) -> dict[str, Any]:
        """Cumulative token and cost summary across all recorded calls."""
        recs = self.records()
        inp = sum(int(r.get("input_tokens", 0)) for r in recs)
        out = sum(int(r.get("output_tokens", 0)) for r in recs)
        cr = sum(int(r.get("cache_read_tokens", 0)) for r in recs)
        cw = sum(int(r.get("cache_write_tokens", 0)) for r in recs)
        n_missing = sum(1 for r in recs if r.get("usage_missing"))
        n_unknown = sum(1 for r in recs if r.get("price_unknown"))
        known_costs = [float(r["cost_usd"]) for r in recs if r.get("cost_usd") is not None]
        return {
            "n_calls": len(recs),
            "n_calls_missing_usage": n_missing,
            "n_calls_unknown_price": n_unknown,
            "input_tokens": inp,
            "output_tokens": out,
            "cache_read_tokens": cr,
            "cache_write_tokens": cw,
            "total_tokens": inp + out + cr + cw,
            "total_cost_usd": round(sum(known_costs), 8),
            "cost_complete": n_missing == 0 and n_unknown == 0,
        }

    def check_budget(self, budget_usd: float | None) -> None:
        """Raise :class:`InfrastructureError` if cumulative spend has reached ``budget_usd``."""
        if budget_usd is None:
            return
        spent = self.summary()["total_cost_usd"]
        if spent >= budget_usd:
            raise InfrastructureError(
                f"run budget exceeded: spent ${spent:.4f} >= budget_usd=${budget_usd:.4f} "
                f"(see {self.path})"
            )
