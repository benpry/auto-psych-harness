"""Per-call token usage logging, cost estimation, and budget enforcement.

Every agent call appends one versioned (``schema_version: 1``) JSONL record to
``<run_dir>/token_usage.jsonl`` via :func:`auto_psych_harness.records.append_jsonl`.
When a CLI reports ``cost_usd`` directly, that reported value is used;
otherwise the cost is estimated from the run's own ``prices`` (if given) and then
:data:`MODEL_PRICES`. Unknown models are explicitly flagged with
``price_unknown: True`` and ``cost_usd: None`` rather than silently recorded as ``$0``.
Claude Code's model aliases (``sonnet``, ``opus``, ``haiku``, ``fable``, ``best``, with or
without ``[1m]``) are priced as the models they resolve to (:data:`CLAUDE_CODE_ALIASES`).
On subscription logins (the default; ``agent.allow_api_billing`` off) nothing is charged, and
costs and budgets are API-equivalent usage: what the calls would cost on the API.

Budgets fail closed. :func:`require_priced_model` refuses to start a budgeted run
whose real agent model has no known price or that sets no ``max_call_usd`` (a bound
on one call's cost). :meth:`SpendTracker.check_budget` stops new calls once the spend
so far, plus an estimate of the next call (the larger of ``max_call_usd`` and the
costliest call so far), would exceed the budget; a call whose
cost is unknown (no usage reported, as after a timeout) is charged ``max_call_usd``.
A call already running is never stopped, so the one in-flight call can still
overshoot the budget if it costs more than its estimate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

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
    # Anthropic Claude: first-party prices from platform.claude.com/docs/en/about-claude/pricing
    # (2026-12-11); cache writes at the 5-minute rate. Haiku 5.5 at its price for prompts up
    # to 100K tokens (longer prompts cost 5x).
    "claude-fable-5-2": ModelPrice(8.0, 40.0, 0.2, 10.0),
    "claude-opus-5-5": ModelPrice(4.0, 20.0, 0.2, 5.0),
    "claude-opus-5": ModelPrice(5.0, 25.0, 0.5, 6.25),
    "claude-opus-4-8": ModelPrice(5.0, 25.0, 0.5, 6.25),
    "claude-opus-4-7": ModelPrice(5.0, 25.0, 0.5, 6.25),
    "claude-opus-4-6": ModelPrice(5.0, 25.0, 0.5, 6.25),
    "claude-opus-4-5": ModelPrice(5.0, 25.0, 0.5, 6.25),
    "claude-opus-4-1": ModelPrice(15.0, 75.0, 1.5, 18.75),
    "claude-opus-4": ModelPrice(15.0, 75.0, 1.5, 18.75),
    "claude-sonnet-5-5": ModelPrice(2.0, 10.0, 0.1, 2.5),
    "claude-sonnet-5": ModelPrice(2.0, 10.0, 0.2, 2.5),
    "claude-sonnet-4-6": ModelPrice(3.0, 15.0, 0.3, 3.75),
    "claude-sonnet-4-5": ModelPrice(3.0, 15.0, 0.3, 3.75),
    "claude-sonnet-4": ModelPrice(3.0, 15.0, 0.3, 3.75),
    "claude-haiku-5-5": ModelPrice(0.1, 0.5, 0.01, 0.125),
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


# What Claude Code's aliases resolve to on a subscription or the Anthropic API
# (code.claude.com/docs/en/model-config, 2026-12-11). They move to newer models over time;
# name a model ID in the run config to pin one.
CLAUDE_CODE_ALIASES: dict[str, str] = {
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
    "best": "claude-opus-5-5",
    "haiku": "claude-haiku-5-5",
    "fable": "claude-fable-5-2",
}


def _normalize_model(model: str) -> str:
    """Lower-case ``model`` and drop a provider prefix, a date suffix and Claude Code's
    ``[1m]`` suffix; a Claude Code alias becomes the model ID it resolves to."""
    name = model.strip().lower().removesuffix("[1m]")
    if "/" in name:
        name = name.rsplit("/", 1)[1]
    name = _DATE_SUFFIX.sub("", name)
    return CLAUDE_CODE_ALIASES.get(name, name)


def lookup_price(model: str | None, prices: Mapping[str, ModelPrice] | None = None) -> ModelPrice | None:
    """Return the :class:`ModelPrice` for ``model`` from ``prices`` (the run's own, by
    model name) or else :data:`MODEL_PRICES`, or ``None`` if unknown. A Claude Code alias
    (:data:`CLAUDE_CODE_ALIASES`) is priced as the model it resolves to."""
    if not model:
        return None
    normalized = _normalize_model(model)
    own = {_normalize_model(name): price for name, price in (prices or {}).items()}
    if normalized in own:
        return own[normalized]
    if normalized in MODEL_PRICES:
        return MODEL_PRICES[normalized]
    # Prefix match for dated/suffixed variants (longest match wins).
    for key in sorted(MODEL_PRICES, key=len, reverse=True):
        if normalized.startswith(f"{key}-") or normalized.startswith(f"{key}:"):
            return MODEL_PRICES[key]
    return None


def estimate_cost(
    model: str | None, usage: TokenUsage, prices: Mapping[str, ModelPrice] | None = None
) -> float | None:
    """Estimate USD cost for ``usage`` under ``model``, or ``None`` if model price is unknown."""
    price = lookup_price(model, prices)
    if price is None:
        return None
    return price.cost(usage)


def require_priced_model(
    backend: str,
    model: str | None,
    budget_usd: float | None,
    prices: Mapping[str, ModelPrice] | None = None,
    max_call_usd: float | None = None,
) -> None:
    """Raise ``ValueError`` if a run with ``budget_usd`` set would call a real agent whose
    ``model`` has no known price (in ``prices`` or :data:`MODEL_PRICES`), or without
    ``max_call_usd``, the estimate of a call before any has cost something and the charge
    for a call that reports no usage; either way calls would count as $0. ``model=None``
    (the CLI's default model) has no known price. Stub agents and runs without a budget
    pass."""
    if budget_usd is None or backend == "stub":
        return
    if lookup_price(model, prices) is None:
        raise ValueError(
            f"budget_usd is set but agent model {model!r} has no known price, so its calls would "
            f"count as $0; name a priced model or give its price in the run config's prices"
        )
    if max_call_usd is None:
        raise ValueError(
            "budget_usd is set but max_call_usd is not: set it to the most one agent call may "
            "cost, the estimate before any call has a cost and the charge for calls without usage"
        )


class SpendTracker:
    """Tracks token usage and USD spend for one run directory."""

    def __init__(self, run_dir: Path, prices: Mapping[str, ModelPrice] | None = None) -> None:
        self.path = Path(run_dir) / "token_usage.jsonl"
        self.prices = dict(prices or {})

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
        estimated = None if usage.usage_missing else estimate_cost(model, usage, self.prices)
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

    def check_budget(self, budget_usd: float | None, max_call_usd: float | None = None) -> None:
        """Raise :class:`InfrastructureError` unless one more call fits in ``budget_usd``.

        The next call is estimated at the larger of ``max_call_usd`` and the costliest
        recorded call. Each recorded call of unknown cost (no usage reported,
        or no price) is charged ``max_call_usd`` (without it, the estimate). A call is
        refused when ``spent + estimate`` would exceed the budget. The call that is then
        allowed can still overshoot: its cost is known only once it ends."""
        if budget_usd is None:
            return
        costs = [r.get("cost_usd") for r in self.records()]
        known = [float(c) for c in costs if c is not None]
        estimate = max([max_call_usd or 0.0, *known])
        unknown_charge = estimate if max_call_usd is None else max_call_usd
        spent = sum(known) + unknown_charge * (len(costs) - len(known))
        if spent + estimate > budget_usd:
            raise InfrastructureError(
                f"run budget exceeded: spent ${spent:.4f} plus ${estimate:.4f} for the next call "
                f"would pass budget_usd=${budget_usd:.4f} (see {self.path})"
            )
