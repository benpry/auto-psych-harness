"""Tests for spend tracking, model pricing, token_usage.jsonl, and budget_usd enforcement."""

from __future__ import annotations

from dataclasses import replace

import pytest
from pyprojroot import here

from auto_psych_harness.agents import AgentOutcome, StubAgentBackend, TokenUsage
from auto_psych_harness.config import load_config
from auto_psych_harness.errors import InfrastructureError
from auto_psych_harness.loop import run
from auto_psych_harness.records import SCHEMA_VERSION, read_json, read_jsonl
from auto_psych_harness.runtime.spend import SpendTracker, estimate_cost

TOY = here("examples/toy_binary")


def test_estimate_cost_for_known_models_and_provider_prefixes():
    usage = TokenUsage(
        input_tokens=1_000_000,
        output_tokens=100_000,
        cache_read_tokens=500_000,
        cache_write_tokens=200_000,
    )
    cost = estimate_cost("claude-sonnet-4-6", usage)
    assert cost is not None and cost > 0
    # Provider prefix and date suffix normalize to the same model price.
    assert estimate_cost("anthropic/claude-sonnet-4-6", usage) == pytest.approx(cost)
    assert estimate_cost("claude-sonnet-4-6-20260101", usage) == pytest.approx(cost)
    # Gemini and OpenAI models also resolve.
    assert estimate_cost("google/gemini-2.5-pro", usage) is not None
    assert estimate_cost("gpt-5", usage) is not None


def test_estimate_cost_returns_none_for_unknown_model_never_silent_zero():
    usage = TokenUsage(input_tokens=50_000, output_tokens=10_000)
    assert estimate_cost("mystery-model-9000", usage) is None
    assert estimate_cost(None, usage) is None


def test_spend_tracker_logs_versioned_jsonl_and_summarizes(tmp_path):
    tracker = SpendTracker(tmp_path)
    tracker.record(
        call_id="round_001/slot_0",
        backend="claude_code",
        model="claude-sonnet-4-6",
        status="completed",
        usage=TokenUsage(input_tokens=100_000, output_tokens=10_000, cache_read_tokens=50_000),
    )
    tracker.record(
        call_id="round_001/slot_1",
        backend="opencode",
        model="unknown-custom-model",
        status="completed",
        usage=TokenUsage(input_tokens=1_000, output_tokens=500),
    )
    tracker.record(
        call_id="round_001/slot_2",
        backend="claude_code",
        model="claude-sonnet-4-6",
        status="timeout",
        usage=TokenUsage(input_tokens=20_000, output_tokens=2_000, cost_usd=0.25),
    )

    records = read_jsonl(tmp_path / "token_usage.jsonl")
    assert len(records) == 3
    assert all(r["schema_version"] == SCHEMA_VERSION for r in records)
    assert records[0]["price_unknown"] is False
    assert records[0]["cost_usd"] is not None and records[0]["cost_usd"] > 0
    assert records[1]["price_unknown"] is True
    assert records[1]["cost_usd"] is None
    # Reported cost takes precedence over estimated cost.
    assert records[2]["reported_cost_usd"] == pytest.approx(0.25)
    assert records[2]["cost_usd"] == pytest.approx(0.25)

    summary = tracker.summary()
    assert summary["n_calls"] == 3
    assert summary["n_calls_unknown_price"] == 1
    assert summary["cost_complete"] is False
    assert summary["input_tokens"] == 121_000
    assert summary["output_tokens"] == 12_500
    assert summary["cache_read_tokens"] == 50_000
    assert summary["total_tokens"] == 183_500
    assert summary["total_cost_usd"] == pytest.approx(records[0]["cost_usd"] + 0.25)


def test_spend_tracker_check_budget_raises_when_ceiling_reached(tmp_path):
    tracker = SpendTracker(tmp_path)
    tracker.record(
        call_id="round_001/slot_0",
        backend="claude_code",
        model="claude-sonnet-4-6",
        status="completed",
        usage=TokenUsage(input_tokens=10_000, output_tokens=1_000, cost_usd=1.50),
    )
    tracker.check_budget(2.0)  # under budget
    tracker.check_budget(None)  # unlimited
    with pytest.raises(InfrastructureError, match="budget"):
        tracker.check_budget(1.50)
    with pytest.raises(InfrastructureError, match="budget"):
        tracker.check_budget(1.00)


class PricedStubBackend:
    name = "priced_stub"

    def __init__(self, inner: StubAgentBackend, cost_per_call: float) -> None:
        self.inner = inner
        self.cost_per_call = cost_per_call
        self.calls: list[str] = []

    def run(self, call):
        self.calls.append(call.call_id)
        self.inner.run(call)
        return AgentOutcome(
            status="completed",
            usage=TokenUsage(input_tokens=1000, output_tokens=200, cost_usd=self.cost_per_call),
        )


@pytest.mark.slow
def test_loop_records_spend_in_jsonl_and_run_json_and_enforces_budget(tmp_path):
    base = load_config(TOY / "config.yaml")
    cfg = replace(base, run_dir=tmp_path / "run", budget_usd=0.50)
    backend = PricedStubBackend(StubAgentBackend(cfg.agent.options["proposals"]), cost_per_call=0.30)

    with pytest.raises(InfrastructureError, match="budget"):
        run(cfg, backend=backend)

    # First call spends $0.30 (< $0.50), second call spends $0.30 (total $0.60 >= $0.50),
    # third call must NOT launch.
    assert len(backend.calls) == 2
    usage_rows = read_jsonl(cfg.run_dir / "token_usage.jsonl")
    assert len(usage_rows) == 2
    manifest = read_json(cfg.run_dir / "run.json")
    assert manifest["spend"]["n_calls"] == 2
    assert manifest["spend"]["total_cost_usd"] == pytest.approx(0.60)
    assert manifest["spend"]["total_tokens"] == 2400
