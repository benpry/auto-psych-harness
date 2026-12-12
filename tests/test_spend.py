"""Tests for spend tracking, model pricing, token_usage.jsonl, and budget_usd enforcement."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import replace

import pytest
from pyprojroot import here

from auto_psych_harness.agents import AgentOutcome, StubAgentBackend, TokenUsage
from auto_psych_harness.config import load_config
from auto_psych_harness.errors import InfrastructureError
from auto_psych_harness.loop import Run, run
from auto_psych_harness.records import SCHEMA_VERSION, read_json, read_jsonl
from auto_psych_harness.runtime import spend
from auto_psych_harness.runtime.spend import ModelPrice, SpendTracker, estimate_cost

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


@pytest.mark.parametrize(
    "model, price",
    [  # Anthropic's pricing page, 2026-12-11: input, output, cache read, 5-minute cache write
        ("claude-fable-5-2", (8.0, 40.0, 0.20, 10.0)),
        ("claude-opus-5-5", (4.0, 20.0, 0.20, 5.0)),
        ("claude-opus-5", (5.0, 25.0, 0.50, 6.25)),
        ("claude-opus-4-8", (5.0, 25.0, 0.50, 6.25)),
        ("claude-opus-4-7", (5.0, 25.0, 0.50, 6.25)),
        ("claude-opus-4-6", (5.0, 25.0, 0.50, 6.25)),
        ("claude-opus-4-5", (5.0, 25.0, 0.50, 6.25)),
        ("claude-sonnet-5-5", (2.0, 10.0, 0.10, 2.50)),
        ("claude-sonnet-5", (2.0, 10.0, 0.20, 2.50)),
        ("claude-sonnet-4-6", (3.0, 15.0, 0.30, 3.75)),
        ("claude-haiku-5-5", (0.10, 0.50, 0.01, 0.125)),
        ("claude-haiku-4-5", (1.0, 5.0, 0.10, 1.25)),
    ],
)
def test_current_claude_models_have_their_published_prices(model, price):
    assert spend.lookup_price(model) == ModelPrice(*price)


@pytest.mark.parametrize(
    "alias, model",
    [("sonnet", "claude-sonnet-5-5"), ("opus", "claude-opus-5-5"), ("best", "claude-opus-5-5"),
     ("haiku", "claude-haiku-5-5"), ("fable", "claude-fable-5-2"),
     ("sonnet[1m]", "claude-sonnet-5-5"), ("opus[1m]", "claude-opus-5-5")],
)
def test_claude_code_model_aliases_are_priced_as_the_models_they_resolve_to(alias, model):
    assert spend.lookup_price(alias) == spend.lookup_price(model)
    spend.require_priced_model("claude_code", alias, budget_usd=5.0, max_call_usd=1.0)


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
    tracker.check_budget(3.0)  # $1.50 spent + $1.50 for the next call fits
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

    # The first call spends $0.30. A second call, estimated at the costliest call so far
    # ($0.30), would bring the total to $0.60 > $0.50, so it must NOT launch.
    assert len(backend.calls) == 1
    usage_rows = read_jsonl(cfg.run_dir / "token_usage.jsonl")
    assert len(usage_rows) == 1
    manifest = read_json(cfg.run_dir / "run.json")
    assert manifest["spend"]["n_calls"] == 1
    assert manifest["spend"]["total_cost_usd"] == pytest.approx(0.30)
    assert manifest["spend"]["total_tokens"] == 1200


def test_require_priced_model_refuses_a_budgeted_run_on_an_unpriced_model():
    """With a budget, a model without a known price would count as $0, so the run must not start."""
    with pytest.raises(ValueError, match="gemini-4-neon-high"):
        spend.require_priced_model("agy", "gemini-4-neon-high", budget_usd=5.0)
    with pytest.raises(ValueError, match="price"):
        spend.require_priced_model("claude_code", None, budget_usd=5.0)  # the CLI's default model
    spend.require_priced_model("agy", "gemini-4-neon-high", budget_usd=None)  # no budget, nothing to enforce
    spend.require_priced_model("stub", None, budget_usd=5.0)  # stub agents cost nothing
    spend.require_priced_model("claude_code", "claude-sonnet-4-6", budget_usd=5.0, max_call_usd=1.0)
    spend.require_priced_model(
        "agy", "gemini-4-neon-high", budget_usd=5.0,
        prices={"gemini-4-neon-high": ModelPrice(2.0, 12.0)}, max_call_usd=1.0,
    )


def test_a_budgeted_real_agent_needs_a_per_call_cost_bound():
    """Until a call has cost something, the budget's estimate of the next call is max_call_usd."""
    with pytest.raises(ValueError, match="max_call_usd"):
        spend.require_priced_model("claude_code", "claude-sonnet-4-6", budget_usd=5.0)
    spend.require_priced_model("stub", None, budget_usd=5.0)
    spend.require_priced_model("claude_code", "claude-sonnet-4-6", budget_usd=None)


def test_the_first_call_is_estimated_at_max_call_usd(tmp_path):
    tracker = SpendTracker(tmp_path)
    with pytest.raises(InfrastructureError, match="budget"):
        tracker.check_budget(1.0, max_call_usd=2.0)
    tracker.check_budget(1.0, max_call_usd=0.5)


def test_calls_that_report_no_usage_are_charged_max_call_usd(tmp_path):
    tracker = SpendTracker(tmp_path)
    _record_cost(tracker, "c1", missing=True)  # a timeout, say
    _record_cost(tracker, "c2", missing=True)
    tracker.check_budget(1.0, max_call_usd=0.3)  # $0.60 + $0.30 fits
    _record_cost(tracker, "c3", missing=True)
    with pytest.raises(InfrastructureError, match="budget"):
        tracker.check_budget(1.0, max_call_usd=0.3)  # $0.90 + $0.30 does not
    with pytest.raises(InfrastructureError, match="budget"):
        tracker.check_budget(0.0035, max_call_usd=0.001)  # never counted as $0


def test_spend_tracker_prices_unlisted_models_from_config_prices(tmp_path):
    tracker = SpendTracker(tmp_path, prices={"gemini-4-neon-high": ModelPrice(2.0, 12.0)})
    entry = tracker.record(
        call_id="round_001/slot_0",
        backend="agy",
        model="gemini-4-neon-high",
        status="completed",
        usage=TokenUsage(input_tokens=1_000_000, output_tokens=0),
    )
    assert entry["cost_usd"] == pytest.approx(2.0)
    assert entry["price_unknown"] is False


def _record_cost(tracker, call_id, cost=None, missing=False):
    tracker.record(
        call_id=call_id,
        backend="claude_code",
        model="claude-sonnet-4-6",
        status="completed",
        usage=TokenUsage(cost_usd=cost, usage_missing=missing),
    )


def test_check_budget_stops_before_a_call_that_would_overshoot(tmp_path):
    tracker = SpendTracker(tmp_path)
    _record_cost(tracker, "c1", 0.30)
    tracker.check_budget(0.70)  # $0.30 + $0.30 estimate fits
    _record_cost(tracker, "c2", 0.30)
    with pytest.raises(InfrastructureError, match="budget"):
        tracker.check_budget(0.70)  # $0.60 + $0.30 estimate does not


def test_check_budget_counts_a_call_of_unknown_cost_at_the_estimate(tmp_path):
    tracker = SpendTracker(tmp_path)
    _record_cost(tracker, "c1", 0.40)
    _record_cost(tracker, "c2", missing=True)  # the CLI reported no usage
    # $0.40 + $0.40 (unknown call, at the estimate) + $0.40 (next call) = $1.20.
    with pytest.raises(InfrastructureError, match="budget"):
        tracker.check_budget(1.0)
    tracker.check_budget(1.25)


def _real_agent_cfg(tmp_path, allow_api_billing=False, **changes):
    base = load_config(TOY / "config.yaml")
    agent = replace(base.agent, backend="agy", model="gemini-4-neon-high", options={},
                    allow_api_billing=allow_api_billing)
    return replace(base, run_dir=tmp_path / "run", agent=agent, **changes)


def test_a_budgeted_run_on_an_unpriced_model_is_refused_before_it_starts(tmp_path):
    cfg = _real_agent_cfg(tmp_path, budget_usd=5.0, allow_agent_network_on_macos=True, max_call_usd=1.0,
                          prices={"other-model": {"input_per_m": 1.0, "output_per_m": 2.0}})
    with pytest.raises(ValueError, match="gemini-4-neon-high"):
        Run(cfg, backend=None)
    assert not cfg.run_dir.exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="the macOS agent network refusal")
def test_a_real_agent_on_macos_is_refused_without_the_network_opt_in(tmp_path):
    with pytest.raises(ValueError, match="allow_agent_network_on_macos"):
        Run(_real_agent_cfg(tmp_path), backend=None)
    assert not (tmp_path / "run").exists()


def test_a_codex_run_on_an_api_key_login_is_refused_before_it_starts(tmp_path, monkeypatch):
    codex_home = tmp_path / "codex_home"
    codex_home.mkdir()
    (codex_home / "auth.json").write_text('{"auth_mode": "apikey", "OPENAI_API_KEY": "sk-dummy"}')
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    cfg = _real_agent_cfg(tmp_path, allow_agent_network_on_macos=True)
    cfg = replace(cfg, agent=replace(cfg.agent, backend="codex", model="gpt-5"))
    with pytest.raises(ValueError, match="allow_api_billing"):
        Run(cfg, backend=None)
    assert not cfg.run_dir.exists()
    assert (codex_home / "auth.json").exists()


def test_a_codex_run_whose_extra_args_override_the_chatgpt_login_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))  # no auth.json
    cfg = _real_agent_cfg(tmp_path, allow_agent_network_on_macos=True)
    agent = replace(cfg.agent, backend="codex", model="gpt-5",
                    options={"extra_args": ["-c", 'forced_login_method="api"']})
    with pytest.raises(ValueError, match="extra_args"):
        Run(replace(cfg, agent=agent), backend=None)
    assert not cfg.run_dir.exists()


def test_agent_options_cannot_opt_in_to_api_billing(tmp_path):
    """Only ``agent.allow_api_billing`` opts in; the same key in ``agent.options`` does not."""
    cfg = _real_agent_cfg(tmp_path, allow_agent_network_on_macos=True)
    opencode = replace(cfg.agent, backend="opencode", options={"allow_api_billing": True})
    with pytest.raises(ValueError, match="allow_api_billing"):
        Run(replace(cfg, agent=opencode), backend=None)
    assert not cfg.run_dir.exists()


@pytest.mark.slow
def test_agent_options_cannot_hand_the_backend_api_billing(tmp_path):
    cfg = _real_agent_cfg(tmp_path, allow_agent_network_on_macos=True)
    cfg = replace(cfg, agent=replace(cfg.agent, options={"allow_api_billing": True}))
    with pytest.warns(UserWarning) if sys.platform == "darwin" else _no_warning():
        opened = Run(cfg, backend=None)
    assert opened.backend.allow_api_billing is False


def test_an_opencode_run_without_the_api_billing_opt_in_is_refused_before_it_starts(tmp_path):
    cfg = _real_agent_cfg(tmp_path, allow_agent_network_on_macos=True)
    cfg = replace(cfg, agent=replace(cfg.agent, backend="opencode"))
    with pytest.raises(ValueError, match="allow_api_billing"):
        Run(cfg, backend=None)
    assert not cfg.run_dir.exists()


@pytest.mark.slow
def test_the_run_prices_calls_from_the_config_and_records_the_agent_network_policy(tmp_path):
    prices = {"gemini-4-neon-high": {"input_per_m": 2.0, "output_per_m": 12.0}}
    with pytest.warns(UserWarning) if sys.platform == "darwin" else _no_warning():
        opened = Run(_real_agent_cfg(tmp_path, budget_usd=5.0, allow_agent_network_on_macos=True,
                                     max_call_usd=1.0, prices=prices), backend=None)
    assert opened.spend.prices == {"gemini-4-neon-high": ModelPrice(2.0, 12.0)}
    record = read_json(tmp_path / "run/run.json")["agent_network"]
    assert record == {"platform": sys.platform, "allow_agent_network_on_macos": True,
                      "agent_network_unenforceable": sys.platform == "darwin"}
    stub = Run(replace(load_config(TOY / "config.yaml"), run_dir=tmp_path / "stub"), backend=None)
    assert read_json(tmp_path / "stub/run.json")["agent_network"]["agent_network_unenforceable"] is False
    assert stub.spend.prices == {}


@pytest.mark.slow
@pytest.mark.parametrize("allow_api_billing", [False, True])
def test_the_run_hands_the_api_billing_opt_in_to_the_backend(tmp_path, allow_api_billing):
    with pytest.warns(UserWarning) if sys.platform == "darwin" else _no_warning():
        opened = Run(_real_agent_cfg(tmp_path, allow_api_billing=allow_api_billing,
                                     allow_agent_network_on_macos=True), backend=None)
    assert opened.backend.allow_api_billing is allow_api_billing


def test_a_budgeted_run_billing_an_api_still_needs_a_priced_model_and_max_call_usd(tmp_path):
    """With ``allow_api_billing`` calls cost real money: the fail-closed budget guard stays."""
    cfg = _real_agent_cfg(tmp_path, allow_api_billing=True, budget_usd=5.0, allow_agent_network_on_macos=True,
                          max_call_usd=1.0)
    with pytest.raises(ValueError, match="gemini-4-neon-high"):
        Run(cfg, backend=None)
    prices = {"gemini-4-neon-high": {"input_per_m": 2.0, "output_per_m": 12.0}}
    with pytest.raises(ValueError, match="max_call_usd"):
        Run(replace(cfg, max_call_usd=None, prices=prices), backend=None)
    assert not cfg.run_dir.exists()


@pytest.mark.slow
@pytest.mark.parametrize("budget", [False, True])
def test_a_subscription_codex_run_that_reports_no_cost_works_with_and_without_a_budget(tmp_path, monkeypatch, budget):
    """codex reports tokens but no cost. Without a budget an unpriced model's calls are recorded
    as of unknown cost; with one, the API-equivalent cost comes from the model's price."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")  # not passed on: no allow_api_billing
    codex_home = tmp_path / "codex_home"
    codex_home.mkdir()
    (codex_home / "auth.json").write_text('{"auth_mode": "chatgpt", "tokens": {}}')
    monkeypatch.setenv("CODEX_HOME", str(codex_home))  # a ChatGPT login, not the host's
    fake = tmp_path / "bin" / "codex"
    fake.parent.mkdir()
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, os, shutil, sys\n"
        "sys.stdin.read()\n"
        "assert 'OPENAI_API_KEY' not in os.environ\n"
        "assert 'forced_login_method=\"chatgpt\"' in sys.argv\n"
        f"shutil.copyfile({str(TOY / 'proposals/true_model.py')!r}, 'model.py')\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 1000, 'output_tokens': 100}}))\n"
    )
    fake.chmod(0o755)
    base = load_config(TOY / "config.yaml")
    agent = replace(base.agent, backend="codex", model="gpt-5" if budget else None,
                    options={"binary": str(fake), "sandbox": False})
    cfg = replace(base, run_dir=tmp_path / "run", agent=agent, rounds=1, slots=1, sandbox=False,
                  allow_agent_network_on_macos=True,
                  **({"budget_usd": 5.0, "max_call_usd": 1.0} if budget else {}))
    with pytest.warns(UserWarning) if sys.platform == "darwin" else _no_warning():
        run(cfg)
    (record,) = read_jsonl(cfg.run_dir / "token_usage.jsonl")
    assert record["status"] == "completed" and record["input_tokens"] == 1000
    if budget:
        assert record["cost_usd"] == pytest.approx(1000 * 1.25e-6 + 100 * 10e-6)
    else:
        assert record["cost_usd"] is None and record["price_unknown"] is True


def _no_warning():
    import contextlib

    return contextlib.nullcontext()


def test_a_budgeted_real_agent_without_max_call_usd_is_refused_before_it_starts(tmp_path):
    prices = {"gemini-4-neon-high": {"input_per_m": 2.0, "output_per_m": 12.0}}
    cfg = _real_agent_cfg(tmp_path, budget_usd=5.0, allow_agent_network_on_macos=True, prices=prices)
    with pytest.raises(ValueError, match="max_call_usd"):
        Run(cfg, backend=None)
    assert not cfg.run_dir.exists()


@pytest.mark.slow
def test_the_loop_estimates_the_first_call_at_max_call_usd(tmp_path):
    base = load_config(TOY / "config.yaml")
    cfg = replace(base, run_dir=tmp_path / "run", budget_usd=0.50, max_call_usd=0.60)
    backend = PricedStubBackend(StubAgentBackend(cfg.agent.options["proposals"]), cost_per_call=0.01)
    with pytest.raises(InfrastructureError, match="budget"):
        run(cfg, backend=backend)
    assert backend.calls == []


def test_a_free_call_does_not_lower_the_estimate_below_max_call_usd(tmp_path):
    """One $0 call and two timeouts: $0.80 spent; the next call, at least $0.40, passes $1."""
    tracker = SpendTracker(tmp_path)
    _record_cost(tracker, "c1", 0.0)
    _record_cost(tracker, "c2", missing=True)
    _record_cost(tracker, "c3", missing=True)
    with pytest.raises(InfrastructureError, match="budget"):
        tracker.check_budget(1.0, max_call_usd=0.4)


class ConcurrencyRecordingBackend(PricedStubBackend):
    """A priced stub whose calls take a moment, recording how many run at once."""

    def __init__(self, inner: StubAgentBackend, cost_per_call: float) -> None:
        super().__init__(inner, cost_per_call)
        self.lock = threading.Lock()
        self.in_flight = 0
        self.completed = 0
        self.max_in_flight_before_first_completion = 0

    def run(self, call):
        with self.lock:
            self.in_flight += 1
            if self.completed == 0:
                self.max_in_flight_before_first_completion = max(
                    self.max_in_flight_before_first_completion, self.in_flight)
        time.sleep(0.3)
        try:
            return super().run(call)
        finally:
            with self.lock:
                self.in_flight -= 1
                self.completed += 1


@pytest.mark.slow
def test_parallel_slots_with_a_budget_and_no_max_call_usd_never_overshoot(tmp_path):
    base = load_config(TOY / "config.yaml")
    # Four slots: after the first call, three would launch at once without the reservations.
    cfg = replace(base, run_dir=tmp_path / "run", budget_usd=1.00, max_call_usd=None, parallel_slots=True, slots=4)
    backend = ConcurrencyRecordingBackend(StubAgentBackend(cfg.agent.options["proposals"]), cost_per_call=0.30)

    with pytest.raises(InfrastructureError, match="budget"):
        run(cfg, backend=backend)

    # No cost is known until a call completes, so the first call runs alone.
    assert backend.max_in_flight_before_first_completion == 1
    # Once $0.30 is known, every launch reserves $0.30: reserved plus spent stays within the budget.
    spent = read_json(cfg.run_dir / "run.json")["spend"]["total_cost_usd"]
    assert spent <= cfg.budget_usd
    assert len(backend.calls) == 3
