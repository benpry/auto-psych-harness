"""Tests for structured limit/error/usage parsing and wait/retry helper (no message-text regexes)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from auto_psych_harness.agents import AccountLimit, AgentOutcome, TokenUsage
from auto_psych_harness.runtime.limits import (
    parse_agy_output,
    parse_claude_output,
    parse_codex_output,
    parse_opencode_output,
    run_with_limit_retries,
    seconds_until_reset,
)


def _ndjson(*events: dict) -> str:
    return "\n".join(json.dumps(e) for e in events) + "\n"


# ── Claude Code ────────────────────────────────────────────────────────────


def test_claude_usage_limit_detected_from_structured_fields_even_with_subtype_success():
    stdout = _ndjson(
        {
            "type": "result",
            "subtype": "success",
            "is_error": True,
            "api_error": "usage_limit_reached",
            "resets_at": "2026-12-09T05:00:00Z",
            "result": "Any arbitrary wording here",
            "total_cost_usd": 0.12,
            "usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_read_input_tokens": 500,
                "cache_creation_input_tokens": 50,
            },
        }
    )
    outcome = parse_claude_output(stdout, "", 0)
    assert outcome.status == "limit"
    assert outcome.limit == AccountLimit(waitable=True, resets_at="2026-12-09T05:00:00Z")
    assert outcome.usage == TokenUsage(
        input_tokens=100,
        output_tokens=20,
        cache_read_tokens=500,
        cache_write_tokens=50,
        cost_usd=0.12,
    )


def test_claude_rate_limit_event_with_epoch_resets_at():
    epoch = 1796800000
    stdout = _ndjson(
        {
            "type": "rate_limit_event",
            "rate_limit_info": {"status": "rejected", "resetsAt": epoch},
        },
        {"type": "result", "subtype": "success", "is_error": True, "result": "limit"},
    )
    outcome = parse_claude_output(stdout, "", 0)
    assert outcome.status == "limit"
    assert outcome.limit is not None and outcome.limit.waitable is True
    expected_iso = datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()
    assert outcome.limit.resets_at == expected_iso


def test_claude_transient_rate_limit_before_successful_result_is_completed():
    stdout = _ndjson(
        {
            "type": "rate_limit_event",
            "rate_limit_info": {"status": "rejected", "resetsAt": 1796800000},
        },
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "Recovered and wrote model.py",
            "usage": {"input_tokens": 25, "output_tokens": 10},
        },
    )
    outcome = parse_claude_output(stdout, "", 0)
    assert outcome.status == "completed"
    assert outcome.limit is None
    assert outcome.usage.input_tokens == 25


def test_claude_unrelated_error_after_recovery_does_not_surface_stale_limit():
    stdout = _ndjson(
        {
            "type": "rate_limit_event",
            "rate_limit_info": {"status": "rejected", "resetsAt": 1796800000},
        },
        {
            "type": "assistant",
            "message": {"usage": {"input_tokens": 25, "output_tokens": 10}},
        },
        {
            "type": "result",
            "subtype": "error_during_execution",
            "is_error": True,
            "result": "unrelated tool crash",
        },
    )
    outcome = parse_claude_output(stdout, "", 1)
    assert outcome.status == "error"
    assert outcome.limit is None


def test_claude_billing_error_is_non_waitable_limit():
    stdout = _ndjson(
        {
            "type": "result",
            "subtype": "error_during_execution",
            "is_error": True,
            "api_error": "billing_error",
            "result": "Credit balance is too low",
        }
    )
    outcome = parse_claude_output(stdout, "", 1)
    assert outcome.status == "limit"
    assert outcome.limit == AccountLimit(waitable=False, resets_at=None)


def test_claude_ordinary_message_discussing_limits_is_not_misclassified():
    stdout = _ndjson(
        {
            "type": "assistant",
            "message": {
                "content": [{"type": "text", "text": "You've hit your session limit · usage_limit_reached"}],
                "usage": {"input_tokens": 50, "output_tokens": 10},
            },
        },
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "Wrote model.py mentioning usage_limit_reached in a comment.",
            "usage": {"input_tokens": 50, "output_tokens": 10},
        },
    )
    outcome = parse_claude_output(stdout, "", 0)
    assert outcome.status == "completed"
    assert outcome.limit is None
    assert outcome.usage.input_tokens == 50


def test_claude_partial_usage_recovered_from_assistant_events_without_result():
    stdout = _ndjson(
        {"type": "assistant", "message": {"usage": {"input_tokens": 30, "output_tokens": 5}}},
        {"type": "assistant", "message": {"usage": {"input_tokens": 40, "output_tokens": 15}}},
    )
    outcome = parse_claude_output(stdout, "", 1)
    assert outcome.status == "error"
    assert outcome.usage.input_tokens == 70
    assert outcome.usage.output_tokens == 20


# ── Codex ──────────────────────────────────────────────────────────────────


def test_codex_completed_sums_turns_and_splits_cached_input():
    stdout = _ndjson(
        {
            "type": "item.completed",
            "item": {"type": "agent_message", "text": "rate_limit_exceeded is just a string in my prose"},
        },
        {
            "type": "turn.completed",
            "usage": {"input_tokens": 1000, "cached_input_tokens": 400, "output_tokens": 50},
        },
        {
            "type": "turn.completed",
            "usage": {"input_tokens": 500, "cached_input_tokens": 100, "output_tokens": 25},
        },
    )
    outcome = parse_codex_output(stdout, "", 0)
    assert outcome.status == "completed"
    assert outcome.usage == TokenUsage(input_tokens=1000, output_tokens=75, cache_read_tokens=500)


def test_codex_structured_rate_limit_and_quota_errors():
    stdout_rl = _ndjson(
        {
            "type": "turn.failed",
            "error": {
                "code": "rate_limit_exceeded",
                "status": 429,
                "resets_at": "2026-12-09T06:00:00Z",
                "message": "slow down",
            },
        }
    )
    out_rl = parse_codex_output(stdout_rl, "", 1)
    assert out_rl.status == "limit"
    assert out_rl.limit == AccountLimit(waitable=True, resets_at="2026-12-09T06:00:00Z")

    stdout_quota = _ndjson(
        {"type": "error", "code": "insufficient_quota", "message": "out of credits"}
    )
    out_q = parse_codex_output(stdout_quota, "", 1)
    assert out_q.status == "limit"
    assert out_q.limit == AccountLimit(waitable=False, resets_at=None)


@pytest.mark.parametrize(
    "event, waitable",
    [
        # Codex's own error events carry only a message (ThreadErrorEvent / TurnFailedEvent).
        ({"type": "error", "message": "You've hit your usage limit. Upgrade to Pro or try again later."}, True),
        ({"type": "turn.failed", "error": {"message": "Usage limit reached. You've reached your usage limit."}}, True),
        ({"type": "error", "message": "exceeded retry limit, last status: 429 Too Many Requests"}, True),
        ({"type": "turn.failed", "error": {"message": "Quota exceeded. Check your plan and billing details."}}, False),
        ({"type": "error", "message": "Your workspace is out of credits. Add credits to continue."}, False),
        ({"type": "error", "message": "You hit your spend cap set in your workspace."}, False),
    ],
)
def test_codex_message_only_limit_events_are_limits(event, waitable):
    out = parse_codex_output(_ndjson(event), "", 1)
    assert out.status == "limit", out
    assert out.limit is not None and out.limit.waitable is waitable


def test_codex_agent_prose_about_usage_limits_is_not_a_limit():
    stdout = _ndjson(
        {"type": "item.completed", "item": {"type": "agent_message", "text": "You've hit your usage limit."}},
        {"type": "error", "message": "stream disconnected before completion"},
    )
    assert parse_codex_output(stdout, "", 1).status == "error"


def test_codex_transient_error_before_turn_completed_succeeds_but_terminal_fails():
    transient = _ndjson(
        {"type": "error", "code": "rate_limit_exceeded", "status": 429, "message": "retrying"},
        {"type": "turn.completed", "usage": {"input_tokens": 120, "cached_input_tokens": 20, "output_tokens": 30}},
    )
    ok = parse_codex_output(transient, "", 0)
    assert ok.status == "completed"
    assert ok.limit is None
    assert ok.usage == TokenUsage(input_tokens=100, output_tokens=30, cache_read_tokens=20)

    # Non-zero exit still fails even if a turn completed earlier (and does not surface stale limit).
    rc1 = parse_codex_output(transient, "", 1)
    assert rc1.status == "error" and rc1.limit is None

    # Terminal error after turn.completed still fails even with returncode == 0.
    terminal = _ndjson(
        {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 10}},
        {"type": "turn.failed", "error": {"code": "rate_limit_exceeded", "status": 429, "message": "limit"}},
    )
    assert parse_codex_output(terminal, "", 0).status == "limit"

    # Unrelated terminal error after recovery does not surface stale limit.
    stale = _ndjson(
        {"type": "error", "code": "rate_limit_exceeded", "status": 429, "message": "retrying"},
        {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 10}},
        {"type": "turn.failed", "error": {"code": "internal_error", "message": "crash"}},
    )
    stale_out = parse_codex_output(stale, "", 1)
    assert stale_out.status == "error" and stale_out.limit is None

    # Error with no completion following still fails even with returncode == 0.
    only_err = _ndjson({"type": "error", "message": "boom"})
    assert parse_codex_output(only_err, "", 0).status == "error"


# ── Antigravity (agy) ──────────────────────────────────────────────────────


def test_agy_completed_and_structured_limit():
    ok_stdout = _ndjson(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "total_cost_usd": 0.04,
            "usage": {
                "input_tokens": 200,
                "output_tokens": 80,
                "cache_read_tokens": 100,
                "cache_write_tokens": 20,
            },
        }
    )
    ok = parse_agy_output(ok_stdout, "", 0)
    assert ok.status == "completed"
    assert ok.usage == TokenUsage(
        input_tokens=200, output_tokens=80, cache_read_tokens=100, cache_write_tokens=20, cost_usd=0.04
    )

    lim_stdout = _ndjson(
        {
            "type": "error",
            "code": "RESOURCE_EXHAUSTED",
            "status_code": 429,
            "resets_at": "2026-12-09T07:00:00Z",
            "message": "quota exceeded",
        }
    )
    lim = parse_agy_output(lim_stdout, "", 1)
    assert lim.status == "limit"
    assert lim.limit == AccountLimit(waitable=True, resets_at="2026-12-09T07:00:00Z")


def test_agy_transient_error_before_success_result_succeeds_but_terminal_fails():
    transient_result = _ndjson(
        {"type": "error", "code": "RESOURCE_EXHAUSTED", "status_code": 429, "message": "retrying"},
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "usage": {"input_tokens": 80, "output_tokens": 20},
        },
    )
    ok = parse_agy_output(transient_result, "", 0)
    assert ok.status == "completed"
    assert ok.limit is None
    assert ok.usage.input_tokens == 80

    # Transient error followed by final assistant output without a terminal error also succeeds.
    transient_assistant = _ndjson(
        {"type": "error", "message": "temporary glitch"},
        {"type": "assistant", "message": {"usage": {"input_tokens": 40, "output_tokens": 10}}},
    )
    ok_a = parse_agy_output(transient_assistant, "", 0)
    assert ok_a.status == "completed"
    assert ok_a.usage.input_tokens == 40

    # Non-zero exit still fails (without surfacing stale limit from recovered error).
    rc1 = parse_agy_output(transient_result, "", 1)
    assert rc1.status == "error" and rc1.limit is None

    # Error after result is terminal and still fails even with returncode == 0.
    terminal = _ndjson(
        {"type": "result", "subtype": "success", "is_error": False, "usage": {"input_tokens": 10, "output_tokens": 5}},
        {"type": "error", "code": "RESOURCE_EXHAUSTED", "status_code": 429, "message": "fatal"},
    )
    assert parse_agy_output(terminal, "", 0).status == "limit"

    # Unrelated is_error=True result after recovery returns error, not stale limit.
    stale = _ndjson(
        {"type": "error", "code": "RESOURCE_EXHAUSTED", "status_code": 429, "message": "retrying"},
        {"type": "assistant", "message": {"usage": {"input_tokens": 20, "output_tokens": 5}}},
        {"type": "result", "is_error": True, "result": "unrelated failure"},
    )
    stale_out = parse_agy_output(stale, "", 1)
    assert stale_out.status == "error" and stale_out.limit is None

    # Error alone without completion fails even with returncode == 0.
    only_err = _ndjson(
        {"type": "error", "code": "RESOURCE_EXHAUSTED", "status_code": 429, "message": "quota exceeded"}
    )
    assert parse_agy_output(only_err, "", 0).status == "limit"


# ── OpenCode ───────────────────────────────────────────────────────────────


def test_opencode_completed_and_structured_429_limit():
    ok_stdout = _ndjson(
        {
            "type": "step_finish",
            "part": {
                "tokens": {
                    "input": 100,
                    "output": 10,
                    "reasoning": 5,
                    "cache": {"read": 20, "write": 30},
                },
                "cost": 0.01,
            },
        },
        {
            "type": "step_finish",
            "part": {
                "tokens": {"input": 50, "output": 20, "reasoning": 0, "cache": {"read": 0, "write": 0}},
                "cost": 0.02,
            },
        },
    )
    ok = parse_opencode_output(ok_stdout, "", 0)
    assert ok.status == "completed"
    assert ok.usage == TokenUsage(
        input_tokens=150,
        output_tokens=35,
        cache_read_tokens=20,
        cache_write_tokens=30,
        cost_usd=pytest.approx(0.03),
    )

    lim_stdout = _ndjson(
        {
            "type": "error",
            "error": {
                "name": "APIError",
                "data": {"statusCode": 429, "isRetryable": True, "message": "too many requests"},
            },
        }
    )
    lim = parse_opencode_output(lim_stdout, "", 1)
    assert lim.status == "limit"
    assert lim.limit == AccountLimit(waitable=True, resets_at=None)

    auth_stdout = _ndjson(
        {
            "type": "error",
            "error": {"name": "APIError", "data": {"statusCode": 401, "message": "unauthorized"}},
        }
    )
    assert parse_opencode_output(auth_stdout, "", 1).status == "error"


def test_opencode_transient_error_before_step_finish_succeeds_but_terminal_fails():
    transient = _ndjson(
        {
            "type": "error",
            "error": {
                "name": "APIError",
                "data": {"statusCode": 429, "isRetryable": True, "message": "retrying"},
            },
        },
        {
            "type": "step_finish",
            "part": {
                "tokens": {"input": 60, "output": 15, "reasoning": 0, "cache": {"read": 0, "write": 0}},
                "cost": 0.01,
            },
        },
    )
    ok = parse_opencode_output(transient, "", 0)
    assert ok.status == "completed"
    assert ok.limit is None
    assert ok.usage.input_tokens == 60

    # Non-zero exit still fails (without surfacing stale limit from recovered error).
    rc1 = parse_opencode_output(transient, "", 1)
    assert rc1.status == "error" and rc1.limit is None

    # Terminal error after step_finish still fails even with returncode == 0.
    terminal = _ndjson(
        {
            "type": "step_finish",
            "part": {
                "tokens": {"input": 60, "output": 15, "reasoning": 0, "cache": {"read": 0, "write": 0}},
                "cost": 0.01,
            },
        },
        {
            "type": "error",
            "error": {
                "name": "APIError",
                "data": {"statusCode": 429, "isRetryable": True, "message": "fatal"},
            },
        },
    )
    assert parse_opencode_output(terminal, "", 0).status == "limit"

    # Unrelated terminal error after recovery returns error, not stale limit.
    stale = _ndjson(
        {
            "type": "error",
            "error": {"name": "APIError", "data": {"statusCode": 429, "isRetryable": True, "message": "retrying"}},
        },
        {
            "type": "step_finish",
            "part": {
                "tokens": {"input": 60, "output": 15, "reasoning": 0, "cache": {"read": 0, "write": 0}},
                "cost": 0.01,
            },
        },
        {
            "type": "error",
            "error": {"name": "APIError", "data": {"statusCode": 500, "message": "internal server error"}},
        },
    )
    stale_out = parse_opencode_output(stale, "", 1)
    assert stale_out.status == "error" and stale_out.limit is None

    # Error alone without completion fails even with returncode == 0.
    only_err = _ndjson(
        {
            "type": "error",
            "error": {"name": "APIError", "data": {"statusCode": 401, "message": "unauthorized"}},
        }
    )
    assert parse_opencode_output(only_err, "", 0).status == "error"


# ── Wait / retry helper ────────────────────────────────────────────────────


def test_run_with_limit_retries_waits_and_succeeds():
    base = datetime(2026, 12, 9, 4, 0, tzinfo=timezone.utc)
    resets = (base + timedelta(seconds=120)).isoformat()
    outcomes = iter(
        [
            AgentOutcome(status="limit", limit=AccountLimit(waitable=True, resets_at=resets)),
            AgentOutcome(status="completed", usage=TokenUsage(input_tokens=10, output_tokens=5)),
        ]
    )
    waits: list[float] = []
    final = run_with_limit_retries(
        lambda: next(outcomes),
        max_wait_s=600.0,
        margin_s=10.0,
        fallback_wait_s=60.0,
        sleep=waits.append,
        now=lambda: base,
    )
    assert final.status == "completed"
    assert waits == [pytest.approx(130.0)]


def test_run_with_limit_retries_refuses_wait_above_max_wait_or_non_waitable():
    base = datetime(2026, 12, 9, 4, 0, tzinfo=timezone.utc)
    far = (base + timedelta(hours=5)).isoformat()
    waits: list[float] = []
    out = run_with_limit_retries(
        lambda: AgentOutcome(status="limit", limit=AccountLimit(waitable=True, resets_at=far)),
        max_wait_s=600.0,
        sleep=waits.append,
        now=lambda: base,
    )
    assert out.status == "limit"
    assert waits == []

    non_waitable = run_with_limit_retries(
        lambda: AgentOutcome(status="limit", limit=AccountLimit(waitable=False, resets_at=None)),
        max_wait_s=600.0,
        sleep=waits.append,
        now=lambda: base,
    )
    assert non_waitable.status == "limit" and non_waitable.limit.waitable is False
    assert waits == []

    assert seconds_until_reset(AccountLimit(waitable=True, resets_at=None), fallback_s=45.0) == 45.0
