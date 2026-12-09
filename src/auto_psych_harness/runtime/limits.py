"""Structured parsing of CLI agent events (usage, limits, errors) and wait/retry helper.

Account limits, rate limits, billing errors, and token usage are read strictly
from structured JSON fields emitted by each CLI (``claude_code``, ``codex``,
``agy``, ``opencode``), never from regexes over assistant prose or result
message text. The one exception is Codex, whose error events carry only a
message: there the CLI's own fixed limit messages are matched, in error events only.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from auto_psych_harness.agents import AccountLimit, AgentOutcome, TokenUsage

WAITABLE_ERROR_CODES = frozenset(
    {
        "usage_limit_reached",
        "usage_limit_exceeded",
        "rate_limit_error",
        "rate_limit_exceeded",
        "overloaded_error",
        "overloaded",
        "too_many_requests",
        "resource_exhausted",
        "quota_exceeded",
        "ratelimiterror",
    }
)
NON_WAITABLE_ERROR_CODES = frozenset(
    {
        "billing_error",
        "insufficient_credits",
        "insufficient_quota",
        "billing_hard_limit_reached",
        "credit_balance_too_low",
        "quota_hard_limit",
    }
)
WAITABLE_HTTP_STATUSES = frozenset({429, 529})

# Codex's exec error events (``{"type": "error", "message": ...}`` and ``turn.failed`` with
# ``error.message``) carry no code, only the CLI's own fixed error text. These prefixes of
# that text mark limits; they are matched only in those error events, never in agent prose.
CODEX_LIMIT_MESSAGES: tuple[tuple[str, bool], ...] = (
    ("you've hit your usage limit", True),
    ("usage limit reached", True),
    ("exceeded retry limit, last status: 429", True),
    ("quota exceeded", False),
    ("your workspace is out of credits", False),
    ("you're out of credits", False),
    ("you hit your spend cap", False),
)


def _iter_events(stdout: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            events.append(obj)
    return events


def _normalize_resets_at(value: Any, *, now: datetime | None = None) -> str | None:
    """Convert an ISO string, unix epoch (int/float), or relative seconds into ISO-8601 UTC."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, (int, float)):
        # Epoch seconds (> 1e9) vs epoch milliseconds (> 1e12).
        num = float(value)
        if num > 1e12:
            num /= 1000.0
        if num > 1e9:
            return datetime.fromtimestamp(num, tz=timezone.utc).isoformat()
        # Otherwise treat as relative seconds from now.
        base = now or datetime.now(timezone.utc)
        return (base + timedelta(seconds=max(0.0, num))).isoformat()
    return None


def _extract_resets_at(*mappings: Any) -> str | None:
    for m in mappings:
        if not isinstance(m, dict):
            continue
        for key in ("resets_at", "resetsAt", "reset_at", "resetAt", "retry_after", "retry_after_seconds", "resets_in_seconds"):
            if key in m and m[key] is not None:
                parsed = _normalize_resets_at(m[key])
                if parsed is not None:
                    return parsed
    return None


def _classify_structured_error(*mappings: Any) -> AccountLimit | None:
    """Inspect structured error fields across dicts; return AccountLimit if rate/usage/billing limit."""
    codes: list[str] = []
    statuses: list[int] = []
    explicit_retryable: bool | None = None

    for m in mappings:
        if not isinstance(m, dict):
            continue
        for key in ("api_error", "error_code", "error_type", "code", "type", "reason", "name"):
            val = m.get(key)
            if isinstance(val, str) and val.strip():
                codes.append(val.strip().lower())
        for key in ("status", "status_code", "statusCode", "http_status", "httpStatus"):
            val = m.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                statuses.append(val)
        for key in ("retryable", "isRetryable", "waitable"):
            val = m.get(key)
            if isinstance(val, bool):
                explicit_retryable = val

    resets_at = _extract_resets_at(*mappings)

    for code in codes:
        if code in NON_WAITABLE_ERROR_CODES:
            return AccountLimit(waitable=False, resets_at=resets_at)
    for code in codes:
        if code in WAITABLE_ERROR_CODES:
            waitable = True if explicit_retryable is None else explicit_retryable
            return AccountLimit(waitable=waitable, resets_at=resets_at)
    for status in statuses:
        if status in WAITABLE_HTTP_STATUSES or (status == 503 and explicit_retryable is True):
            waitable = True if explicit_retryable is None else explicit_retryable
            return AccountLimit(waitable=waitable, resets_at=resets_at)
    return None


def _usage_from_dict(u: dict[str, Any], *, cost: float | None = None) -> TokenUsage:
    return TokenUsage(
        input_tokens=int(u.get("input_tokens", 0) or 0),
        output_tokens=int(u.get("output_tokens", 0) or 0),
        cache_read_tokens=int(
            u.get("cache_read_tokens", u.get("cache_read_input_tokens", 0)) or 0
        ),
        cache_write_tokens=int(
            u.get("cache_write_tokens", u.get("cache_creation_input_tokens", 0)) or 0
        ),
        cost_usd=float(cost) if cost is not None else None,
        usage_missing=False,
    )


def _sum_usages(usages: list[dict[str, Any]], *, cost: float | None = None) -> TokenUsage:
    if not usages:
        return TokenUsage(cost_usd=float(cost) if cost is not None else None, usage_missing=True)
    return TokenUsage(
        input_tokens=sum(int(u.get("input_tokens", 0) or 0) for u in usages),
        output_tokens=sum(int(u.get("output_tokens", 0) or 0) for u in usages),
        cache_read_tokens=sum(
            int(u.get("cache_read_tokens", u.get("cache_read_input_tokens", 0)) or 0) for u in usages
        ),
        cache_write_tokens=sum(
            int(u.get("cache_write_tokens", u.get("cache_creation_input_tokens", 0)) or 0) for u in usages
        ),
        cost_usd=float(cost) if cost is not None else None,
        usage_missing=False,
    )


def parse_claude_output(stdout: str, stderr: str, returncode: int) -> AgentOutcome:
    """Parse ``claude -p --output-format stream-json`` output using structured fields only."""
    events = _iter_events(stdout)
    result_event: dict[str, Any] | None = None
    assistant_usages: list[dict[str, Any]] = []
    limit: AccountLimit | None = None
    error_detail = ""

    for ev in events:
        t = ev.get("type")
        if t == "assistant":
            limit = None
            usage = (ev.get("message") or {}).get("usage")
            if isinstance(usage, dict):
                assistant_usages.append(usage)
        elif t == "rate_limit_event":
            info = ev.get("rate_limit_info") or {}
            if isinstance(info, dict) and info.get("status") in ("rejected", "limited", "exceeded"):
                limit = AccountLimit(waitable=True, resets_at=_extract_resets_at(info, ev))
                error_detail = str(info.get("message") or "rate_limit_event")
        elif t == "error":
            err = ev.get("error") if isinstance(ev.get("error"), dict) else {}
            found = _classify_structured_error(err, ev)
            if found is not None:
                limit = found
            error_detail = str(err.get("message") or ev.get("message") or error_detail)
        elif t == "result":
            result_event = ev
            if not ev.get("is_error") and ev.get("subtype") == "success":
                limit = None

    cost = None
    if result_event is not None:
        raw_cost = result_event.get("total_cost_usd", result_event.get("cost_usd"))
        cost = float(raw_cost) if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) else None
        raw_usage = result_event.get("usage")
        usage = _usage_from_dict(raw_usage, cost=cost) if isinstance(raw_usage, dict) else _sum_usages(assistant_usages, cost=cost)
    else:
        usage = _sum_usages(assistant_usages)

    if result_event is not None:
        is_error = bool(result_event.get("is_error"))
        err_obj = result_event.get("error") if isinstance(result_event.get("error"), dict) else {}
        if is_error:
            found = _classify_structured_error(result_event, err_obj)
            if found is not None:
                limit = found
            if limit is not None:
                return AgentOutcome(
                    status="limit",
                    limit=limit,
                    usage=usage,
                    detail=str(result_event.get("api_error") or result_event.get("result") or error_detail),
                )
            return AgentOutcome(
                status="error",
                usage=usage,
                detail=str(result_event.get("result") or error_detail or stderr.strip()[:400]),
            )
        if result_event.get("subtype") == "success" and returncode == 0:
            return AgentOutcome(status="completed", usage=usage)
        if limit is not None:
            return AgentOutcome(status="limit", limit=limit, usage=usage, detail=error_detail)
        return AgentOutcome(
            status="error",
            usage=usage,
            detail=f"claude exited {returncode} (subtype={result_event.get('subtype')!r}): {stderr.strip()[:300]}",
        )

    if limit is not None:
        return AgentOutcome(status="limit", limit=limit, usage=usage, detail=error_detail)
    if returncode == 0 and events:
        return AgentOutcome(status="completed", usage=usage)
    return AgentOutcome(
        status="error",
        usage=usage,
        detail=error_detail or stderr.strip()[:400] or f"claude exited with code {returncode}",
    )


def _classify_codex_message(message: Any) -> AccountLimit | None:
    """A limit for a Codex error event's fixed message (:data:`CODEX_LIMIT_MESSAGES`), else ``None``."""
    if not isinstance(message, str):
        return None
    text = message.strip().lower()
    for prefix, waitable in CODEX_LIMIT_MESSAGES:
        if text.startswith(prefix):
            return AccountLimit(waitable=waitable, resets_at=None)
    return None


def parse_codex_output(stdout: str, stderr: str, returncode: int) -> AgentOutcome:
    """Parse ``codex exec --json`` NDJSON output.

    Limits come from structured error fields, or, for Codex's message-only ``error`` /
    ``turn.failed`` events, from the CLI's fixed limit messages (:data:`CODEX_LIMIT_MESSAGES`).
    Agent messages are never inspected."""
    events = _iter_events(stdout)
    inp = out = cache_read = 0
    saw_usage = False
    saw_completion = False
    terminal_error = False
    limit: AccountLimit | None = None
    errors: list[str] = []

    for ev in events:
        t = ev.get("type")
        if t == "turn.completed":
            saw_completion = True
            terminal_error = False
            limit = None
            u = ev.get("usage")
            if isinstance(u, dict):
                saw_usage = True
                cached = int(u.get("cached_input_tokens", 0) or 0)
                inp += max(0, int(u.get("input_tokens", 0) or 0) - cached)
                cache_read += cached
                out += int(u.get("output_tokens", 0) or 0) + int(u.get("reasoning_output_tokens", 0) or 0)
        elif t in ("error", "turn.failed"):
            terminal_error = True
            err = ev.get("error") if isinstance(ev.get("error"), dict) else {}
            msg = err.get("message") or ev.get("message") or ""
            found = _classify_structured_error(err, ev) or _classify_codex_message(msg)
            if found is not None:
                limit = found
            if msg:
                errors.append(str(msg))

    usage = TokenUsage(
        input_tokens=inp,
        output_tokens=out,
        cache_read_tokens=cache_read,
        cache_write_tokens=0,
        usage_missing=not saw_usage,
    )
    if returncode == 0 and saw_completion and not terminal_error:
        return AgentOutcome(status="completed", usage=usage)
    if limit is not None:
        return AgentOutcome(status="limit", limit=limit, usage=usage, detail="; ".join(errors)[:400])
    if returncode == 0 and not errors and not terminal_error:
        return AgentOutcome(status="completed", usage=usage)
    return AgentOutcome(
        status="error",
        usage=usage,
        detail="; ".join(errors)[:400] or stderr.strip()[:400] or f"codex exited with code {returncode}",
    )


def parse_agy_output(stdout: str, stderr: str, returncode: int) -> AgentOutcome:
    """Parse ``agy -p --output-format stream-json`` NDJSON output using structured fields only."""
    events = _iter_events(stdout)
    result_event: dict[str, Any] | None = None
    usages: list[dict[str, Any]] = []
    saw_completion = False
    terminal_error = False
    limit: AccountLimit | None = None
    errors: list[str] = []

    for ev in events:
        t = ev.get("type")
        if t in ("assistant", "turn_complete", "usage"):
            u = ev.get("usage") or (ev.get("message") or {}).get("usage")
            if isinstance(u, dict):
                usages.append(u)
            if t in ("assistant", "turn_complete"):
                saw_completion = True
                terminal_error = False
                limit = None
        elif t == "error":
            terminal_error = True
            err = ev.get("error") if isinstance(ev.get("error"), dict) else {}
            msg = err.get("message") or ev.get("message") or ""
            found = _classify_structured_error(err, ev) or _classify_codex_message(msg)
            if found is not None:
                limit = found
            if msg:
                errors.append(str(msg))
        elif t == "result":
            result_event = ev
            if not ev.get("is_error") and ev.get("subtype", "success") == "success":
                saw_completion = True
                terminal_error = False
                limit = None
            else:
                terminal_error = True

    cost = None
    if result_event is not None:
        raw_cost = result_event.get("total_cost_usd", result_event.get("cost_usd"))
        cost = float(raw_cost) if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) else None
        raw_u = result_event.get("usage")
        usage = _usage_from_dict(raw_u, cost=cost) if isinstance(raw_u, dict) else _sum_usages(usages, cost=cost)
        if result_event.get("is_error"):
            err = result_event.get("error") if isinstance(result_event.get("error"), dict) else {}
            found = _classify_structured_error(result_event, err)
            if found is not None:
                limit = found
            if limit is not None:
                return AgentOutcome(status="limit", limit=limit, usage=usage, detail=str(result_event.get("result") or ""))
            return AgentOutcome(status="error", usage=usage, detail=str(result_event.get("result") or "; ".join(errors)))
    else:
        usage = _sum_usages(usages)

    if returncode == 0 and saw_completion and not terminal_error:
        return AgentOutcome(status="completed", usage=usage)
    if limit is not None:
        return AgentOutcome(status="limit", limit=limit, usage=usage, detail="; ".join(errors)[:400])
    if returncode == 0 and not errors and not terminal_error:
        return AgentOutcome(status="completed", usage=usage)
    return AgentOutcome(
        status="error",
        usage=usage,
        detail="; ".join(errors)[:400] or stderr.strip()[:400] or f"agy exited with code {returncode}",
    )


def parse_opencode_output(stdout: str, stderr: str, returncode: int) -> AgentOutcome:
    """Parse ``opencode run --format json`` NDJSON output using structured fields only."""
    events = _iter_events(stdout)
    inp = out = cache_read = cache_write = 0
    cost = 0.0
    saw_cost = False
    saw_usage = False
    saw_completion = False
    terminal_error = False
    limit: AccountLimit | None = None
    errors: list[str] = []

    for ev in events:
        t = ev.get("type")
        if t == "step_finish":
            part = ev.get("part") or {}
            if part.get("reason") != "error":
                saw_completion = True
                terminal_error = False
                limit = None
            else:
                terminal_error = True
            tokens = part.get("tokens")
            if isinstance(tokens, dict):
                saw_usage = True
                cache = tokens.get("cache") or {}
                inp += int(tokens.get("input", 0) or 0)
                out += int(tokens.get("output", 0) or 0) + int(tokens.get("reasoning", 0) or 0)
                cache_read += int(cache.get("read", 0) or 0)
                cache_write += int(cache.get("write", 0) or 0)
            c = part.get("cost")
            if isinstance(c, (int, float)) and not isinstance(c, bool):
                saw_cost = True
                cost += float(c)
        elif t == "error":
            terminal_error = True
            err = ev.get("error") if isinstance(ev.get("error"), dict) else {}
            data = err.get("data") if isinstance(err.get("data"), dict) else {}
            found = _classify_structured_error(data, err, ev)
            if found is not None:
                limit = found
            msg = data.get("message") or err.get("message") or err.get("name") or ""
            if msg:
                errors.append(str(msg))

    usage = TokenUsage(
        input_tokens=inp,
        output_tokens=out,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        cost_usd=cost if saw_cost else None,
        usage_missing=not saw_usage,
    )
    if returncode == 0 and saw_completion and not terminal_error:
        return AgentOutcome(status="completed", usage=usage)
    if limit is not None:
        return AgentOutcome(status="limit", limit=limit, usage=usage, detail="; ".join(errors)[:400])
    if returncode == 0 and not errors and not terminal_error:
        return AgentOutcome(status="completed", usage=usage)
    return AgentOutcome(
        status="error",
        usage=usage,
        detail="; ".join(errors)[:400] or stderr.strip()[:400] or f"opencode exited with code {returncode}",
    )


def seconds_until_reset(
    limit: AccountLimit,
    *,
    now: datetime | None = None,
    margin_s: float = 60.0,
    fallback_s: float = 300.0,
) -> float:
    """Seconds to wait before retrying ``limit`` (resets_at + margin, or fallback)."""
    if not limit.resets_at:
        return float(fallback_s)
    try:
        reset_dt = datetime.fromisoformat(limit.resets_at.replace("Z", "+00:00"))
    except ValueError:
        return float(fallback_s)
    current = now or datetime.now(timezone.utc)
    if reset_dt.tzinfo is None:
        reset_dt = reset_dt.replace(tzinfo=current.tzinfo or timezone.utc)
    return max(0.0, (reset_dt - current).total_seconds()) + float(margin_s)


def run_with_limit_retries(
    fn: Callable[[], AgentOutcome],
    *,
    max_wait_s: float = 3600.0,
    margin_s: float = 60.0,
    fallback_wait_s: float = 300.0,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> AgentOutcome:
    """Run ``fn()``, waiting out waitable limits up to ``max_wait_s`` total seconds."""
    waited = 0.0
    while True:
        outcome = fn()
        if outcome.status != "limit" or outcome.limit is None or not outcome.limit.waitable:
            return outcome
        wait = seconds_until_reset(
            outcome.limit,
            now=now(),
            margin_s=margin_s,
            fallback_s=fallback_wait_s,
        )
        if waited + wait > max_wait_s:
            return outcome
        sleep(wait)
        waited += wait
