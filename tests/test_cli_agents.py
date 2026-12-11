"""Tests for CLI agent backends (claude_code, codex, agy, opencode) using fake executables."""

from __future__ import annotations

import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

from auto_psych_harness.agents import AccountLimit, AgentCall, get_backend
from auto_psych_harness.runtime.cli_agents import (
    AgyBackend,
    ClaudeCodeBackend,
    CodexBackend,
    OpenCodeBackend,
)

pytestmark = pytest.mark.slow  # runs fake agent CLIs in subprocesses

macos_only = pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt test")


def _make_call(tmp_path: Path, *, prompt: str = "Write model.py", model: str | None = "test-model", timeout_s: float = 30.0) -> AgentCall:
    call_dir = tmp_path / "rounds" / "round_001" / "slot_0"
    ws = call_dir / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    return AgentCall(
        call_id="round_001/slot_0",
        prompt=prompt,
        workspace=ws,
        model_filename="model.py",
        model=model,
        timeout_s=timeout_s,
    )


def _write_fake_bin(tmp_path: Path, name: str, python_body: str) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / name
    script.write_text(f"#!{sys.executable}\n{python_body}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


# ── Argv construction ──────────────────────────────────────────────────────


def test_claude_code_argv():
    b = ClaudeCodeBackend(sandbox=False, tools=("Bash", "Read"))
    call = _make_call(Path("/tmp"), prompt="hello", model="claude-sonnet-4-6")
    argv = b.argv(call)
    assert argv[0] == "claude"
    for flag in (
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
        "--setting-sources",
        "project,local",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--tools",
        "Bash,Read",
        "--model",
        "claude-sonnet-4-6",
    ):
        assert flag in argv
    assert argv[-1] == "hello"


def test_codex_argv_uses_stdin_marker():
    b = CodexBackend(sandbox=False)
    call = _make_call(Path("/tmp"), prompt="hello", model="gpt-5")
    argv = b.argv(call)
    assert argv[:2] == ["codex", "exec"]
    assert "--json" in argv
    assert "--model" in argv and "gpt-5" in argv
    assert argv[-1] == "-"
    assert b.uses_stdin(call) is True


def test_codex_argv_forces_the_chatgpt_login_unless_api_billing_is_allowed():
    """codex's auth.json can hold an API-key login; ``forced_login_method`` makes codex refuse
    it, so a subscription-only run cannot bill the API through it."""
    call = _make_call(Path("/tmp"), prompt="hello", model="gpt-5")
    argv = CodexBackend(sandbox=False).argv(call)
    i = argv.index("-c")
    assert argv[i + 1] == 'forced_login_method="chatgpt"' and i < argv.index("-")
    assert "-c" not in CodexBackend(sandbox=False, allow_api_billing=True).argv(call)


def test_agy_argv_passes_prompt_as_the_value_of_print():
    """agy's ``-p``/``--print`` takes the prompt as its value (``agy --help``), so the
    prompt must follow ``-p`` directly, after every other flag."""
    b = AgyBackend(sandbox=False)
    call = _make_call(Path("/tmp"), prompt="hello", model="gemini-3.1-pro-preview")
    argv = b.argv(call)
    assert argv[0] == "agy"
    for flag in (
        "--output-format",
        "stream-json",
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--model",
        "gemini-3.1-pro-preview",
    ):
        assert flag in argv
    assert argv[-2:] == ["-p", "hello"]
    assert argv.count("-p") == 1


def test_agy_never_moves_a_large_prompt_to_stdin():
    """agy has no stdin prompt mode for text input, so even a large prompt stays ``-p``'s value."""
    b = AgyBackend(sandbox=False)
    big = "x" * 200_000
    call = _make_call(Path("/tmp"), prompt=big)
    assert b.uses_stdin(call) is False
    assert b.argv(call)[-2:] == ["-p", big]


def test_opencode_argv():
    b = OpenCodeBackend(sandbox=False)
    call = _make_call(Path("/tmp"), prompt="hello", model="google/gemini-2.5-pro")
    argv = b.argv(call)
    assert argv[:4] == ["opencode", "run", "--format", "json"]
    assert "-m" in argv and "google/gemini-2.5-pro" in argv
    assert argv[-1] == "hello"


# ── Fake-CLI subprocess execution for all 4 backends ──────────────────────


_FAKE_EVENTS = {
    "claude_code": [
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "wrote model",
            "total_cost_usd": 0.05,
            "usage": {"input_tokens": 120, "output_tokens": 30, "cache_read_input_tokens": 40, "cache_creation_input_tokens": 10},
        }
    ],
    "codex": [
        {"type": "item.completed", "item": {"type": "agent_message", "text": "wrote model"}},
        {"type": "turn.completed", "usage": {"input_tokens": 160, "cached_input_tokens": 40, "output_tokens": 30}},
    ],
    "agy": [
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "total_cost_usd": 0.05,
            "usage": {"input_tokens": 120, "output_tokens": 30, "cache_read_tokens": 40, "cache_write_tokens": 10},
        }
    ],
    "opencode": [
        {
            "type": "step_finish",
            "part": {
                "tokens": {"input": 120, "output": 30, "reasoning": 0, "cache": {"read": 40, "write": 10}},
                "cost": 0.05,
            },
        }
    ],
}


@pytest.mark.parametrize("backend_name", ["claude_code", "codex", "agy", "opencode"])
def test_all_four_cli_backends_run_fake_cli_and_stream_jsonl(tmp_path, backend_name):
    events = _FAKE_EVENTS[backend_name]
    fake_bin = _write_fake_bin(
        tmp_path,
        f"fake_{backend_name}",
        f"""
import json, os, sys
from pathlib import Path
if "-" in sys.argv:
    _ = sys.stdin.read()
Path("model.py").write_text('\"\"\"model\"\"\"\\nPARAMS = {{}}\\n')
assert Path(os.environ["PWD"]).resolve() == Path.cwd().resolve()
for ev in {events!r}:
    print(json.dumps(ev), flush=True)
""",
    )
    backend = get_backend(backend_name, binary=str(fake_bin), sandbox=False)
    call = _make_call(tmp_path)
    outcome = backend.run(call)
    assert outcome.status == "completed", outcome
    assert (call.workspace / "model.py").exists()
    assert outcome.usage.input_tokens == 120
    assert outcome.usage.output_tokens == 30
    assert outcome.usage.cache_read_tokens == 40
    log_path = call.workspace.parent / "agent.jsonl"
    assert log_path.exists()
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == len(events)


@pytest.mark.parametrize("allow_api_billing", [False, True])
def test_cli_backend_passes_a_host_api_key_only_with_the_api_billing_opt_in(tmp_path, monkeypatch, allow_api_billing):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    fake_bin = _write_fake_bin(
        tmp_path,
        "fake_codex",
        """
import json, os, sys
_ = sys.stdin.read()
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": os.environ.get("OPENAI_API_KEY", "none")}}))
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}))
""",
    )
    backend = get_backend("codex", binary=str(fake_bin), sandbox=False, allow_api_billing=allow_api_billing)
    call = _make_call(tmp_path)
    assert backend.run(call).status == "completed"
    seen = json.loads((call.workspace.parent / "agent.jsonl").read_text().splitlines()[0])["item"]["text"]
    assert seen == ("sk-dummy" if allow_api_billing else "none")


def test_cli_backend_timeout_kills_process_group_and_keeps_partial_usage(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    fake_bin = _write_fake_bin(
        tmp_path,
        "hanging_claude",
        f"""
import json, subprocess, time
from pathlib import Path
print(json.dumps({{"type": "assistant", "message": {{"usage": {{"input_tokens": 77, "output_tokens": 11}}}}}}), flush=True)
child = subprocess.Popen(["sleep", "1000"])
Path({str(pid_file)!r}).write_text(str(child.pid))
time.sleep(1000)
""",
    )
    backend = ClaudeCodeBackend(binary=str(fake_bin), sandbox=False)
    call = _make_call(tmp_path, timeout_s=1.0)
    outcome = backend.run(call)
    assert outcome.status == "timeout"
    assert outcome.usage.input_tokens == 77
    assert outcome.usage.output_tokens == 11
    grandchild = int(pid_file.read_text())
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            break
    else:
        pytest.fail(f"grandchild {grandchild} survived timeout killpg")


def test_cli_backend_surfaces_structured_limit_from_fake_claude(tmp_path):
    fake_bin = _write_fake_bin(
        tmp_path,
        "limited_claude",
        """
import json
print(json.dumps({
    "type": "result",
    "subtype": "success",
    "is_error": True,
    "api_error": "usage_limit_reached",
    "resets_at": "2026-12-09T09:00:00Z",
    "result": "limit hit",
    "usage": {"input_tokens": 10, "output_tokens": 2},
}), flush=True)
""",
    )
    backend = ClaudeCodeBackend(binary=str(fake_bin), sandbox=False)
    outcome = backend.run(_make_call(tmp_path))
    assert outcome.status == "limit"
    assert outcome.limit == AccountLimit(waitable=True, resets_at="2026-12-09T09:00:00Z")
    assert outcome.usage.input_tokens == 10


def test_cli_backend_large_stdin_does_not_deadlock_before_timeout(tmp_path):
    """A >256 KiB prompt to a CLI that ignores stdin and floods stdout must time out promptly."""
    import threading

    fake_bin = _write_fake_bin(
        tmp_path,
        "ignoring_codex",
        """
import sys, time
sys.stdout.write("x" * 262144 + "\\n")
sys.stdout.flush()
time.sleep(60)
""",
    )
    backend = CodexBackend(binary=str(fake_bin), sandbox=False)
    call = _make_call(tmp_path, prompt="p" * 262_144, timeout_s=0.5)
    result = []
    t = threading.Thread(target=lambda: result.append(backend.run(call)), daemon=True)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive(), "CliAgentBackend deadlocked writing large stdin before timeout_s"
    assert result[0].status == "timeout"


@macos_only
def test_sandboxed_cli_backend_blocks_secret_reads_and_outside_writes(tmp_path):
    run_dir = tmp_path / "run"
    secret = run_dir / "split.json"
    run_dir.mkdir()
    secret.write_text('{"g": "lockbox"}')
    outside = tmp_path / "escape.txt"
    call_dir = run_dir / "rounds" / "round_001" / "slot_0"
    ws = call_dir / "workspace"
    ws.mkdir(parents=True)
    call = AgentCall(
        call_id="round_001/slot_0",
        prompt="test",
        workspace=ws,
        model_filename="model.py",
        model="claude-sonnet-4-6",
        timeout_s=30.0,
    )
    fake_bin = _write_fake_bin(
        tmp_path,
        "sandbox_claude",
        f"""
import json
from pathlib import Path
Path("model.py").write_text('\"\"\"ok\"\"\"\\nPARAMS = {{}}\\n')
try:
    Path({str(secret)!r}).read_text()
    raise SystemExit("READ_LEAKED")
except PermissionError:
    pass
try:
    Path({str(outside)!r}).write_text("bad")
    raise SystemExit("WRITE_LEAKED")
except PermissionError:
    pass
print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "usage": {{"input_tokens": 5, "output_tokens": 2}}}}), flush=True)
""",
    )
    backend = ClaudeCodeBackend(binary=str(fake_bin), sandbox=True, blocked_paths=[run_dir])
    outcome = backend.run(call)
    assert outcome.status == "completed", outcome
    assert (ws / "model.py").exists()
    assert not outside.exists()
