"""Tests for seccomp no-network shell wrapper generation, BPF filter, and offline tool checks."""

from __future__ import annotations

import json
import platform
import shutil
import struct
import subprocess
import sys

import pytest

from auto_psych_harness.runtime import no_network

linux_x86 = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "x86_64",
    reason="seccomp filter executes on x86-64 Linux only",
)


def test_filter_program_is_valid_bpf_bytecode():
    prog = no_network.filter_program()
    assert isinstance(prog, bytes)
    assert len(prog) > 0 and len(prog) % 8 == 0
    # Contains AF_INET (2), AF_INET6 (10), and EACCES (13) constants.
    assert len(prog) == 14 * 8


def test_filter_program_denies_io_uring_setup():
    """io_uring can open sockets (IORING_OP_SOCKET) without calling socket(2), so the filter
    must refuse io_uring_setup (x86-64 syscall 425) as well."""
    prog = no_network.filter_program()
    insns = [struct.unpack("HBBI", prog[i:i + 8]) for i in range(0, len(prog), 8)]
    jeq = [i for i, (code, _jt, _jf, k) in enumerate(insns) if code == 0x15 and k == 425]
    assert jeq, "no comparison against io_uring_setup"
    code, jt, _jf, _k = insns[jeq[0]]
    ret_code, _, _, ret_k = insns[jeq[0] + 1 + jt]
    assert ret_code == 0x06 and ret_k >> 16 == 0x0005  # SECCOMP_RET_ERRNO


@pytest.mark.slow
@linux_x86
def test_wrapper_blocks_io_uring_setup_on_x86_linux(tmp_path):
    wrapper = no_network.write_shell_wrapper(tmp_path / "shell", sys.executable, shutil.which("bash"))
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import ctypes\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "params = ctypes.create_string_buffer(120)\n"
        "fd = libc.syscall(425, 8, params)\n"
        "print('IO_URING_OPEN' if fd >= 0 else 'IO_URING_BLOCKED')\n"
    )
    out = subprocess.run([str(wrapper), "-c", f'"{sys.executable}" "{probe}"'],
                         capture_output=True, text=True, timeout=60)
    assert "IO_URING_BLOCKED" in out.stdout, out.stdout + out.stderr


def test_apply_inet_filter_refuses_non_x86_linux():
    if sys.platform == "linux" and platform.machine() == "x86_64":
        pytest.skip("runs on non-x86-64 Linux only")
    with pytest.raises(RuntimeError, match="x86-64 Linux only"):
        no_network.apply_inet_filter()


def test_write_shell_wrapper_creates_executable_bash_and_helper(tmp_path):
    real_bash = shutil.which("bash") or "/bin/bash"
    wrapper = no_network.write_shell_wrapper(tmp_path / "shell", sys.executable, real_bash)
    assert wrapper.name == "bash"
    assert wrapper.exists() and (wrapper.stat().st_mode & 0o111)
    helper = tmp_path / "shell" / "no_network.py"
    assert helper.exists()
    text = wrapper.read_text(encoding="utf-8")
    assert "no_network.py" in text and real_bash in text
    # Refuses wrapping itself.
    with pytest.raises(ValueError, match="wrapper itself"):
        no_network.write_shell_wrapper(tmp_path / "shell", sys.executable, str(wrapper))


@pytest.mark.slow
def test_verify_wrapper_catches_leaky_and_broken_wrappers(tmp_path):
    real_bash = shutil.which("bash") or "/bin/bash"
    leaky = tmp_path / "leaky" / "bash"
    leaky.parent.mkdir()
    leaky.write_text(f'#!/bin/sh\nexec "{real_bash}" "$@"\n', encoding="utf-8")
    leaky.chmod(0o755)
    with pytest.raises(RuntimeError, match="left internet sockets open"):
        no_network.verify_wrapper(leaky, sys.executable)

    broken = tmp_path / "broken" / "bash"
    broken.parent.mkdir()
    broken.write_text("#!/bin/sh\necho boom >&2\nexit 1\n", encoding="utf-8")
    broken.chmod(0o755)
    with pytest.raises(RuntimeError, match="does not run"):
        no_network.verify_wrapper(broken, sys.executable)


@linux_x86
def test_wrapper_blocks_inet_sockets_on_x86_linux(tmp_path):
    real_bash = shutil.which("bash")
    assert real_bash is not None
    wrapper = no_network.write_shell_wrapper(tmp_path / "shell", sys.executable, real_bash)
    no_network.verify_wrapper(wrapper, sys.executable)


def test_opencode_permission_denies_web_tools_preserving_other_rules():
    merged = json.loads(
        no_network.opencode_permission(json.dumps({"external_directory": "allow", "webfetch": "allow"}))
    )
    assert merged == {
        "external_directory": "allow",
        "webfetch": "deny",
        "websearch": "deny",
        "codesearch": "deny",
    }


def test_offline_tool_violations_detects_disallowed_tools_for_claude_and_opencode(tmp_path):
    claude_log = tmp_path / "claude.jsonl"
    claude_events = [
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {}}]}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "WebFetch", "input": {}}]}},
        {"type": "result", "subtype": "success", "result": "done"},
    ]
    claude_log.write_text("\n".join(json.dumps(e) for e in claude_events) + "\n")
    assert no_network.offline_tool_violations("claude_code", claude_log) == ["WebFetch"]

    oc_log = tmp_path / "opencode.jsonl"
    oc_events = [
        {"type": "tool_use", "part": {"tool": "bash", "state": {"status": "completed", "input": {}}}},
        {"type": "tool_use", "part": {"tool": "websearch", "state": {"status": "completed", "input": {"q": "x"}}}},
    ]
    oc_log.write_text("\n".join(json.dumps(e) for e in oc_events) + "\n")
    violations = no_network.offline_tool_violations("opencode", oc_log)
    assert len(violations) == 1 and "websearch" in violations[0]
