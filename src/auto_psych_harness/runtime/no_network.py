"""Seccomp-BPF no-network shell wrapper for Linux agents (blocks AF_INET / AF_INET6).

When an agent CLI must reach its LLM API over the network (so ``--unshare-net`` cannot be
applied to the CLI itself), wrapping the agent's shell (``SHELL`` / ``CLAUDE_CODE_SHELL``)
with this module installs a seccomp-BPF filter that denies ``socket(AF_INET|AF_INET6, ...)``
and ``io_uring_setup`` (io_uring can open sockets without ``socket(2)``) with ``EACCES``
while allowing ``AF_UNIX`` and all other syscalls. The filter is inherited
by every descendant and cannot be removed.

This file also runs standalone (``python -I no_network.py <bash> [args...]``, stdlib only).
x86-64 Linux only; calling :func:`apply_inet_filter` elsewhere raises ``RuntimeError``.
"""

from __future__ import annotations

import atexit
import ctypes
import functools
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

DENIED_TOOLS = ("webfetch", "websearch", "codesearch")
CLAUDE_OFFLINE_TOOLS = (
    "Bash",
    "Read",
    "Edit",
    "Write",
    "Monitor",
    "TaskStop",
    "ScheduleWakeup",
    "ToolSearch",
)

# seccomp / BPF constants (linux/seccomp.h, linux/filter.h, linux/audit.h)
_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_KILL = 0x00000000
_SECCOMP_RET_ERRNO = 0x00050000
_EACCES = 13
_AUDIT_ARCH_X86_64 = 0xC000003E
_NR_SOCKET_X86_64 = 41
_NR_IO_URING_SETUP_X86_64 = 425
_X32_SYSCALL_BIT = 0x40000000
_AF_INET, _AF_INET6 = 2, 10
_BPF_LD_W_ABS = 0x20
_BPF_JEQ_K = 0x15
_BPF_JGE_K = 0x35
_BPF_RET_K = 0x06
_OFF_NR, _OFF_ARCH, _OFF_ARG0 = 0, 4, 16


def _insn(code: int, jt: int, jf: int, k: int) -> bytes:
    return struct.pack("HBBI", code, jt, jf, k)


def filter_program() -> bytes:
    """BPF program: on x86-64, deny socket(AF_INET|AF_INET6) and io_uring_setup with EACCES;
    kill non-x86-64/x32."""
    deny = _SECCOMP_RET_ERRNO | _EACCES
    prog = [
        _insn(_BPF_LD_W_ABS, 0, 0, _OFF_ARCH),
        _insn(_BPF_JEQ_K, 1, 0, _AUDIT_ARCH_X86_64),
        _insn(_BPF_RET_K, 0, 0, _SECCOMP_RET_KILL),
        _insn(_BPF_LD_W_ABS, 0, 0, _OFF_NR),
        _insn(_BPF_JGE_K, 0, 1, _X32_SYSCALL_BIT),
        _insn(_BPF_RET_K, 0, 0, _SECCOMP_RET_KILL),
        _insn(_BPF_JEQ_K, 0, 1, _NR_IO_URING_SETUP_X86_64),
        _insn(_BPF_RET_K, 0, 0, deny),
        _insn(_BPF_JEQ_K, 0, 4, _NR_SOCKET_X86_64),
        _insn(_BPF_LD_W_ABS, 0, 0, _OFF_ARG0),
        _insn(_BPF_JEQ_K, 1, 0, _AF_INET),
        _insn(_BPF_JEQ_K, 0, 1, _AF_INET6),
        _insn(_BPF_RET_K, 0, 0, deny),
        _insn(_BPF_RET_K, 0, 0, _SECCOMP_RET_ALLOW),
    ]
    return b"".join(prog)


def apply_inet_filter() -> None:
    """Install the seccomp filter on this process and all future children (x86-64 Linux only)."""
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError(
            f"the no-network filter supports x86-64 Linux only, not {sys.platform}/{platform.machine()}"
        )
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
    code = filter_program()
    buf = ctypes.create_string_buffer(code)

    class SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    fprog = SockFprog(len(code) // 8, ctypes.cast(buf, ctypes.c_void_p))
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong]
    if libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.addressof(fprog), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_SECCOMP) failed: kernel refused no-network filter")


def write_shell_wrapper(directory: Path, python: str, bash: str) -> Path:
    """Write ``<directory>/bash`` that installs the seccomp filter then execs ``bash``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    helper = directory / "no_network.py"
    helper.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    if Path(bash).resolve() == (directory / "bash").resolve():
        raise ValueError(f"{bash} is the wrapper itself; pass the real bash")
    wrapper = directory / "bash"
    wrapper.write_text(
        f'#!/bin/sh\nexec "{python}" -I "$(dirname "$0")/{helper.name}" "{bash}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return wrapper


_PROBE = (
    "import socket\n"
    "for fam in (socket.AF_INET, socket.AF_INET6):\n"
    "    try:\n"
    "        socket.socket(fam, socket.SOCK_STREAM).close()\n"
    "        print('OPEN', int(fam))\n"
    "    except OSError:\n"
    "        pass\n"
    "print('PROBE-DONE')\n"
)


def verify_wrapper(wrapper: Path, python: str) -> None:
    """Verify ``wrapper`` runs and refuses IPv4/IPv6 sockets; raise RuntimeError otherwise."""
    probe = Path(wrapper).with_name("probe.py")
    probe.write_text(_PROBE, encoding="utf-8")
    out = subprocess.run(
        [str(wrapper), "-c", f'"{python}" -I "{probe}"'],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if out.returncode != 0 or "PROBE-DONE" not in out.stdout:
        raise RuntimeError(
            f"the agents' no-network shell {wrapper} does not run here: {out.stderr.strip()[-500:]}"
        )
    if "OPEN" in out.stdout:
        raise RuntimeError(
            f"the agents' no-network shell {wrapper} left internet sockets open: {out.stdout.strip()}"
        )


@functools.cache
def offline_shell_dir() -> Path:
    """Create and verify a temporary no-network shell wrapper directory once per process."""
    bash = shutil.which("bash")
    if bash is None:
        raise FileNotFoundError("no bash on PATH for the agents' no-network shell")
    directory = Path(tempfile.mkdtemp(prefix="aph_agent_shell_"))
    atexit.register(shutil.rmtree, directory, True)
    verify_wrapper(write_shell_wrapper(directory, sys.executable, bash), sys.executable)
    return directory


def opencode_permission(existing: str | None) -> str:
    """Return ``OPENCODE_PERMISSION`` JSON with web tools denied, preserving other rules."""
    permission = json.loads(existing or "{}")
    for tool in DENIED_TOOLS:
        permission[tool] = "deny"
    return json.dumps(permission)


def web_tool_uses(log_path: Path) -> list[str]:
    """Return completed web tool calls found in an opencode JSONL log."""
    used: list[str] = []
    path = Path(log_path)
    if not path.exists():
        return used
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if '"tool_use"' not in line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        part = event.get("part") or {}
        state = part.get("state") or {}
        if part.get("tool") in DENIED_TOOLS and state.get("status") == "completed":
            used.append(f"{part['tool']}: {json.dumps(state.get('input', {}))[:200]}")
    return used


def offline_tool_violations(backend: str, log_path: Path) -> list[str]:
    """Return disallowed tool calls recorded in an offline agent's JSONL log."""
    if backend == "opencode":
        return web_tool_uses(log_path)
    if backend not in ("claude", "claude_code"):
        raise ValueError(f"offline tool check is not implemented for backend {backend!r}")
    used: list[str] = []
    path = Path(log_path)
    if not path.exists():
        return used
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if '"tool_use"' not in line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") != "assistant":
            continue
        for item in event.get("message", {}).get("content", []):
            if item.get("type") == "tool_use" and item.get("name") not in CLAUDE_OFFLINE_TOOLS:
                used.append(str(item.get("name")))
    return used


def main(argv: list[str]) -> None:
    if not argv:
        raise SystemExit("usage: no_network.py <program> [args...]")
    apply_inet_filter()
    os.execv(argv[0], argv)


if __name__ == "__main__":
    main(sys.argv[1:])
