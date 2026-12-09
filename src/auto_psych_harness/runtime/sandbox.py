"""OS-level sandboxing for model workers and coding agents (Linux bubblewrap, macOS Seatbelt).

Two isolation backends share one interface:

- **Linux (``bwrap`` / bubblewrap):** mount namespace (only explicitly mounted paths exist),
  PID namespace (``--unshare-pid`` hides the harness and sibling jobs and guarantees every
  descendant dies with the sandbox), and for model workers a network namespace
  (``--unshare-net``). Agents share the network so the CLI reaches its LLM API, while
  their shell commands can be wrapped by :mod:`auto_psych_harness.runtime.no_network`.
- **macOS (``/usr/bin/sandbox-exec`` Seatbelt):** filesystem and network isolation via a
  generated SBPL profile: model workers get ``(deny network*)``, ``(deny file-write*)``
  outside their temp dir, and ``(deny file-read*)`` on blocked paths (task data, run_dir);
  agents get ``(deny file-write*)`` outside their workspace/private tmp/home and
  ``(deny file-read*)`` on blocked paths (with explicit re-allows for their workspace and
  private dirs when nested under a blocked ``run_dir``). macOS Seatbelt does not provide
  PID namespaces; process-group cleanup handles honest models on macOS.

Both platforms scrub the child environment through strict allowlists (:func:`worker_environment`
and :func:`agent_environment`), stripping Prolific/Firebase/SLURM variables and unrelated API
keys.
"""

from __future__ import annotations

import errno
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import auto_psych_harness
from auto_psych_harness.errors import InfrastructureError

MACOS_SANDBOX_EXEC = "/usr/bin/sandbox-exec"
SYSTEM_DIRS = ("/usr", "/etc", "/share/software")
SYSTEM_LINKS = {
    "/bin": "usr/bin",
    "/sbin": "usr/sbin",
    "/lib": "usr/lib",
    "/lib64": "usr/lib64",
}
SCRATCH_NAME = "scratch"
HOME_NAME = ".home"
AGENT_SHELL_MOUNT = Path("/.agent_shell")
HOME_REMOVAL_ATTEMPTS = 6
HOME_REMOVAL_BACKOFF_SECS = 1.0

# Minimal environment for model workers: no API keys, no Prolific/Firebase/SLURM vars.
WORKER_ENV_NAMES = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "TERM",
        "LANG",
        "LANGUAGE",
        "TZ",
        "TMPDIR",
        "CC",
        "CXX",
        "LD_LIBRARY_PATH",
        "LIBRARY_PATH",
        "CPATH",
        "C_INCLUDE_PATH",
        "CPLUS_INCLUDE_PATH",
        "PKG_CONFIG_PATH",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "XLA_FLAGS",
        "PYTENSOR_FLAGS",
        "PYTHONPATH",
        "PYTHONPYCACHEPREFIX",
    }
)
WORKER_ENV_PREFIXES = ("LC_",)

# Shared allowlist for sandboxed coding agents.
AGENT_ENV_NAMES = WORKER_ENV_NAMES | frozenset(
    {
        "SHELL",
        "PWD",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "NODE_PATH",
        "NODE_OPTIONS",
    }
)
AGENT_ENV_PREFIXES = ("LC_", "XDG_")

# Backend-specific credentials/config: (exact names, prefixes).
BACKEND_ENV: dict[str, tuple[frozenset[str], tuple[str, ...]]] = {
    "claude_code": (
        frozenset({"DISABLE_AUTOUPDATER", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"}),
        ("CLAUDE_CODE_", "ANTHROPIC_"),
    ),
    "codex": (
        frozenset({"OPENAI_API_KEY"}),
        ("CODEX_",),
    ),
    "agy": (
        frozenset({"GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "AGY_API_KEY"}),
        ("AGY_", "ANTIGRAVITY_"),
    ),
    "opencode": (
        frozenset(
            {
                "GOOGLE_API_KEY",
                "GEMINI_API_KEY",
                "GOOGLE_GENERATIVE_AI_API_KEY",
                "ANTHROPIC_API_KEY",
                "OPENAI_API_KEY",
                "OPENROUTER_API_KEY",
            }
        ),
        ("OPENCODE_",),
    ),
}


@dataclass(frozen=True)
class SandboxCheck:
    platform: str
    mechanism: str
    available: bool
    detail: str = ""


def worker_environment(env: Mapping[str, str]) -> dict[str, str]:
    """Scrubbed environment allowlist for a model worker (no secrets or API keys)."""
    return {
        k: v
        for k, v in env.items()
        if k in WORKER_ENV_NAMES or k.startswith(WORKER_ENV_PREFIXES)
    }


def agent_environment(env: Mapping[str, str], backend: str) -> dict[str, str]:
    """Scrubbed environment allowlist for a coding agent of ``backend``."""
    if backend not in BACKEND_ENV:
        raise ValueError(
            f"No environment allowlist for backend {backend!r}; known: {sorted(BACKEND_ENV)}"
        )
    names, prefixes = BACKEND_ENV[backend]
    return {
        k: v
        for k, v in env.items()
        if k in AGENT_ENV_NAMES
        or k in names
        or k.startswith(AGENT_ENV_PREFIXES + prefixes)
    }


def _outside_system_dirs(path: Path) -> bool:
    return not any(path.is_relative_to(d) for d in SYSTEM_DIRS)


def _outermost(paths: Sequence[Path]) -> list[Path]:
    resolved = [Path(p).resolve() for p in paths]
    keep: list[Path] = []
    for path in resolved:
        if path in keep:
            continue
        if any(path.is_relative_to(other) for other in resolved if other != path):
            continue
        keep.append(path)
    return keep


def _python_install_mounts() -> list[tuple[Path, Path]]:
    """Read-only mounts for the harness's Python venv, base interpreter, and package."""
    venv, base = Path(sys.prefix), Path(sys.base_prefix)
    mounts: list[tuple[Path, Path]] = [(venv.resolve(), venv)]
    if base != venv:
        mounts.append((base.resolve(), base))
        venv_python = venv / "bin" / "python"
        if venv_python.is_symlink():
            linked = Path(os.readlink(venv_python)).parent.parent
            if linked.is_absolute() and linked != base:
                mounts.append((base.resolve(), linked))
    pkg_dir = Path(auto_psych_harness.__file__).resolve().parent
    mounts.append((pkg_dir, pkg_dir))
    seen: set[tuple[Path, Path]] = set()
    out: list[tuple[Path, Path]] = []
    for src, dst in mounts:
        if (src, dst) not in seen and _outside_system_dirs(src):
            seen.add((src, dst))
            out.append((src, dst))
    return out


def _cli_mount_target(executable: str, *, user_home: Path | None = None) -> tuple[str, Path | None]:
    found = shutil.which(executable) if not Path(executable).is_absolute() else executable
    if not found or not Path(found).exists():
        raise RuntimeError(f"CLI executable {executable!r} not found on PATH")
    resolved = Path(found).resolve()
    prefix = resolved.parent.parent if resolved.parent.name == "bin" else resolved.parent
    if user_home is not None:
        home = Path(user_home).resolve()
        if prefix == home / ".local" or home.is_relative_to(prefix):
            prefix = resolved.parent
    mount = prefix if _outside_system_dirs(prefix) else None
    return str(resolved), mount


def _bwrap_system_args() -> list[str]:
    args: list[str] = ["--proc", "/proc", "--dev", "/dev"]
    for directory in SYSTEM_DIRS:
        args += ["--ro-bind-try", directory, directory]
    for link, target in SYSTEM_LINKS.items():
        args += ["--symlink", target, link]
    return args


def _bwrap_mask_args(blocked_paths: Sequence[Path], mounted_roots: Sequence[Path]) -> list[str]:
    """Return bwrap flags masking any existing ``blocked_paths`` under ``mounted_roots``.

    Directories are masked with ``--tmpfs <dir>`` and files with ``--ro-bind /dev/null <file>``.
    Non-existent blocked paths are skipped (bwrap requires an existing mount point).
    """
    roots = [Path(r).resolve() for r in mounted_roots if Path(r).exists()]
    candidates: list[Path] = []
    for p in blocked_paths:
        rp = Path(p).resolve()
        if not rp.exists():
            continue
        if any(rp == root or rp.is_relative_to(root) for root in roots):
            if rp not in candidates:
                candidates.append(rp)
    # Sort shallowest first so an ancestor directory mask subsumes nested paths.
    candidates.sort(key=lambda p: len(p.parts))
    masked_dirs: list[Path] = []
    args: list[str] = []
    for rp in candidates:
        if any(rp.is_relative_to(d) for d in masked_dirs):
            continue
        if rp.is_dir():
            args += ["--tmpfs", str(rp)]
            masked_dirs.append(rp)
        else:
            args += ["--ro-bind", "/dev/null", str(rp)]
    return args


def bwrap_worker_command(
    cmd: Sequence[str],
    *,
    workdir: Path,
    readable_paths: Sequence[Path] = (),
    blocked_paths: Sequence[Path] = (),
    env: Mapping[str, str] | None = None,
    bwrap_path: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Wrap a model worker command in Linux bubblewrap (network, PID, and filesystem isolated)."""
    bwrap = bwrap_path or shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError(
            "Sandboxed model workers on Linux require bubblewrap (`bwrap`) on PATH."
        )
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    clean_env = worker_environment(os.environ if env is None else env)
    clean_env["HOME"] = str(workdir)
    clean_env["TMPDIR"] = "/tmp"
    clean_env["PYTHONPYCACHEPREFIX"] = str(workdir / ".pycache")
    venv_bin = str(Path(sys.prefix) / "bin")
    clean_env["PATH"] = f"{venv_bin}:{clean_env.get('PATH', '/usr/bin:/bin')}"

    args = [bwrap, "--unshare-user", "--unshare-pid", "--unshare-net", "--die-with-parent"]
    args += _bwrap_system_args()
    args += ["--bind", str(workdir), "/tmp"]
    python_mounts = _python_install_mounts()
    for src, dst in python_mounts:
        args += ["--ro-bind", str(src), str(dst)]
    ro_paths = [p for p in _outermost(readable_paths) if p.exists()]
    for path in ro_paths:
        args += ["--ro-bind", str(path), str(path)]
    mounted_roots = [*map(Path, SYSTEM_DIRS), *(dst for _, dst in python_mounts), *ro_paths]
    args += _bwrap_mask_args(blocked_paths, mounted_roots)
    # Bind workdir after any masks so the worker's own temp dir is always writable.
    args += ["--bind", str(workdir), str(workdir)]
    args += ["--chdir", str(workdir), "--", *cmd]
    return args, clean_env


def bwrap_agent_command(
    cmd: Sequence[str],
    *,
    backend: str,
    workspace: Path,
    agent_dir: Path,
    env: Mapping[str, str] | None = None,
    readable_paths: Sequence[Path] = (),
    blocked_paths: Sequence[Path] = (),
    extra_writable: Sequence[Path] = (),
    shell_dir: Path | None = None,
    bwrap_path: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Wrap a coding agent CLI in Linux bubblewrap (PID + filesystem isolated; private home/tmp)."""
    bwrap = bwrap_path or shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError(
            "Sandboxed agents on Linux require bubblewrap (`bwrap`) on PATH."
        )
    raw_env = os.environ if env is None else env
    clean_env = agent_environment(raw_env, backend)
    user_home = Path(raw_env.get("HOME") or Path.home()).resolve()
    workspace = Path(workspace).resolve()
    agent_dir = Path(agent_dir).resolve()
    scratch = agent_dir / SCRATCH_NAME
    private_home = agent_dir / HOME_NAME
    workspace.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    private_home.mkdir(parents=True, exist_ok=True)

    args = [bwrap, "--unshare-user", "--unshare-pid", "--die-with-parent"]
    args += _bwrap_system_args()
    resolver = Path("/etc/resolv.conf").resolve()
    if resolver.exists() and _outside_system_dirs(resolver):
        args += ["--ro-bind-try", str(resolver.parent), str(resolver.parent)]

    args += ["--bind", str(private_home), str(user_home)]
    args += ["--bind", str(scratch), "/tmp"]
    ro_paths = [p for p in _outermost(readable_paths) if p.exists()]
    for path in ro_paths:
        args += ["--ro-bind", str(path), str(path)]

    python_mounts = _python_install_mounts()
    for src, dst in python_mounts:
        args += ["--ro-bind", str(src), str(dst)]
    executable, cli_mount = _cli_mount_target(cmd[0], user_home=user_home)
    if cli_mount is not None:
        args += ["--ro-bind", str(cli_mount), str(cli_mount)]
    if shell_dir is not None:
        args += ["--ro-bind", str(Path(shell_dir).resolve()), str(AGENT_SHELL_MOUNT)]

    mounted_roots = [
        *map(Path, SYSTEM_DIRS),
        *(dst for _, dst in python_mounts),
        *ro_paths,
        *([cli_mount] if cli_mount is not None else []),
    ]
    args += _bwrap_mask_args(blocked_paths, mounted_roots)
    # Bind writable workspace and extra dirs AFTER blocked_paths masks so a workspace nested
    # under a masked run_dir (e.g. run_dir/rounds/.../workspace) remains accessible.
    for path in _outermost([workspace, *extra_writable]):
        path.mkdir(parents=True, exist_ok=True)
        args += ["--bind", str(path), str(path)]

    clean_env["HOME"] = str(user_home)
    clean_env["TMPDIR"] = "/tmp"
    clean_env["PWD"] = str(workspace)
    venv_bin = str(Path(sys.prefix) / "bin")
    clean_env["PATH"] = f"{venv_bin}:{clean_env.get('PATH', '/usr/bin:/bin')}"
    clean_env["PYTHONPYCACHEPREFIX"] = str(user_home / ".cache" / "pycache")
    clean_env["XDG_CACHE_HOME"] = str(user_home / ".cache")
    clean_env["XDG_STATE_HOME"] = str(user_home / ".local" / "state")
    clean_env["XDG_CONFIG_HOME"] = str(user_home / ".config")
    if backend != "opencode":
        clean_env["XDG_DATA_HOME"] = str(user_home / ".local" / "share")

    args += ["--chdir", str(workspace), "--", executable, *cmd[1:]]
    return args, clean_env


def _sbpl_quote(path: str) -> str:
    if "\n" in path or "\r" in path or "\x00" in path:
        raise ValueError(f"path contains control characters unsupported by Seatbelt: {path!r}")
    escaped = path.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _path_variants(paths: Sequence[Path]) -> list[str]:
    """Both resolved and unresolved path strings (handles macOS /var -> /private/var symlinks)."""
    seen: set[str] = set()
    out: list[str] = []
    for p in paths:
        for candidate in (str(Path(p).absolute()), str(Path(p).resolve())):
            if candidate not in seen:
                seen.add(candidate)
                out.append(candidate)
    return out


def _ancestors(paths: Sequence[Path]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for p in paths:
        for base in (Path(p).absolute(), Path(p).resolve()):
            for parent in base.parents:
                s = str(parent)
                if s not in seen:
                    seen.add(s)
                    out.append(s)
    return out


def seatbelt_worker_profile(
    *,
    workdir: Path,
    blocked_paths: Sequence[Path] = (),
) -> str:
    """macOS Seatbelt profile for a model worker: no network, writes only in ``workdir``, blocked reads denied."""
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
        '(allow file-write* (literal "/dev/null") (literal "/dev/zero"))',
    ]
    for p in _path_variants(blocked_paths):
        lines.append(f"(deny file-read* (subpath {_sbpl_quote(p)}))")
    for p in _path_variants([workdir]):
        lines.append(f"(allow file-read* (subpath {_sbpl_quote(p)}))")
        lines.append(f"(allow file-write* (subpath {_sbpl_quote(p)}))")
    return "\n".join(lines) + "\n"


def seatbelt_agent_profile(
    *,
    workspace: Path,
    tmpdir: Path,
    blocked_paths: Sequence[Path] = (),
    allow_network: bool = True,
    extra_writable: Sequence[Path] = (),
    readable_paths: Sequence[Path] = (),
) -> str:
    """macOS Seatbelt profile for a coding agent: writes only in workspace/tmp/extra, blocked reads denied."""
    writable = [workspace, tmpdir, *extra_writable]
    lines = [
        "(version 1)",
        "(allow default)",
    ]
    if not allow_network:
        lines.append("(deny network*)")
    lines += [
        "(deny file-write*)",
        '(allow file-write* (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty"))',
    ]
    for p in _path_variants(blocked_paths):
        lines.append(f"(deny file-read* (subpath {_sbpl_quote(p)}))")
    # Allow stat/metadata on ancestors of allowed dirs (e.g. when workspace sits under blocked run_dir).
    for anc in _ancestors([*writable, *readable_paths]):
        lines.append(f"(allow file-read-metadata (literal {_sbpl_quote(anc)}))")
    for p in _path_variants(readable_paths):
        lines.append(f"(allow file-read* (subpath {_sbpl_quote(p)}))")
    for p in _path_variants(writable):
        lines.append(f"(allow file-read* (subpath {_sbpl_quote(p)}))")
        lines.append(f"(allow file-write* (subpath {_sbpl_quote(p)}))")
    return "\n".join(lines) + "\n"


def seatbelt_worker_command(
    cmd: Sequence[str],
    *,
    workdir: Path,
    blocked_paths: Sequence[Path] = (),
    env: Mapping[str, str] | None = None,
    sandbox_exec_path: str = MACOS_SANDBOX_EXEC,
) -> tuple[list[str], dict[str, str]]:
    """Wrap a model worker command in macOS ``/usr/bin/sandbox-exec``."""
    if not Path(sandbox_exec_path).exists():
        raise RuntimeError(f"macOS sandbox tool {sandbox_exec_path!r} does not exist")
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    clean_env = worker_environment(os.environ if env is None else env)
    clean_env["HOME"] = str(workdir)
    clean_env["TMPDIR"] = str(workdir)
    clean_env["PYTHONPYCACHEPREFIX"] = str(workdir / ".pycache")
    profile = seatbelt_worker_profile(workdir=workdir, blocked_paths=blocked_paths)
    return [sandbox_exec_path, "-p", profile, *cmd], clean_env


def seatbelt_agent_command(
    cmd: Sequence[str],
    *,
    backend: str,
    workspace: Path,
    agent_dir: Path,
    env: Mapping[str, str] | None = None,
    blocked_paths: Sequence[Path] = (),
    readable_paths: Sequence[Path] = (),
    extra_writable: Sequence[Path] = (),
    allow_network: bool = True,
    sandbox_exec_path: str = MACOS_SANDBOX_EXEC,
) -> tuple[list[str], dict[str, str]]:
    """Wrap a coding agent CLI in macOS ``/usr/bin/sandbox-exec``."""
    if not Path(sandbox_exec_path).exists():
        raise RuntimeError(f"macOS sandbox tool {sandbox_exec_path!r} does not exist")
    raw_env = os.environ if env is None else env
    clean_env = agent_environment(raw_env, backend)
    workspace = Path(workspace).resolve()
    agent_dir = Path(agent_dir).resolve()
    scratch = agent_dir / SCRATCH_NAME
    private_home = agent_dir / HOME_NAME
    workspace.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    private_home.mkdir(parents=True, exist_ok=True)

    clean_env["HOME"] = str(private_home)
    clean_env["TMPDIR"] = str(scratch)
    clean_env["PWD"] = str(workspace)
    clean_env["PYTHONPYCACHEPREFIX"] = str(private_home / ".cache" / "pycache")
    clean_env["XDG_CACHE_HOME"] = str(private_home / ".cache")
    clean_env["XDG_STATE_HOME"] = str(private_home / ".local" / "state")
    clean_env["XDG_CONFIG_HOME"] = str(private_home / ".config")
    if backend != "opencode":
        clean_env["XDG_DATA_HOME"] = str(private_home / ".local" / "share")

    profile = seatbelt_agent_profile(
        workspace=workspace,
        tmpdir=scratch,
        blocked_paths=blocked_paths,
        allow_network=allow_network,
        extra_writable=[private_home, *extra_writable],
        readable_paths=readable_paths,
    )
    return [sandbox_exec_path, "-p", profile, *cmd], clean_env


def wrap_worker_command(
    cmd: Sequence[str],
    *,
    workdir: Path,
    blocked_paths: Sequence[Path] = (),
    readable_paths: Sequence[Path] = (),
    env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Wrap a model worker command with the current OS's sandbox."""
    if sys.platform == "linux":
        try:
            return bwrap_worker_command(
                cmd,
                workdir=workdir,
                readable_paths=readable_paths,
                blocked_paths=blocked_paths,
                env=env,
            )
        except RuntimeError as exc:
            raise InfrastructureError(str(exc)) from exc
    if sys.platform == "darwin":
        try:
            return seatbelt_worker_command(
                cmd, workdir=workdir, blocked_paths=blocked_paths, env=env
            )
        except RuntimeError as exc:
            raise InfrastructureError(str(exc)) from exc
    raise InfrastructureError(f"OS sandboxing is unsupported on platform {sys.platform!r}")


def wrap_agent_command(
    cmd: Sequence[str],
    *,
    backend: str,
    workspace: Path,
    agent_dir: Path,
    env: Mapping[str, str] | None = None,
    blocked_paths: Sequence[Path] = (),
    readable_paths: Sequence[Path] = (),
    extra_writable: Sequence[Path] = (),
    shell_dir: Path | None = None,
    allow_network: bool = True,
) -> tuple[list[str], dict[str, str]]:
    """Wrap a coding agent command with the current OS's sandbox."""
    if sys.platform == "linux":
        try:
            return bwrap_agent_command(
                cmd,
                backend=backend,
                workspace=workspace,
                agent_dir=agent_dir,
                env=env,
                readable_paths=readable_paths,
                blocked_paths=blocked_paths,
                extra_writable=extra_writable,
                shell_dir=shell_dir,
            )
        except RuntimeError as exc:
            raise InfrastructureError(str(exc)) from exc
    if sys.platform == "darwin":
        try:
            return seatbelt_agent_command(
                cmd,
                backend=backend,
                workspace=workspace,
                agent_dir=agent_dir,
                env=env,
                blocked_paths=blocked_paths,
                readable_paths=readable_paths,
                extra_writable=extra_writable,
                allow_network=allow_network,
            )
        except RuntimeError as exc:
            raise InfrastructureError(str(exc)) from exc
    raise InfrastructureError(f"OS sandboxing is unsupported on platform {sys.platform!r}")


def remove_private_home(agent_dir: Path) -> None:
    """Remove an agent's temporary ``.home`` directory, retrying brief EBUSY teardown."""
    home = Path(agent_dir) / HOME_NAME
    for attempt in range(HOME_REMOVAL_ATTEMPTS):
        if not home.exists():
            return
        try:
            shutil.rmtree(home)
            return
        except OSError as exc:
            if exc.errno != errno.EBUSY or attempt == HOME_REMOVAL_ATTEMPTS - 1:
                raise
            time.sleep(HOME_REMOVAL_BACKOFF_SECS * (attempt + 1))


def check_sandbox() -> SandboxCheck:
    """Probe the current host's OS sandbox (read block, write block, network block)."""
    if sys.platform == "linux":
        mechanism = "bwrap"
        if not shutil.which("bwrap"):
            return SandboxCheck(sys.platform, mechanism, False, "bwrap not found on PATH")
    elif sys.platform == "darwin":
        mechanism = "sandbox-exec"
        if not Path(MACOS_SANDBOX_EXEC).exists():
            return SandboxCheck(sys.platform, mechanism, False, f"{MACOS_SANDBOX_EXEC} not found")
    else:
        return SandboxCheck(sys.platform, "none", False, f"unsupported platform {sys.platform}")

    with tempfile.TemporaryDirectory(prefix="aph-sandbox-probe-") as tmp:
        root = Path(tmp)
        workdir = root / "work"
        secret_dir = root / "secret"
        workdir.mkdir()
        secret_dir.mkdir()
        secret = secret_dir / "hidden.txt"
        secret.write_text("SECRET", encoding="utf-8")
        outside = root / "outside.txt"
        probe = (
            "import socket\n"
            "from pathlib import Path\n"
            f"Path({str(workdir / 'ok')!r}).write_text('ok')\n"
            "try:\n"
            f"    Path({str(secret)!r}).read_text()\n"
            "    raise SystemExit('read-not-blocked')\n"
            "except OSError:\n"
            "    pass\n"
            "try:\n"
            f"    Path({str(outside)!r}).write_text('no')\n"
            "    raise SystemExit('write-not-blocked')\n"
            "except OSError:\n"
            "    pass\n"
            "try:\n"
            "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "    s.settimeout(2)\n"
            "    s.connect(('1.1.1.1', 80))\n"
            "    raise SystemExit('network-not-blocked')\n"
            "except OSError:\n"
            "    pass\n"
            "print('SANDBOX-OK')\n"
        )
        try:
            cmd, env = wrap_worker_command(
                [sys.executable, "-c", probe],
                workdir=workdir,
                blocked_paths=[secret_dir],
                env=os.environ,
            )
            res = subprocess.run(cmd, env=env, cwd=workdir, capture_output=True, text=True, timeout=30)
        except Exception as exc:  # noqa: BLE001
            return SandboxCheck(sys.platform, mechanism, False, f"probe error: {exc}")
        if res.returncode != 0 or "SANDBOX-OK" not in res.stdout:
            return SandboxCheck(
                sys.platform,
                mechanism,
                False,
                f"probe failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-300:]}",
            )
        return SandboxCheck(sys.platform, mechanism, True, "ok")
