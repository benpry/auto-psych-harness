"""OS-level sandboxing for model workers and coding agents (Linux bubblewrap, macOS Seatbelt).

Two isolation backends share one interface (``docs/sandbox.md`` lists, per platform and
channel, what is isolated and what remains open):

- **Linux (``bwrap`` / bubblewrap):** mount namespace (only explicitly mounted paths exist),
  PID namespace (``--unshare-pid`` hides the harness and sibling jobs and guarantees every
  descendant dies with the sandbox), IPC and UTS namespaces (``--unshare-ipc``,
  ``--unshare-uts``: no System V or POSIX IPC object outlives a job), and for model workers a
  network namespace (``--unshare-net``). Agents share the network so the CLI reaches its LLM
  API, while their shell commands can be wrapped by
  :mod:`auto_psych_harness.runtime.no_network`.
- **macOS (``/usr/bin/sandbox-exec`` Seatbelt):** a generated SBPL profile that denies all
  file reads and then allows only the system (:data:`MACOS_SYSTEM_READ_PATHS`), the Python
  runtime and venv, the job's own directories, the caller's ``readable_paths`` and, for
  agents, the CLI binary, its runtime and its login (:func:`_credential_links`).
  ``blocked_paths`` are denied even inside those, except for the job's own nested
  directories. Writes are allowed only in the job's directories. POSIX and System V IPC and
  the user services that can hold data between jobs (:data:`MACOS_DENIED_SERVICES`:
  preferences, pasteboard, notifications) are denied. Model workers get
  ``(deny network*)``; agents keep the network (Seatbelt cannot separate the CLI from its
  tool subprocesses, see :func:`agent_network_policy`). Seatbelt provides no PID namespace;
  process-group cleanup handles honest models on macOS.

Agents get a private ``HOME``. Each CLI's subscription login is exposed there read-only,
and only that (:func:`_credential_links`): on Linux by read-only bind mounts, on macOS by
symbolic links into the private home plus read allows for their targets. The credentials
themselves are never copied.

Both platforms scrub the child environment through strict allowlists (:func:`worker_environment`
and :func:`agent_environment`), stripping Prolific/Firebase/SLURM variables and unrelated API
keys.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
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

# macOS: everything a sandboxed process may read besides the job's own paths, the Python
# runtime and (for agents) the CLI. ``/`` itself is readable and the root symbolic links
# can be followed; nothing under ``/Users``, ``/Volumes``, ``/opt`` or ``/private/var/folders``.
MACOS_SYSTEM_READ_PATHS = (
    "/System",
    "/usr/lib",
    "/usr/libexec",
    "/usr/share",
    "/usr/bin",
    "/usr/sbin",
    "/bin",
    "/sbin",
    "/dev",
    "/private/etc",
    "/private/var/db/timezone",
    "/private/var/select",
    "/Library/Apple",
)
MACOS_ROOT_LINKS = ("/etc", "/var", "/tmp")
# macOS user services that keep data a later job could read: preferences (``defaults``),
# the pasteboard, notifyd state, distributed notifications and LaunchServices registrations.
MACOS_DENIED_SERVICES = (
    "com.apple.cfprefsd.daemon",
    "com.apple.cfprefsd.agent",
    "com.apple.pasteboard.1",
    "com.apple.system.notification_center",
    "com.apple.distributed_notifications@Uv3",
    "com.apple.distributed_notifications@1v3",
    "com.apple.lsd.modifydb",
    "com.apple.coreservices.launchservicesd",
)
# The keychain and its dialogs (SecurityAgent): agents need them for CLI logins, workers do not.
# Names from the MachServices of securityd, secd and the SecurityAgent launchd plists.
MACOS_KEYCHAIN_SERVICES = (
    "com.apple.SecurityServer",
    "com.apple.securityd.xpc",
    "com.apple.securityd.general",
    "com.apple.securityd.systemkeychain",
    "com.apple.security.agent",
    "com.apple.security.agent.login",
    "com.apple.security.KeychainStasher",
)
# The only Unix-domain socket an agent may connect to: the resolver, which the CLI needs to look
# up its API host. Every other local socket server (ssh-agent, gpg-agent, Docker) is denied.
MACOS_RESOLVER_SOCKET = Path("/var/run/mDNSResponder")
HOMEBREW_WRAPPERS = ".homebrew-command-wrappers"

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

# Backend-specific variables, by exact name only: a host app's own session variables (Claude
# Code sets ``CLAUDE_CODE_*`` for itself) must not reach a nested agent. Each list holds the
# CLI's subscription login, if it has one in a variable (``CLAUDE_CODE_OAUTH_TOKEN``, from
# ``claude setup-token``), and the variables the harness itself sets for that CLI
# (``CliAgentBackend._prepare_env``); ``CODEX_HOME`` says where codex keeps its login. No API
# key, paid-provider switch or proxy URL is listed: by default agents use subscription logins
# only, and only a run that opts in (``agent.allow_api_billing``) adds :data:`BACKEND_API_ENV`.
BACKEND_ENV: dict[str, frozenset[str]] = {
    "claude_code": frozenset(
        {
            "CLAUDE_CODE_OAUTH_TOKEN",
            "DISABLE_AUTOUPDATER",
            "CLAUDE_CODE_SHELL",
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY",
        }
    ),
    "codex": frozenset({"CODEX_HOME"}),
    "agy": frozenset(),
    "opencode": frozenset({"OPENCODE_PERMISSION"}),
}

# Each backend's API keys, passed only with ``allow_api_billing`` (calls then bill the API).
BACKEND_API_ENV: dict[str, frozenset[str]] = {
    "claude_code": frozenset({"ANTHROPIC_API_KEY"}),
    "codex": frozenset({"OPENAI_API_KEY"}),
    "agy": frozenset({"GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "AGY_API_KEY"}),
    "opencode": frozenset(
        {
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_GENERATIVE_AI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
        }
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


def agent_environment(env: Mapping[str, str], backend: str, *, allow_api_billing: bool = False) -> dict[str, str]:
    """Scrubbed environment allowlist for a coding agent of ``backend``: the shared names and
    prefixes, plus that backend's own variables by exact name (:data:`BACKEND_ENV`), and its
    API keys (:data:`BACKEND_API_ENV`) only with ``allow_api_billing``."""
    if backend not in BACKEND_ENV:
        raise ValueError(
            f"No environment allowlist for backend {backend!r}; known: {sorted(BACKEND_ENV)}"
        )
    names = BACKEND_ENV[backend] | (BACKEND_API_ENV[backend] if allow_api_billing else frozenset())
    return {
        k: v
        for k, v in env.items()
        if k in AGENT_ENV_NAMES or k in names or k.startswith(AGENT_ENV_PREFIXES)
    }


def _codex_api_key_login(env: Mapping[str, str]) -> str | None:
    """Why codex's ``auth.json`` (``$CODEX_HOME``, default ``~/.codex``: the one a run uses) is
    not a ChatGPT login, or ``None`` if it is one or is absent. Only reads the file."""
    home = Path(env["CODEX_HOME"]) if env.get("CODEX_HOME") else Path(env.get("HOME") or Path.home()) / ".codex"
    auth = home / "auth.json"
    try:
        data = json.loads(auth.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return f"{auth} cannot be read as JSON"
    if not isinstance(data, dict):
        return f"{auth} is not a JSON object"
    mode = data.get("auth_mode")
    if mode == "apikey" or (mode is None and data.get("OPENAI_API_KEY") is not None):  # codex reads any key, even "", without a mode as an API key
        return f"{auth} holds an API-key login"
    return None


# codex config keys (``-c key=value``) that pick its login or provider: set in ``extra_args``,
# they could override ``forced_login_method="chatgpt"`` or route calls to a paid provider.
CODEX_BILLING_KEYS = ("forced_login_method", "model_provider", "model_providers")


def _codex_billing_overrides(extra_args: Sequence[str]) -> list[str]:
    """The ``-c``/``--config`` overrides in ``extra_args`` that set a :data:`CODEX_BILLING_KEYS` key."""
    values = [b for a, b in zip(extra_args, extra_args[1:]) if a in ("-c", "--config")]
    values += [a.split("=", 1)[1] for a in extra_args if a.startswith("--config=")]
    values += [a[2:].removeprefix("=") for a in extra_args if a.startswith("-c") and a != "-c"]  # -ckey=value, -c=key=value
    return [v for v in values if v.split("=", 1)[0].strip().split(".")[0] in CODEX_BILLING_KEYS]


def api_billing_policy(
    backend: str,
    *,
    allow_api_billing: bool,
    env: Mapping[str, str] = os.environ,
    extra_args: Sequence[str] = (),
) -> None:
    """Check at run open that agent ``backend`` may run on subscription logins alone.

    Without ``allow_api_billing``, ``opencode`` is refused (``ValueError``): it keeps API keys
    and subscription logins in one credential store that the harness cannot filter. So is
    ``codex`` when its ``auth.json`` holds an API-key login (or cannot be read): codex, run with
    ``forced_login_method="chatgpt"``, would log out of it and delete the file; and so is
    ``codex`` with ``extra_args`` that set its login or provider (:data:`CODEX_BILLING_KEYS`).
    A host API key of the backend's (:data:`BACKEND_API_ENV`) that will not be passed on gets a
    one-line notice on stderr, as does ``claude_code`` on its stored login (no
    ``CLAUDE_CODE_OAUTH_TOKEN``, and no API key in use): the sandbox exposes that login
    read-only, its access token lasts about 8 h, and a refresh inside the sandbox cannot be
    saved."""
    if backend == "claude_code" and not env.get("CLAUDE_CODE_OAUTH_TOKEN") and not (
            allow_api_billing and env.get("ANTHROPIC_API_KEY")):
        print("notice: claude_code agents use the stored claude login read-only, whose access token "
              "lasts about 8 h; for long runs set CLAUDE_CODE_OAUTH_TOKEN from `claude setup-token` "
              "(docs/sandbox.md)", file=sys.stderr)
    if allow_api_billing or backend not in BACKEND_API_ENV:
        return
    if backend == "opencode":
        raise ValueError(
            "agent backend 'opencode': the harness uses subscription logins only by default, and "
            "opencode keeps API keys and subscription logins in one credential store it cannot "
            "filter; set agent.allow_api_billing: true to use opencode (its calls may bill an API)"
        )
    if backend == "codex" and (overrides := _codex_billing_overrides(list(extra_args))):
        raise ValueError(
            f"agent backend 'codex': agent.options.extra_args set {overrides}, which pick codex's "
            f"login or provider; the harness uses the ChatGPT login only by default; drop them, or "
            f"set agent.allow_api_billing: true"
        )
    if backend == "codex" and (reason := _codex_api_key_login(env)):
        raise ValueError(
            f"agent backend 'codex': {reason}, but the harness uses subscription logins only by "
            f"default; run `codex login` and sign in with ChatGPT, which rewrites the file as a "
            f"ChatGPT login, or set agent.allow_api_billing: true to bill the API"
        )
    held = sorted(name for name in BACKEND_API_ENV[backend] if env.get(name))
    if held:
        print(f"notice: {', '.join(held)} set on the host but not passed to the {backend} agent, which uses "
              f"its subscription login (set agent.allow_api_billing: true to bill the API instead)",
              file=sys.stderr)


def agent_network_policy(
    backend: str, *, allow_agent_network_on_macos: bool, platform: str = sys.platform
) -> dict:
    """Check that the run may use agent ``backend`` here, and return the provenance record
    for ``run.json``.

    On macOS, Seatbelt cannot block network for an agent's tool subprocesses while its CLI
    still reaches the LLM API, so a real (non-stub) agent's shell commands always have the
    network there, and sandboxed code can read other processes' arguments and environments
    (``KERN_PROCARGS2``). Such runs are refused (``ValueError``) unless the config sets
    ``allow_agent_network_on_macos: true``; with it, a ``UserWarning`` is issued and the
    record says so (``agent_network_unenforceable``)."""
    unenforceable = platform == "darwin" and backend != "stub"
    if unenforceable and not allow_agent_network_on_macos:
        raise ValueError(
            f"agent backend {backend!r} on macOS: the sandbox cannot block network for the "
            f"agent's shell commands; run on Linux, or set allow_agent_network_on_macos: true"
        )
    if unenforceable:
        warnings.warn(
            f"agent backend {backend!r} on macOS (allow_agent_network_on_macos: true): the "
            f"agent's shell commands have unrestricted network, and may read secrets from the "
            f"environments of the user's other processes; macOS runs are for development and "
            f"stub agents, real-agent runs belong on Linux (docs/sandbox.md)",
            UserWarning,
            stacklevel=2,
        )
    return {
        "platform": platform,
        "allow_agent_network_on_macos": allow_agent_network_on_macos,
        "agent_network_unenforceable": unenforceable,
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
    # bin/<cli> -> its install prefix; a Homebrew cask wrapper script -> the cask's version dir.
    up = resolved.parent.name in ("bin", HOMEBREW_WRAPPERS)
    prefix = resolved.parent.parent if up else resolved.parent
    if user_home is not None:
        home = Path(user_home).resolve()
        if prefix == home / ".local" or home.is_relative_to(prefix):
            prefix = resolved.parent
    mount = prefix if _outside_system_dirs(prefix) else None
    return str(resolved), mount


def _symlinks_on_path(path: str | Path) -> list[Path]:
    """Every symbolic link met while resolving ``path``; Seatbelt must let each be read for an
    ``exec`` of ``path`` to succeed."""
    links: list[Path] = []
    current = Path(os.path.abspath(path))
    for _ in range(40):  # the kernel's own symlink limit
        for i in range(1, len(current.parts) + 1):
            prefix = Path(*current.parts[:i])
            if prefix.is_symlink():
                links.append(prefix)
                target = prefix.parent / os.readlink(prefix)
                current = Path(os.path.normpath(target.joinpath(*current.parts[i:])))
                break
        else:
            break
    return links


def _cli_runtime(executable: str, *, user_home: Path | None = None) -> Path | None:
    """The install prefix of a script CLI's interpreter (``#!/usr/bin/env node`` -> node's), or
    ``None`` for a binary or a system interpreter."""
    try:
        with open(executable, "rb") as fh:
            first = fh.readline(512)
    except OSError:
        return None
    if not first.startswith(b"#!"):
        return None
    words = first[2:].decode("utf-8", errors="replace").split()
    if not words:
        return None
    interpreter = words[1] if Path(words[0]).name == "env" and len(words) > 1 else words[0]
    try:
        return _cli_mount_target(interpreter, user_home=user_home)[1]
    except RuntimeError:
        return None


def _credential_links(
    backend: str,
    *,
    user_home: Path,
    sandbox_home: Path,
    env: Mapping[str, str],
    platform: str = sys.platform,
    allow_api_billing: bool = False,
) -> list[tuple[Path, Path]]:
    """``(host path, path inside the sandbox)`` for the files a CLI's subscription login
    needs, and only those (``docs/sandbox.md``). Missing host paths are left out.

    - ``claude_code``: nothing when ``CLAUDE_CODE_OAUTH_TOKEN`` is set (or, with
      ``allow_api_billing``, ``ANTHROPIC_API_KEY``); else the login keychain directory (macOS)
      or ``~/.claude/.credentials.json``.
    - ``codex``: ``$CODEX_HOME/auth.json`` (default ``~/.codex``), at ``~/.codex/auth.json``.
    - ``agy``: the login keychain directory (macOS only).
    - ``opencode``: ``~/.local/share/opencode/auth.json``, under the agent's ``XDG_DATA_HOME``.
    """
    links: list[tuple[Path, Path]] = []
    keychains = Path("Library") / "Keychains"
    if backend == "claude_code":
        if not (env.get("CLAUDE_CODE_OAUTH_TOKEN") or (allow_api_billing and env.get("ANTHROPIC_API_KEY"))):
            rel = keychains if platform == "darwin" else Path(".claude") / ".credentials.json"
            links.append((user_home / rel, sandbox_home / rel))
    elif backend == "agy" and platform == "darwin":
        links.append((user_home / keychains, sandbox_home / keychains))
    elif backend == "codex":
        codex_home = Path(env["CODEX_HOME"]) if env.get("CODEX_HOME") else user_home / ".codex"
        links.append((codex_home / "auth.json", sandbox_home / ".codex" / "auth.json"))
    elif backend == "opencode":
        data_home = Path(env.get("XDG_DATA_HOME") or sandbox_home / ".local" / "share")
        links.append((user_home / ".local" / "share" / "opencode" / "auth.json", data_home / "opencode" / "auth.json"))
    return [(src.resolve(), dst) for src, dst in links if src.exists()]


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
    """Wrap a model worker command in Linux bubblewrap (network, PID, IPC, UTS, and filesystem isolated)."""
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

    args = [bwrap, "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--unshare-net",
            "--die-with-parent"]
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
    allow_api_billing: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Wrap a coding agent CLI in Linux bubblewrap (PID, IPC, UTS and filesystem isolated; private
    home/tmp holding only the CLI's login files, bound read-only: :func:`_credential_links`).
    ``allow_api_billing`` passes the backend's API keys (:func:`agent_environment`)."""
    bwrap = bwrap_path or shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError(
            "Sandboxed agents on Linux require bubblewrap (`bwrap`) on PATH."
        )
    raw_env = os.environ if env is None else env
    clean_env = agent_environment(raw_env, backend, allow_api_billing=allow_api_billing)
    user_home = Path(raw_env.get("HOME") or Path.home()).resolve()
    workspace = Path(workspace).resolve()
    agent_dir = Path(agent_dir).resolve()
    scratch = agent_dir / SCRATCH_NAME
    private_home = agent_dir / HOME_NAME
    workspace.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    private_home.mkdir(parents=True, exist_ok=True)

    args = [bwrap, "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--die-with-parent"]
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
    cli_mounts = [m for m in (cli_mount, _cli_runtime(executable, user_home=user_home)) if m is not None]
    for mount in _outermost(cli_mounts):
        args += ["--ro-bind", str(mount), str(mount)]
    if shell_dir is not None:
        args += ["--ro-bind", str(Path(shell_dir).resolve()), str(AGENT_SHELL_MOUNT)]

    mounted_roots = [
        *map(Path, SYSTEM_DIRS),
        *(dst for _, dst in python_mounts),
        *ro_paths,
        *cli_mounts,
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
    if backend == "codex":
        clean_env["CODEX_HOME"] = str(user_home / ".codex")
    for src, dst in _credential_links(
        backend, user_home=user_home, sandbox_home=user_home, env=raw_env, platform="linux",
        allow_api_billing=allow_api_billing,
    ):
        args += ["--ro-bind-try", str(src), str(dst)]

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


def _python_read_paths() -> list[Path]:
    """The Python runtime, venv and harness package, as both their real and linked paths."""
    return [path for pair in _python_install_mounts() for path in pair]


def _sbpl_read_allow(path: Path) -> str:
    kind = "subpath" if Path(path).is_dir() else "literal"
    return " ".join(f"({kind} {_sbpl_quote(v)})" for v in _path_variants([path]))


def _seatbelt_profile(
    *,
    readable: Sequence[Path],
    writable: Sequence[Path],
    blocked: Sequence[Path],
    allow_network: bool,
    dev_writable: Sequence[str],
    denied_services: Sequence[str] = MACOS_DENIED_SERVICES,
) -> str:
    """SBPL profile shared by workers and agents: reads denied except the system, ``readable``
    and ``writable``; the harness package's import root may be listed but nothing in it read;
    ``blocked`` denied even inside those; writes only in ``writable``; no POSIX/System V IPC
    and no ``denied_services``. With ``allow_network``, outbound Unix-domain sockets are still
    denied except :data:`MACOS_RESOLVER_SOCKET`. Later rules win in SBPL."""
    lines = ["(version 1)", "(allow default)"]
    if not allow_network:
        lines.append("(deny network*)")
    else:
        lines.append("(deny network-outbound (remote unix-socket))")
        for v in _path_variants([MACOS_RESOLVER_SOCKET]):
            lines.append(f"(allow network-outbound (remote unix-socket (path-literal {_sbpl_quote(v)})))")
    lines += [
        "(deny file-write*)",
        "(allow file-write* " + " ".join(f"(literal {_sbpl_quote(d)})" for d in dev_writable) + ")",
        "(deny file-read*)",
        '(allow file-read* (literal "/"))',
        "(allow file-read-metadata " + " ".join(f"(literal {_sbpl_quote(l)})" for l in MACOS_ROOT_LINKS) + ")",
    ]
    for p in MACOS_SYSTEM_READ_PATHS:
        lines.append(f"(allow file-read* (subpath {_sbpl_quote(p)}))")
    for p in readable:
        lines.append(f"(allow file-read* {_sbpl_read_allow(p)})")
    # The harness package's import root (``src/`` in an editable install) must be listable.
    package_root = Path(auto_psych_harness.__file__).resolve().parent.parent
    for p in _path_variants([package_root]):
        lines.append(f"(allow file-read-data file-read-metadata (literal {_sbpl_quote(p)}))")
    for p in _path_variants(blocked):
        lines.append(f"(deny file-read* (subpath {_sbpl_quote(p)}))")
    # stat (not list) the ancestors of every allowed path, e.g. a workspace under a blocked run_dir.
    for anc in _ancestors([*readable, *writable]):
        lines.append(f"(allow file-read-metadata (literal {_sbpl_quote(anc)}))")
    for p in _path_variants(writable):
        lines.append(f"(allow file-read* (subpath {_sbpl_quote(p)}))")
        lines.append(f"(allow file-write* (subpath {_sbpl_quote(p)}))")
    lines.append("(deny ipc-posix* ipc-sysv*)")
    lines.append(
        "(deny mach-lookup " + " ".join(f"(global-name {_sbpl_quote(n)})" for n in denied_services) + ")"
    )
    return "\n".join(lines) + "\n"


def seatbelt_worker_profile(
    *,
    workdir: Path,
    blocked_paths: Sequence[Path] = (),
    readable_paths: Sequence[Path] = (),
) -> str:
    """macOS Seatbelt profile for a model worker: no network; reads only the system, the Python
    runtime and venv, ``readable_paths`` (the task's code) and ``workdir`` (where the worker
    starts); writes only in ``workdir``; ``blocked_paths`` unreadable; no IPC, stash services
    or keychain (:data:`MACOS_KEYCHAIN_SERVICES`)."""
    return _seatbelt_profile(
        readable=[*_python_read_paths(), *readable_paths],
        writable=[workdir],
        blocked=blocked_paths,
        allow_network=False,
        dev_writable=("/dev/null", "/dev/zero"),
        denied_services=(*MACOS_DENIED_SERVICES, *MACOS_KEYCHAIN_SERVICES),
    )


def seatbelt_agent_profile(
    *,
    workspace: Path,
    tmpdir: Path,
    blocked_paths: Sequence[Path] = (),
    allow_network: bool = True,
    extra_writable: Sequence[Path] = (),
    readable_paths: Sequence[Path] = (),
) -> str:
    """macOS Seatbelt profile for a coding agent: reads only the system, the Python runtime and
    venv, ``readable_paths`` (the CLI, its login, the caller's) and its writable dirs; writes
    only in workspace/tmp/extra; ``blocked_paths`` unreadable; no IPC or stash services; no
    Unix-domain sockets but the resolver's."""
    return _seatbelt_profile(
        readable=[*_python_read_paths(), *readable_paths],
        writable=[workspace, tmpdir, *extra_writable],
        blocked=blocked_paths,
        allow_network=allow_network,
        dev_writable=("/dev/null", "/dev/zero", "/dev/tty"),
    )


def seatbelt_worker_command(
    cmd: Sequence[str],
    *,
    workdir: Path,
    blocked_paths: Sequence[Path] = (),
    readable_paths: Sequence[Path] = (),
    env: Mapping[str, str] | None = None,
    sandbox_exec_path: str = MACOS_SANDBOX_EXEC,
) -> tuple[list[str], dict[str, str]]:
    """Wrap a model worker command in macOS ``/usr/bin/sandbox-exec`` (:func:`seatbelt_worker_profile`).
    The caller starts it in ``workdir`` (``worker.run_job`` does)."""
    if not Path(sandbox_exec_path).exists():
        raise RuntimeError(f"macOS sandbox tool {sandbox_exec_path!r} does not exist")
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    clean_env = worker_environment(os.environ if env is None else env)
    clean_env["HOME"] = str(workdir)
    clean_env["TMPDIR"] = str(workdir)
    clean_env["PYTHONPYCACHEPREFIX"] = str(workdir / ".pycache")
    profile = seatbelt_worker_profile(
        workdir=workdir, blocked_paths=blocked_paths, readable_paths=readable_paths
    )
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
    allow_api_billing: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Wrap a coding agent CLI in macOS ``/usr/bin/sandbox-exec`` (:func:`seatbelt_agent_profile`).
    ``allow_api_billing`` passes the backend's API keys (:func:`agent_environment`).

    The CLI runs by the path it was found at (a venv's ``python`` keeps its venv); its install
    prefix, a script CLI's interpreter prefix and every symbolic link leading to it are readable. Its login files are symbolic links in the private home (:func:`_credential_links`), and
    their targets are readable (never writable)."""
    if not Path(sandbox_exec_path).exists():
        raise RuntimeError(f"macOS sandbox tool {sandbox_exec_path!r} does not exist")
    raw_env = os.environ if env is None else env
    clean_env = agent_environment(raw_env, backend, allow_api_billing=allow_api_billing)
    user_home = Path(raw_env.get("HOME") or Path.home())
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
    if backend == "codex":
        clean_env["CODEX_HOME"] = str(private_home / ".codex")

    executable, cli_prefix = _cli_mount_target(cmd[0], user_home=user_home)
    found = cmd[0] if Path(cmd[0]).is_absolute() else shutil.which(cmd[0])
    runtime = _cli_runtime(executable, user_home=user_home)
    cli_paths = [m for m in (cli_prefix, runtime) if m is not None]
    cli_paths += [Path(executable), *_symlinks_on_path(found)]
    credentials = []
    for src, dst in _credential_links(
        backend, user_home=user_home, sandbox_home=private_home, env=raw_env, platform="darwin",
        allow_api_billing=allow_api_billing,
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_symlink():
            dst.symlink_to(src)
        credentials.append(src)

    profile = seatbelt_agent_profile(
        workspace=workspace,
        tmpdir=scratch,
        blocked_paths=blocked_paths,
        allow_network=allow_network,
        extra_writable=[private_home, *extra_writable],
        readable_paths=[*cli_paths, *credentials, *readable_paths],
    )
    return [sandbox_exec_path, "-p", profile, str(found), *cmd[1:]], clean_env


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
                cmd, workdir=workdir, blocked_paths=blocked_paths, readable_paths=readable_paths, env=env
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
    allow_api_billing: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Wrap a coding agent command with the current OS's sandbox (``allow_api_billing``: pass
    the backend's API keys)."""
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
                allow_api_billing=allow_api_billing,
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
                allow_api_billing=allow_api_billing,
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
    """Probe the current host's OS sandbox (read block, write block, network block).

    The probe worker gets a readable directory (``ro_dir``) holding a file it must read and a
    blocked subdirectory it must not, so ``blocked_paths`` masking inside a readable path is
    exercised (``--tmpfs`` over ``--ro-bind`` on Linux, ``deny`` after ``allow`` on macOS). It
    must also fail to read an unlisted file, to write into ``ro_dir`` or the venv
    (``sys.prefix``, which it can read), and to connect out. No write target is an unlisted path
    under ``/tmp``: on Linux ``bwrap`` binds ``workdir`` over ``/tmp``, so such a path is writable
    there (the write lands in ``workdir``) and would fail the probe falsely.
    """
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
        ro_dir = root / "ro"
        secret_dir = ro_dir / "secret"
        workdir.mkdir()
        secret_dir.mkdir(parents=True)
        visible = ro_dir / "visible.txt"
        visible.write_text("VISIBLE", encoding="utf-8")
        secret = secret_dir / "hidden.txt"
        secret.write_text("SECRET", encoding="utf-8")
        unlisted = root / "unlisted.txt"
        unlisted.write_text("UNLISTED", encoding="utf-8")
        # The venv: readable by workers, writable on the host, outside /tmp, and worth tampering with.
        venv_file = Path(sys.prefix) / f".aph-sandbox-probe-{uuid.uuid4().hex}"
        probe = (
            "import socket\n"
            "from pathlib import Path\n"
            f"Path({str(workdir / 'ok')!r}).write_text('ok')\n"
            f"if Path({str(visible)!r}).read_text() != 'VISIBLE':\n"
            "    raise SystemExit('ro-not-readable')\n"
            f"for blocked in ({str(secret)!r}, {str(unlisted)!r}):\n"
            "    try:\n"
            "        Path(blocked).read_text()\n"
            "        raise SystemExit('read-not-blocked')\n"
            "    except OSError:\n"
            "        pass\n"
            f"for target in ({str(ro_dir / 'outside.txt')!r}, {str(venv_file)!r}):\n"
            "    try:\n"
            "        Path(target).write_text('no')\n"
            "        raise SystemExit('write-not-blocked')\n"
            "    except OSError:\n"
            "        pass\n"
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
                readable_paths=[ro_dir],
                blocked_paths=[secret_dir],
                env=os.environ,
            )
            res = subprocess.run(cmd, env=env, cwd=workdir, capture_output=True, text=True, timeout=30)
        except Exception as exc:  # noqa: BLE001
            return SandboxCheck(sys.platform, mechanism, False, f"probe error: {exc}")
        finally:
            venv_file.unlink(missing_ok=True)  # only there if the sandbox let the probe write it
        if res.returncode != 0 or "SANDBOX-OK" not in res.stdout:
            return SandboxCheck(
                sys.platform,
                mechanism,
                False,
                f"probe failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-300:]}",
            )
        return SandboxCheck(sys.platform, mechanism, True, "ok")
