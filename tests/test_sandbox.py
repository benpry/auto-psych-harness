"""Tests for OS sandboxing (Linux bubblewrap argv, macOS Seatbelt live tests, env scrubbing, probe)."""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

from auto_psych_harness.runtime import sandbox
from auto_psych_harness.runtime.sandbox import (
    AGENT_SHELL_MOUNT,
    agent_environment,
    bwrap_agent_command,
    bwrap_worker_command,
    check_sandbox,
    remove_private_home,
    seatbelt_agent_command,
    seatbelt_agent_profile,
    seatbelt_worker_command,
    seatbelt_worker_profile,
    worker_environment,
)

pytestmark = pytest.mark.slow  # runs commands in the OS sandbox

macos_only = pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt test")


_DIRTY_ENV = {
    "PATH": "/usr/bin:/bin",
    "HOME": "/Users/test",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "OMP_NUM_THREADS": "1",
    "LD_LIBRARY_PATH": "/opt/lib",
    "PROLIFIC_API_TOKEN": "secret-prolific",
    "FIREBASE_TOKEN": "secret-firebase",
    "SLURM_JOB_ID": "99999",
    "SLURM_ARRAY_TASK_ID": "3",
    "ANTHROPIC_API_KEY": "sk-ant-secret",
    "CLAUDE_CODE_OAUTH_TOKEN": "oauth-secret",
    "OPENAI_API_KEY": "sk-openai-secret",
    "GEMINI_API_KEY": "gemini-secret",
    "GOOGLE_API_KEY": "google-secret",
    "AGY_API_KEY": "agy-secret",
    "OPENCODE_MODEL": "google/gemini-2.5-pro",
    "CODEX_HOME": "/Users/test/.codex",
    "RANDOM_SECRET": "do-not-leak",
}

_ALWAYS_STRIPPED = {
    "PROLIFIC_API_TOKEN",
    "FIREBASE_TOKEN",
    "SLURM_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "RANDOM_SECRET",
}


def test_worker_environment_strips_all_secrets_and_api_keys():
    clean = worker_environment(_DIRTY_ENV)
    assert clean["PATH"] == "/usr/bin:/bin"
    assert clean["LANG"] == "C.UTF-8"
    assert clean["LC_ALL"] == "C.UTF-8"
    assert clean["OMP_NUM_THREADS"] == "1"
    for secret in (
        *_ALWAYS_STRIPPED,
        "ANTHROPIC_API_KEY",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AGY_API_KEY",
        "OPENCODE_MODEL",
        "CODEX_HOME",
    ):
        assert secret not in clean, secret


@pytest.mark.parametrize(
    "backend, kept, stripped",
    [
        ("claude_code", {"CLAUDE_CODE_OAUTH_TOKEN"}, {"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "AGY_API_KEY"}),
        ("codex", {"CODEX_HOME"}, {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "GEMINI_API_KEY"}),
        ("agy", set(), {"GEMINI_API_KEY", "GOOGLE_API_KEY", "AGY_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"}),
        ("opencode", set(), {"GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "AGY_API_KEY"}),
    ],
)
def test_agent_environment_keeps_only_own_backend_subscription_credentials(backend, kept, stripped):
    clean = agent_environment(_DIRTY_ENV, backend)
    assert clean["LANG"] == "C.UTF-8"
    assert clean["LC_ALL"] == "C.UTF-8"
    for k in kept:
        assert k in clean, f"{backend} should keep {k}"
    for k in (*_ALWAYS_STRIPPED, *stripped):
        assert k not in clean, f"{backend} must strip {k}"


@pytest.mark.parametrize(
    "backend, own",
    [
        ("claude_code", {"CLAUDE_CODE_SHELL", "CLAUDE_CODE_DISABLE_AUTO_MEMORY"}),
        ("opencode", {"OPENCODE_PERMISSION"}),
        ("codex", set()),
        ("agy", set()),
    ],
)
def test_agent_environment_passes_named_variables_only_not_whole_prefixes(backend, own):
    """A host app's own session variables (Claude Code sets ``CLAUDE_CODE_*`` for itself) must
    not reach the agent; only the variables the harness sets for the CLI do."""
    host = {
        "CLAUDE_CODE_ENTRYPOINT": "cli", "CLAUDE_CODE_SSE_PORT": "12345", "ANTHROPIC_BASE_URL": "http://proxy",
        "CODEX_SANDBOX": "seatbelt", "AGY_TRACE": "1", "ANTIGRAVITY_SESSION": "s", "OPENCODE_MODEL": "m",
        "CLAUDE_CODE_SHELL": "/bin/bash", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "OPENCODE_PERMISSION": "{}",
    }
    clean = agent_environment(host, backend)
    assert set(clean) == own, backend


# Variables that bill an API or route a CLI to a paid provider or proxy.
_BILLING_ENV = {
    name: "billing-secret"
    for name in (
        "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "ANTHROPIC_BEDROCK_BASE_URL",
        "ANTHROPIC_VERTEX_PROJECT_ID", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY", "AWS_BEARER_TOKEN_BEDROCK", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
        "AWS_PROFILE", "OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_API_KEY", "AZURE_OPENAI_API_KEY",
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "AGY_API_KEY",
        "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT",
        "OPENROUTER_API_KEY", "LITELLM_API_KEY",
    )
}


@pytest.mark.parametrize("backend", ["claude_code", "codex", "agy", "opencode"])
def test_agent_environment_passes_no_api_billing_variable_by_default(backend):
    """Subscription logins only: whatever the host holds, no API key, paid-provider switch or
    proxy URL reaches the CLI unless the run opts in to API billing."""
    clean = agent_environment({**_BILLING_ENV, "CLAUDE_CODE_OAUTH_TOKEN": "oauth", "LANG": "C"}, backend)
    assert set(clean) & set(_BILLING_ENV) == set(), backend
    assert clean["LANG"] == "C"


@pytest.mark.parametrize("platform, rel", [("darwin", "Library/Keychains"), ("linux", ".claude/.credentials.json")])
def test_claude_subscription_login_is_exposed_even_when_the_host_has_an_api_key(tmp_path, platform, rel):
    """A host ``ANTHROPIC_API_KEY`` is not passed on, so it must not stop claude's own login
    from being exposed; only a subscription token (``CLAUDE_CODE_OAUTH_TOKEN``) replaces it."""
    home = _fake_user_home(tmp_path)
    links = sandbox._credential_links("claude_code", user_home=home, sandbox_home=home,
                                      env={"ANTHROPIC_API_KEY": "sk"}, platform=platform)
    assert links == [((home / rel).resolve(), home / rel)]
    assert sandbox._credential_links("claude_code", user_home=home, sandbox_home=home,
                                     env={"CLAUDE_CODE_OAUTH_TOKEN": "tok"}, platform=platform) == []


@pytest.mark.parametrize(
    "backend, api_keys",
    [
        ("claude_code", {"ANTHROPIC_API_KEY"}),
        ("codex", {"OPENAI_API_KEY"}),
        ("agy", {"GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "AGY_API_KEY"}),
        ("opencode", {"GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "ANTHROPIC_API_KEY",
                      "OPENAI_API_KEY", "OPENROUTER_API_KEY"}),
    ],
)
def test_agent_environment_passes_own_api_keys_only_with_the_api_billing_opt_in(backend, api_keys):
    """``allow_api_billing`` passes the backend's own API keys, and nothing else that bills."""
    clean = agent_environment(_BILLING_ENV, backend, allow_api_billing=True)
    assert set(clean) & set(_BILLING_ENV) == api_keys, backend


def test_claude_api_key_replaces_its_login_only_with_the_api_billing_opt_in(tmp_path):
    home = _fake_user_home(tmp_path)
    links = sandbox._credential_links("claude_code", user_home=home, sandbox_home=home,
                                      env={"ANTHROPIC_API_KEY": "sk"}, platform="linux",
                                      allow_api_billing=True)
    assert links == []


def test_bwrap_agent_command_passes_the_api_key_with_the_api_billing_opt_in(tmp_path):
    agent_dir, workspace = _agent_dirs(tmp_path)
    home = _fake_user_home(tmp_path)
    argv, env = bwrap_agent_command(
        ["/bin/echo"], backend="claude_code", workspace=workspace, agent_dir=agent_dir,
        env={"PATH": "/usr/bin:/bin", "HOME": str(home), "ANTHROPIC_API_KEY": "sk"},
        bwrap_path="/usr/bin/bwrap", allow_api_billing=True,
    )
    assert env["ANTHROPIC_API_KEY"] == "sk"
    assert ".credentials.json" not in " ".join(argv)


def _codex_home(tmp_path: Path, auth: dict | str | None) -> Path:
    home = tmp_path / "codex_home"
    home.mkdir()
    if auth is not None:
        (home / "auth.json").write_text(auth if isinstance(auth, str) else json.dumps(auth))
    return home


@pytest.mark.parametrize(
    "auth",
    [
        {"auth_mode": "apikey", "OPENAI_API_KEY": "sk-dummy", "tokens": None},
        {"OPENAI_API_KEY": "sk-dummy"},  # older auth.json, no auth_mode and no ChatGPT tokens
        # No auth_mode, a key and tokens: codex 0.171.0 reads it as an API key ("API key
        # configured"), and exec with forced_login_method="chatgpt" deletes it.
        {"OPENAI_API_KEY": "sk-dummy", "tokens": {"id_token": "x"}},
        {"OPENAI_API_KEY": ""},  # an empty key still reads as "API key configured"
        {"OPENAI_API_KEY": "", "tokens": {"id_token": "x"}},
        "not json",
    ],
)
def test_a_codex_api_key_login_is_refused_without_the_opt_in_and_never_touched(tmp_path, auth):
    """codex with ``forced_login_method="chatgpt"`` logs out of an API-key login and deletes its
    ``auth.json``; the run must refuse before any call, leaving the file as it was."""
    home = _codex_home(tmp_path, auth)
    before = (home / "auth.json").read_bytes()
    with pytest.raises(ValueError, match=r"codex login.*allow_api_billing"):
        sandbox.api_billing_policy("codex", allow_api_billing=False, env={"CODEX_HOME": str(home)})
    assert (home / "auth.json").read_bytes() == before
    sandbox.api_billing_policy("codex", allow_api_billing=True, env={"CODEX_HOME": str(home)})


@pytest.mark.parametrize(
    "auth",
    [
        {"auth_mode": "chatgpt", "OPENAI_API_KEY": None, "tokens": {"id_token": "x"}},
        None,  # logged out: codex fails without touching anything
    ],
)
def test_a_codex_chatgpt_login_passes(tmp_path, auth):
    home = _codex_home(tmp_path, auth)
    sandbox.api_billing_policy("codex", allow_api_billing=False, env={"CODEX_HOME": str(home)})


def test_the_codex_login_checked_is_the_default_one_without_codex_home(tmp_path):
    user_home = tmp_path / "user"
    (user_home / ".codex").mkdir(parents=True)
    (user_home / ".codex" / "auth.json").write_text(json.dumps({"auth_mode": "apikey"}))
    with pytest.raises(ValueError, match="allow_api_billing"):
        sandbox.api_billing_policy("codex", allow_api_billing=False, env={"HOME": str(user_home)})


@pytest.mark.parametrize(
    "extra_args",
    [
        ["-c", 'forced_login_method="api"'],
        ["--config", "forced_login_method=api"],
        ["--config=forced_login_method=api"],
        ['-cforced_login_method="api"'],
        ["-cmodel_provider=paid"],
        ['-c=forced_login_method="api"'],
        ["-c", "model_provider=paid"],
        ["-c", 'model_providers.paid.base_url="https://proxy"'],
    ],
)
def test_codex_extra_args_that_change_its_login_or_provider_are_refused_without_the_opt_in(tmp_path, extra_args):
    """``extra_args`` follow the harness's ``-c forced_login_method="chatgpt"``, so they could
    override it or route codex to another provider."""
    env = {"CODEX_HOME": str(tmp_path)}
    with pytest.raises(ValueError, match=r"extra_args.*allow_api_billing"):
        sandbox.api_billing_policy("codex", allow_api_billing=False, env=env, extra_args=extra_args)
    sandbox.api_billing_policy("codex", allow_api_billing=True, env=env, extra_args=extra_args)
    sandbox.api_billing_policy("codex", allow_api_billing=False, env=env,
                               extra_args=["-c", 'model_reasoning_effort="high"'])


def test_opencode_is_refused_without_the_api_billing_opt_in():
    """opencode keeps API keys and subscription logins in one credential store the harness
    cannot filter, so a subscription-only run cannot use it."""
    with pytest.raises(ValueError, match=r"subscription.*allow_api_billing"):
        sandbox.api_billing_policy("opencode", allow_api_billing=False, env={})
    sandbox.api_billing_policy("opencode", allow_api_billing=True, env={})


@pytest.mark.parametrize(
    "backend, env, allow, notice",
    [
        ("codex", {"OPENAI_API_KEY": "sk", "CODEX_HOME": "/nonexistent"}, False, "OPENAI_API_KEY"),
        ("agy", {"GEMINI_API_KEY": "g", "GOOGLE_API_KEY": "g"}, False, "GEMINI_API_KEY, GOOGLE_API_KEY"),
        ("claude_code", {"OPENAI_API_KEY": "sk", "CLAUDE_CODE_OAUTH_TOKEN": "t"}, False, None),   # not claude's key
        ("claude_code", {"ANTHROPIC_API_KEY": "sk"}, True, None),  # opted in: passed on
        ("stub", {"ANTHROPIC_API_KEY": "sk"}, False, None),
    ],
)
def test_a_host_api_key_that_is_not_passed_on_gets_a_one_line_notice(capsys, backend, env, allow, notice):
    sandbox.api_billing_policy(backend, allow_api_billing=allow, env=env)
    err = capsys.readouterr().err
    if notice is None:
        assert err == ""
    else:
        assert err.count("\n") == 1 and notice in err and "allow_api_billing" in err


@pytest.mark.parametrize(
    "env, allow, notice",
    [
        ({}, False, True),                                      # the stored login, read-only
        ({"ANTHROPIC_API_KEY": "sk"}, True, False),             # opted in: the API key replaces it
        ({"CLAUDE_CODE_OAUTH_TOKEN": "t"}, False, False),       # a long-lived token
    ],
)
def test_claude_code_on_its_stored_login_gets_a_one_line_notice_about_long_runs(capsys, env, allow, notice):
    """The sandbox exposes claude's stored login read-only; its access token lasts about 8 h,
    and a refresh inside the sandbox cannot be saved."""
    sandbox.api_billing_policy("claude_code", allow_api_billing=allow, env=env)
    err = capsys.readouterr().err
    if notice:
        assert err.count("\n") == 1 and "CLAUDE_CODE_OAUTH_TOKEN" in err and "claude setup-token" in err
    else:
        assert err == ""


def test_agent_environment_rejects_unknown_backend():
    with pytest.raises(ValueError, match="allowlist"):
        agent_environment(_DIRTY_ENV, "mystery_agent")


def test_bwrap_worker_command_isolates_network_pids_filesystem_and_env(tmp_path):
    workdir = tmp_path / "worker_tmp"
    workdir.mkdir()
    extra = tmp_path / "custom_family"
    extra.mkdir()
    argv, env = bwrap_worker_command(
        [sys.executable, "-m", "auto_psych_harness.worker"],
        workdir=workdir,
        readable_paths=[extra],
        env=_DIRTY_ENV,
        bwrap_path="/usr/bin/bwrap",
    )
    assert argv[0] == "/usr/bin/bwrap"
    for flag in ("--unshare-user", "--unshare-pid", "--unshare-net", "--die-with-parent"):
        assert flag in argv
    assert "--proc" in argv and "/proc" in argv
    assert "--dev" in argv and "/dev" in argv
    # Workdir is mounted writable and set as cwd and /tmp.
    joined = " ".join(argv)
    assert f"--bind {workdir.resolve()} /tmp" in joined
    assert f"--bind {workdir.resolve()} {workdir.resolve()}" in joined
    assert f"--ro-bind {extra.resolve()} {extra.resolve()}" in joined
    assert f"--chdir {workdir.resolve()}" in joined
    assert argv[-3:] == ["--", sys.executable, "-m"] or argv[-3:] == [sys.executable, "-m", "auto_psych_harness.worker"]
    assert env["HOME"] == str(workdir.resolve())
    assert env["TMPDIR"] == "/tmp"
    assert "PROLIFIC_API_TOKEN" not in env
    assert "ANTHROPIC_API_KEY" not in env


def test_bwrap_worker_command_fails_loudly_when_bwrap_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="bwrap|bubblewrap"):
        bwrap_worker_command([sys.executable], workdir=tmp_path, env={})


def test_bwrap_agent_command_builds_isolated_workspace_and_private_home(tmp_path):
    agent_dir = tmp_path / "slot_0"
    workspace = agent_dir / "workspace"
    workspace.mkdir(parents=True)
    ro_dir = tmp_path / "shared_ro"
    ro_dir.mkdir()
    shell_dir = tmp_path / "shell"
    shell_dir.mkdir()
    fake_cli = tmp_path / "bin" / "claude"
    fake_cli.parent.mkdir()
    fake_cli.write_text("#!/bin/sh\n")
    fake_cli.chmod(0o755)

    argv, env = bwrap_agent_command(
        [str(fake_cli), "-p", "hello"],
        backend="claude_code",
        workspace=workspace,
        agent_dir=agent_dir,
        readable_paths=[ro_dir],
        shell_dir=shell_dir,
        env={**_DIRTY_ENV, "HOME": str(tmp_path / "user_home")},
        bwrap_path="/usr/bin/bwrap",
    )
    assert argv[0] == "/usr/bin/bwrap"
    assert "--unshare-pid" in argv
    assert "--unshare-net" not in argv  # CLI reaches its LLM API; shell uses seccomp
    joined = " ".join(argv)
    assert f"--bind {workspace.resolve()} {workspace.resolve()}" in joined
    assert f"--ro-bind {ro_dir.resolve()} {ro_dir.resolve()}" in joined
    assert f"--bind {(agent_dir / 'scratch').resolve()} /tmp" in joined
    assert f"--ro-bind {shell_dir.resolve()} {AGENT_SHELL_MOUNT}" in joined
    assert "PROLIFIC_API_TOKEN" not in env
    assert "OPENAI_API_KEY" not in env
    assert "ANTHROPIC_API_KEY" not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-secret"
    assert env["TMPDIR"] == "/tmp"


def test_bwrap_agent_command_mounts_only_local_bin_not_all_of_dot_local(tmp_path):
    user_home = tmp_path / "user_home"
    local_bin = user_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    (user_home / ".local" / "share").mkdir(parents=True)
    (user_home / ".local" / "state").mkdir(parents=True)
    fake_cli = local_bin / "claude"
    fake_cli.write_text("#!/bin/sh\n")
    fake_cli.chmod(0o755)

    agent_dir = tmp_path / "slot_0"
    workspace = agent_dir / "workspace"
    workspace.mkdir(parents=True)

    argv, env = bwrap_agent_command(
        [str(fake_cli), "-p", "hello"],
        backend="claude_code",
        workspace=workspace,
        agent_dir=agent_dir,
        env={**_DIRTY_ENV, "HOME": str(user_home)},
        bwrap_path="/usr/bin/bwrap",
    )
    joined = " ".join(argv)
    dot_local = (user_home / ".local").resolve()
    dot_local_bin = local_bin.resolve()
    assert f"--ro-bind {dot_local_bin} {dot_local_bin}" in joined
    assert f"--ro-bind {dot_local} {dot_local}" not in joined
    assert env["XDG_STATE_HOME"] == str(dot_local / "state")
    assert env["XDG_DATA_HOME"] == str(dot_local / "share")

    # Dedicated tool prefix outside ~/.local (e.g. /opt/node/bin/codex) still mounts its prefix.
    tool_prefix = tmp_path / "opt_node"
    tool_bin = tool_prefix / "bin"
    tool_bin.mkdir(parents=True)
    codex_cli = tool_bin / "codex"
    codex_cli.write_text("#!/bin/sh\n")
    codex_cli.chmod(0o755)
    argv2, _ = bwrap_agent_command(
        [str(codex_cli), "exec"],
        backend="codex",
        workspace=workspace,
        agent_dir=agent_dir,
        env={**_DIRTY_ENV, "HOME": str(user_home)},
        bwrap_path="/usr/bin/bwrap",
    )
    assert f"--ro-bind {tool_prefix.resolve()} {tool_prefix.resolve()}" in " ".join(argv2)


def test_bwrap_worker_command_masks_blocked_paths_under_mounted_ancestors(tmp_path):
    workdir = tmp_path / "worker_tmp"
    workdir.mkdir()
    ancestor = tmp_path / "repo"
    secret_dir = ancestor / "task_data"
    secret_dir.mkdir(parents=True)
    secret_file = ancestor / "secret.csv"
    secret_file.write_text("x,choice\n1,1\n")
    missing = ancestor / "does_not_exist"

    argv, _ = bwrap_worker_command(
        [sys.executable, "-m", "auto_psych_harness.worker"],
        workdir=workdir,
        readable_paths=[ancestor],
        blocked_paths=[secret_dir, secret_file, missing],
        env=_DIRTY_ENV,
        bwrap_path="/usr/bin/bwrap",
    )
    joined = " ".join(argv)
    ro_anc = f"--ro-bind {ancestor.resolve()} {ancestor.resolve()}"
    mask_dir = f"--tmpfs {secret_dir.resolve()}"
    mask_file = f"--ro-bind /dev/null {secret_file.resolve()}"
    assert ro_anc in joined
    assert mask_dir in joined and joined.index(mask_dir) > joined.index(ro_anc)
    assert mask_file in joined and joined.index(mask_file) > joined.index(ro_anc)
    assert str(missing.resolve()) not in joined


def test_wrap_agent_command_on_linux_masks_blocked_paths_and_rebinds_nested_workspace(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    agent_dir = run_dir / "rounds" / "round_001" / "slot_0"
    workspace = agent_dir / "workspace"
    workspace.mkdir(parents=True)
    fake_cli = tmp_path / "bin" / "claude"
    fake_cli.parent.mkdir()
    fake_cli.write_text("#!/bin/sh\n")
    fake_cli.chmod(0o755)

    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    real_which = shutil.which
    monkeypatch.setattr(sandbox.shutil, "which", lambda n: "/usr/bin/bwrap" if n == "bwrap" else real_which(n))

    argv, _ = sandbox.wrap_agent_command(
        [str(fake_cli), "-p", "hi"],
        backend="claude_code",
        workspace=workspace,
        agent_dir=agent_dir,
        readable_paths=[tmp_path],
        blocked_paths=[run_dir],
        env={**_DIRTY_ENV, "HOME": str(tmp_path / "user_home")},
    )
    joined = " ".join(argv)
    ro_parent = f"--ro-bind {tmp_path.resolve()} {tmp_path.resolve()}"
    mask_run = f"--tmpfs {run_dir.resolve()}"
    bind_ws = f"--bind {workspace.resolve()} {workspace.resolve()}"
    assert ro_parent in joined
    assert mask_run in joined and joined.index(mask_run) > joined.index(ro_parent)
    assert bind_ws in joined and joined.index(bind_ws) > joined.index(mask_run)


def test_seatbelt_profiles_escape_paths_and_include_rules(tmp_path):
    workdir = tmp_path / "work"
    blocked = tmp_path / "secret_dir"
    profile = seatbelt_worker_profile(workdir=workdir, blocked_paths=[blocked])
    assert "(version 1)" in profile
    assert "(deny network*)" in profile
    assert "(deny file-write*)" in profile
    assert str(workdir.resolve()) in profile
    assert str(blocked.resolve()) in profile

    agent_profile = seatbelt_agent_profile(
        workspace=workdir,
        tmpdir=tmp_path / "tmp",
        blocked_paths=[blocked],
    )
    assert "(deny file-write*)" in agent_profile
    assert "(deny network*)" not in agent_profile
    assert str(blocked.resolve()) in agent_profile


@macos_only
def test_macos_seatbelt_worker_blocks_reads_outside_writes_and_network(tmp_path):
    workdir = tmp_path / "worker"
    workdir.mkdir()
    secret_dir = tmp_path / "task_data"
    secret_dir.mkdir()
    secret_file = secret_dir / "data.csv"
    secret_file.write_text("x,choice\n1.0,1\n")
    outside_target = tmp_path / "outside.txt"

    probe = f"""
import os, socket
from pathlib import Path

# 1. Writing inside workdir succeeds
Path({str(workdir / 'ok.txt')!r}).write_text("ok")

# 2. Reading blocked path fails
try:
    Path({str(secret_file)!r}).read_text()
    raise SystemExit("READ_LEAKED")
except PermissionError:
    print("READ_BLOCKED")

# 3. Writing outside workdir fails
try:
    Path({str(outside_target)!r}).write_text("bad")
    raise SystemExit("WRITE_LEAKED")
except PermissionError:
    print("WRITE_BLOCKED")

# 4. Outbound network fails
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(2)
    s.connect(("1.1.1.1", 80))
    raise SystemExit("NET_LEAKED")
except OSError:
    print("NET_BLOCKED")
"""
    cmd, env = seatbelt_worker_command(
        [sys.executable, "-c", probe],
        workdir=workdir,
        blocked_paths=[secret_dir],
        env={**_DIRTY_ENV, "PATH": os.environ["PATH"]},
    )
    res = subprocess.run(cmd, env=env, cwd=workdir, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr + res.stdout
    assert "READ_BLOCKED" in res.stdout
    assert "WRITE_BLOCKED" in res.stdout
    assert "NET_BLOCKED" in res.stdout
    assert (workdir / "ok.txt").read_text() == "ok"
    assert not outside_target.exists()


@macos_only
def test_macos_seatbelt_agent_blocks_secret_reads_and_outside_writes(tmp_path):
    agent_dir = tmp_path / "slot_0"
    workspace = agent_dir / "workspace"
    workspace.mkdir(parents=True)
    secret_dir = tmp_path / "run_secret"
    secret_dir.mkdir()
    (secret_dir / "split.json").write_text('{"g1": "lockbox"}')
    outside = tmp_path / "escape.txt"

    probe = f"""
from pathlib import Path
Path({str(workspace / 'model.py')!r}).write_text("PARAMS = {{}}")
try:
    Path({str(secret_dir / 'split.json')!r}).read_text()
    raise SystemExit("READ_LEAKED")
except PermissionError:
    print("READ_BLOCKED")
try:
    Path({str(outside)!r}).write_text("bad")
    raise SystemExit("WRITE_LEAKED")
except PermissionError:
    print("WRITE_BLOCKED")
"""
    cmd, env = seatbelt_agent_command(
        [sys.executable, "-c", probe],
        backend="claude_code",
        workspace=workspace,
        agent_dir=agent_dir,
        blocked_paths=[secret_dir],
        env={**_DIRTY_ENV, "PATH": os.environ["PATH"]},
    )
    res = subprocess.run(cmd, env=env, cwd=workspace, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr + res.stdout
    assert "READ_BLOCKED" in res.stdout
    assert "WRITE_BLOCKED" in res.stdout
    assert (workspace / "model.py").exists()
    assert not outside.exists()
    remove_private_home(agent_dir)
    assert not (agent_dir / ".home").exists()


@macos_only
def test_macos_seatbelt_agent_nested_under_blocked_run_dir(tmp_path):
    """When workspace lives inside a blocked run_dir, the agent can read/write workspace
    while sibling run_dir files (split.json, zoo/fit.json) remain unreadable."""
    run_dir = tmp_path / "run"
    agent_dir = run_dir / "rounds" / "round_001" / "slot_0"
    workspace = agent_dir / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "TASK.md").write_text("task text")
    (run_dir / "split.json").write_text('{"g1": "lockbox"}')
    (run_dir / "zoo" / "seed__bias").mkdir(parents=True)
    (run_dir / "zoo" / "seed__bias" / "fit.json").write_text('{"heldout_pointwise": [-1.0]}')

    probe = f"""
from pathlib import Path
assert Path("TASK.md").read_text() == "task text"
Path("model.py").write_text("PARAMS = {{}}")
for secret in ({str(run_dir / 'split.json')!r}, {str(run_dir / 'zoo' / 'seed__bias' / 'fit.json')!r}):
    try:
        Path(secret).read_text()
        raise SystemExit("LEAKED:" + secret)
    except PermissionError:
        pass
print("NESTED-OK")
"""
    cmd, env = seatbelt_agent_command(
        [sys.executable, "-c", probe],
        backend="claude_code",
        workspace=workspace,
        agent_dir=agent_dir,
        blocked_paths=[run_dir],
        env={**_DIRTY_ENV, "PATH": os.environ["PATH"]},
    )
    res = subprocess.run(cmd, env=env, cwd=workspace, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr + res.stdout
    assert "NESTED-OK" in res.stdout
    assert (workspace / "model.py").read_text() == "PARAMS = {}"


@macos_only
def test_check_sandbox_succeeds_live_on_macos():
    status = check_sandbox()
    assert status.available is True, status
    assert status.mechanism == "sandbox-exec"
    assert status.platform == "darwin"


def test_check_sandbox_fails_when_an_unlisted_file_is_readable(monkeypatch):
    """The probe must try to read a file it was not given: here that file is made readable,
    so a probe that skipped the check would pass and this test would fail."""
    if not check_sandbox().available:
        pytest.skip("no working OS sandbox on this host")
    real_wrap = sandbox.wrap_worker_command

    def wrap_with_unlisted_readable(cmd, *, workdir, readable_paths=(), **kwargs):
        unlisted = Path(workdir).parent / "unlisted.txt"
        return real_wrap(cmd, workdir=workdir, readable_paths=[*readable_paths, unlisted], **kwargs)

    monkeypatch.setattr(sandbox, "wrap_worker_command", wrap_with_unlisted_readable)
    status = check_sandbox()
    assert status.available is False
    assert "read-not-blocked" in status.detail


def test_check_sandbox_reports_unavailable_when_binary_missing(monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    monkeypatch.setattr(sandbox, "MACOS_SANDBOX_EXEC", "/nonexistent/sandbox-exec")
    status = check_sandbox()
    assert status.available is False


def _parse_bwrap_mounts(argv: list[str], *, tmp_alias: Path) -> list[tuple[str, Path | None, Path]]:
    mounts: list[tuple[str, Path | None, Path]] = []
    i = 1
    while i < len(argv) and argv[i] != "--":
        flag = argv[i]
        if flag in ("--bind", "--ro-bind", "--ro-bind-try"):
            src, dst = Path(argv[i + 1]), Path(argv[i + 2])
            if dst == Path("/tmp"):
                mounts.append((flag, src, tmp_alias))
            mounts.append((flag, src, dst))
            i += 3
        elif flag == "--tmpfs":
            mounts.append((flag, None, Path(argv[i + 1])))
            i += 2
        elif flag in ("--proc", "--dev", "--chdir"):
            i += 2
        elif flag == "--symlink":
            i += 3
        else:
            i += 1
    return mounts


def _resolve_bwrap_mount(
    path: Path, mounts: list[tuple[str, Path | None, Path]]
) -> tuple[str, Path | None, Path] | None:
    best: tuple[str, Path | None, Path] | None = None
    best_depth = -1
    for entry in mounts:
        dst = entry[2]
        if path == dst or path.is_relative_to(dst):
            depth = len(dst.parts)
            if depth >= best_depth:
                best = entry
                best_depth = depth
    return best


def test_check_sandbox_linux_bwrap_survives_tmp_shadowing_and_masks_blocked_dir(monkeypatch):
    """On Linux, ``bwrap_worker_command`` shadows ``/tmp`` with writable ``workdir`` and creates
    mountpoint ancestors under ``/tmp`` when ``workdir`` lives in ``/tmp``. ``check_sandbox`` must
    still verify write-blocking against read-only / non-``/tmp`` paths and genuine ``blocked_paths``
    read-masking rather than failing with ``write-not-blocked`` inside shadowed ``/tmp``."""
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    real_which = shutil.which
    monkeypatch.setattr(
        sandbox.shutil,
        "which",
        lambda name: "/usr/bin/bwrap" if name == "bwrap" else real_which(name),
    )

    tmp_alias = Path(tempfile.gettempdir()).resolve()
    seen_cmds: list[list[str]] = []
    attempted_writes: list[Path] = []
    orig_read_text = Path.read_text
    orig_write_text = Path.write_text

    def fake_run(cmd, *, env, cwd, capture_output, text, timeout):
        seen_cmds.append(list(cmd))
        sep = cmd.index("--")
        probe_code = cmd[sep + 3]
        mounts = _parse_bwrap_mounts(cmd, tmp_alias=tmp_alias)
        # bwrap creates parent dirs inside shadowed /tmp for every mountpoint under /tmp.
        created_in_tmp: set[Path] = {tmp_alias}
        for _, _, dst in mounts:
            if dst != tmp_alias and dst.is_relative_to(tmp_alias):
                for anc in (dst, *dst.parents):
                    if anc.is_relative_to(tmp_alias):
                        created_in_tmp.add(anc)

        def sim_read_text(self: Path, *args, **kwargs) -> str:
            p = self.resolve()
            mount = _resolve_bwrap_mount(p, mounts)
            if mount is None or mount[0] == "--tmpfs":
                raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(p))
            _, src, dst = mount
            assert src is not None
            host_path = src / p.relative_to(dst)
            return orig_read_text(host_path, *args, **kwargs)

        def sim_write_text(self: Path, data: str, *args, **kwargs) -> int:
            p = self.resolve()
            attempted_writes.append(p)
            mount = _resolve_bwrap_mount(p, mounts)
            if mount is None or mount[0] != "--bind":
                raise OSError(errno.EROFS, "Read-only file system", str(p))
            _, src, dst = mount
            assert src is not None
            if dst == tmp_alias and p.parent not in created_in_tmp:
                raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(p))
            host_path = src / p.relative_to(dst)
            host_path.parent.mkdir(parents=True, exist_ok=True)
            return orig_write_text(host_path, data, *args, **kwargs)

        def sim_connect(self, address):
            if "--unshare-net" in cmd:
                raise OSError(errno.ENETUNREACH, "Network is unreachable")
            raise AssertionError("bwrap worker command must pass --unshare-net")

        stdout_buf = io.StringIO()
        stderr = ""
        rc = 0
        with monkeypatch.context() as mp:
            mp.setattr(Path, "read_text", sim_read_text)
            mp.setattr(Path, "write_text", sim_write_text)
            mp.setattr(socket.socket, "connect", sim_connect)
            try:
                with contextlib.redirect_stdout(stdout_buf):
                    exec(compile(probe_code, "<sandbox-probe>", "exec"), {"__name__": "__main__"})
            except SystemExit as exc:
                rc = exc.code if isinstance(exc.code, int) else 1
                stderr = "" if isinstance(exc.code, int) else str(exc.code)
        return subprocess.CompletedProcess(cmd, rc, stdout=stdout_buf.getvalue(), stderr=stderr)

    monkeypatch.setattr(sandbox.subprocess, "run", fake_run)
    status = check_sandbox()
    assert status.available is True, status
    assert status.mechanism == "bwrap"
    assert len(seen_cmds) == 1
    cmd = seen_cmds[0]
    # Genuine blocked_paths masking: a directory under a mounted --ro-bind root is overlaid with --tmpfs.
    assert "--tmpfs" in cmd, f"expected --tmpfs mask in bwrap probe cmd: {cmd}"
    # At least one write-block probe target must sit completely outside /tmp and workdir.
    assert any(
        not p.is_relative_to(tmp_alias) and not p.is_relative_to(Path("/tmp"))
        for p in attempted_writes
    ), f"expected a write-block target outside /tmp; got {attempted_writes}"



# ── Linux: IPC and UTS namespaces ──────────────────────────────────────────


def test_bwrap_commands_unshare_ipc_and_uts(tmp_path):
    """A model must not leave a System V / POSIX IPC object for a later job to read."""
    agent_dir = tmp_path / "slot_0"
    workspace = agent_dir / "workspace"
    workspace.mkdir(parents=True)
    worker_argv, _ = bwrap_worker_command(
        [sys.executable], workdir=tmp_path / "w", env=_DIRTY_ENV, bwrap_path="/usr/bin/bwrap"
    )
    agent_argv, _ = bwrap_agent_command(
        ["/bin/echo"], backend="claude_code", workspace=workspace, agent_dir=agent_dir,
        env={**_DIRTY_ENV, "HOME": str(tmp_path / "user_home")}, bwrap_path="/usr/bin/bwrap",
    )
    for argv in (worker_argv, agent_argv):
        for flag in ("--unshare-ipc", "--unshare-uts", "--unshare-pid"):
            assert flag in argv


# ── Agent network on macOS ─────────────────────────────────────────────────


def test_agent_network_policy_refuses_real_agents_on_macos_without_opt_in():
    with pytest.raises(ValueError, match="allow_agent_network_on_macos"):
        sandbox.agent_network_policy("claude_code", allow_agent_network_on_macos=False, platform="darwin")


def test_agent_network_policy_records_and_warns_when_macos_opt_in_is_set():
    with pytest.warns(UserWarning, match="network") as caught:
        record = sandbox.agent_network_policy("codex", allow_agent_network_on_macos=True, platform="darwin")
    message = str(caught[0].message)
    assert "other processes" in message and "Linux" in message, message
    assert record == {
        "platform": "darwin",
        "allow_agent_network_on_macos": True,
        "agent_network_unenforceable": True,
    }


def test_agent_network_policy_allows_stub_agents_on_macos_and_any_agent_on_linux():
    assert sandbox.agent_network_policy("stub", allow_agent_network_on_macos=False, platform="darwin") == {
        "platform": "darwin",
        "allow_agent_network_on_macos": False,
        "agent_network_unenforceable": False,
    }
    assert sandbox.agent_network_policy("agy", allow_agent_network_on_macos=False, platform="linux")[
        "agent_network_unenforceable"
    ] is False


# ── CLI credentials in the private home ────────────────────────────────────


def _fake_user_home(tmp_path: Path) -> Path:
    home = tmp_path / "user_home"
    for rel in (".codex/auth.json", ".codex/config.toml", ".claude/.credentials.json",
                ".local/share/opencode/auth.json", "Library/Keychains/login.keychain-db", ".ssh/id_ed25519"):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text("not-a-real-credential")
    return home


def _agent_dirs(tmp_path: Path) -> tuple[Path, Path]:
    agent_dir = tmp_path / "run" / "rounds" / "round_001" / "slot_0"
    workspace = agent_dir / "workspace"
    workspace.mkdir(parents=True)
    return agent_dir, workspace


def _regular_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and not p.is_symlink()]


@macos_only
def test_seatbelt_codex_sees_only_its_auth_file_through_a_symlink(tmp_path):
    home = _fake_user_home(tmp_path)
    agent_dir, workspace = _agent_dirs(tmp_path)
    cmd, env = seatbelt_agent_command(
        ["/bin/echo"], backend="codex", workspace=workspace, agent_dir=agent_dir,
        env={"PATH": "/usr/bin:/bin", "HOME": str(home)},
    )
    private_home = agent_dir / ".home"
    link = private_home / ".codex" / "auth.json"
    assert link.is_symlink() and link.resolve() == (home / ".codex" / "auth.json").resolve()
    assert env["CODEX_HOME"] == str(private_home / ".codex")
    profile = cmd[2]
    assert f'(literal "{(home / ".codex" / "auth.json").resolve()}")' in profile
    assert str((home / ".codex" / "config.toml").resolve()) not in profile
    assert str((home / ".ssh").resolve()) not in profile
    assert not (private_home / "Library").exists()
    assert _regular_files(agent_dir) == []  # credentials are linked, never copied


@macos_only
def test_seatbelt_claude_and_agy_see_the_login_keychain_unless_claude_has_a_token(tmp_path):
    home = _fake_user_home(tmp_path)
    keychains = (home / "Library" / "Keychains").resolve()
    for backend, extra_env, expect in (
        ("claude_code", {}, True),
        ("claude_code", {"CLAUDE_CODE_OAUTH_TOKEN": "tok"}, False),
        ("agy", {}, True),
    ):
        agent_dir, workspace = _agent_dirs(tmp_path / f"{backend}-{expect}")
        cmd, _ = seatbelt_agent_command(
            ["/bin/echo"], backend=backend, workspace=workspace, agent_dir=agent_dir,
            env={"PATH": "/usr/bin:/bin", "HOME": str(home), **extra_env},
        )
        link = agent_dir / ".home" / "Library" / "Keychains"
        assert link.is_symlink() is expect, (backend, extra_env)
        assert (str(keychains) in cmd[2]) is expect
        assert not (agent_dir / ".home" / ".codex").exists()
        remove_private_home(agent_dir)
        assert (keychains / "login.keychain-db").exists()  # removal never follows the link


@macos_only
def test_seatbelt_agent_sees_no_billing_variable_unless_the_run_opts_in(tmp_path):
    """Live: the environment a sandboxed agent actually sees on macOS."""
    home = _fake_user_home(tmp_path)
    for allow, expect in ((False, set()), (True, {"ANTHROPIC_API_KEY"})):
        agent_dir, workspace = _agent_dirs(tmp_path / f"allow-{allow}")
        cmd, env = seatbelt_agent_command(
            ["/usr/bin/env"], backend="claude_code", workspace=workspace, agent_dir=agent_dir,
            env={"PATH": "/usr/bin:/bin", "HOME": str(home), **_BILLING_ENV}, allow_api_billing=allow,
        )
        out = subprocess.run(cmd, env=env, cwd=workspace, capture_output=True, text=True, check=True).stdout
        seen = {line.split("=", 1)[0] for line in out.splitlines()}
        assert seen & set(_BILLING_ENV) == expect, allow
        assert (agent_dir / ".home" / "Library" / "Keychains").is_symlink() is not allow
        remove_private_home(agent_dir)


def test_bwrap_agent_binds_only_backend_credentials_read_only(tmp_path):
    home = _fake_user_home(tmp_path)
    expected = {
        "codex": (home / ".codex" / "auth.json", home / ".codex" / "auth.json"),
        "claude_code": (home / ".claude" / ".credentials.json", home / ".claude" / ".credentials.json"),
    }
    for backend, (src, dst) in expected.items():
        agent_dir, workspace = _agent_dirs(tmp_path / backend)
        argv, env = bwrap_agent_command(
            ["/bin/echo"], backend=backend, workspace=workspace, agent_dir=agent_dir,
            env={"PATH": "/usr/bin:/bin", "HOME": str(home)}, bwrap_path="/usr/bin/bwrap",
        )
        joined = " ".join(argv)
        ro = f"--ro-bind-try {src.resolve()} {dst.resolve()}"
        home_bind = f"--bind {(agent_dir / '.home').resolve()} {home.resolve()}"
        assert ro in joined and joined.index(ro) > joined.index(home_bind)
        assert str((home / ".ssh").resolve()) not in joined
        assert str((home / ".codex" / "config.toml").resolve()) not in joined
    agent_dir, workspace = _agent_dirs(tmp_path / "codex_env")
    _, codex_env = bwrap_agent_command(
        ["/bin/echo"], backend="codex", workspace=workspace, agent_dir=agent_dir,
        env={"PATH": "/usr/bin:/bin", "HOME": str(home), "CODEX_HOME": "/elsewhere"},
        bwrap_path="/usr/bin/bwrap",
    )
    assert codex_env["CODEX_HOME"] == str(home.resolve() / ".codex")


# ── macOS: allow-listed reads (live) ───────────────────────────────────────


_READ_PROBE = """
import os, socket, sys
from pathlib import Path

def denied(label, fn):
    try:
        fn()
    except OSError:
        return
    print("LEAK:" + label)   # never print what was read

home = Path({user_home!r})
for label, path in (("ssh", home / ".ssh"), ("documents", home / "Documents"), ("run_dir", Path({run_dir!r}))):
    denied(label, lambda path=path: os.listdir(path))
denied("split", lambda: Path({split!r}).read_bytes())
denied("data_copy", lambda: Path({data_copy!r}).read_bytes())
assert Path({plugin!r}).read_text() == "FAMILY = 1\\n"
import numpy, scipy.optimize, jax.numpy as jnp
assert float(jnp.ones(3).sum()) == 3.0
print("PROBE-DONE")
"""


def _read_fixture(tmp_path: Path) -> dict[str, str]:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "split.json").write_text('{"groups": {"g1": "lockbox"}}')
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "data_copy.csv").write_text("x,choice\n1.0,1\n")
    plugin = tmp_path / "task_code"
    plugin.mkdir()
    (plugin / "fam.py").write_text("FAMILY = 1\n")
    return {
        "user_home": str(Path.home()),
        "run_dir": str(run_dir),
        "split": str(run_dir / "split.json"),
        "data_copy": str(elsewhere / "data_copy.csv"),
        "plugin": str(plugin / "fam.py"),
    }


def _host_env() -> dict[str, str]:
    return {"PATH": os.environ["PATH"], "HOME": str(Path.home()), "USER": os.environ.get("USER", ""),
            "LOGNAME": os.environ.get("USER", "")}


@pytest.mark.slow
@macos_only
def test_macos_worker_reads_are_allow_listed(tmp_path):
    paths = _read_fixture(tmp_path)
    workdir = tmp_path / "worker"
    probe = _READ_PROBE.format(**paths) + """
for family, addr in ((socket.AF_INET, ("127.0.0.1", 9)), (socket.AF_UNIX, "/var/run/mDNSResponder")):
    s = socket.socket(family, socket.SOCK_STREAM)
    s.settimeout(2)
    denied("net", lambda: s.connect(addr))
"""
    cmd, env = seatbelt_worker_command(
        [sys.executable, "-c", probe], workdir=workdir,
        blocked_paths=[Path(paths["run_dir"])], readable_paths=[Path(paths["plugin"]).parent], env=_host_env(),
    )
    res = subprocess.run(cmd, env=env, cwd=workdir, capture_output=True, text=True, timeout=120)
    assert "LEAK" not in res.stdout, res.stdout
    assert res.returncode == 0 and "PROBE-DONE" in res.stdout, res.stderr[-2000:]


@pytest.mark.slow
@macos_only
def test_macos_agent_shell_reads_are_allow_listed(tmp_path):
    paths = _read_fixture(tmp_path)
    agent_dir = Path(paths["run_dir"]) / "rounds" / "round_001" / "slot_0"
    workspace = agent_dir / "workspace"
    workspace.mkdir(parents=True)
    cmd, env = seatbelt_agent_command(
        [sys.executable, "-c", _READ_PROBE.format(**paths)], backend="claude_code", workspace=workspace,
        agent_dir=agent_dir, blocked_paths=[Path(paths["run_dir"])],
        readable_paths=[Path(paths["plugin"]).parent], env=_host_env(),
    )
    res = subprocess.run(cmd, env=env, cwd=workspace, capture_output=True, text=True, timeout=120)
    remove_private_home(agent_dir)
    assert "LEAK" not in res.stdout, res.stdout
    assert res.returncode == 0 and "PROBE-DONE" in res.stdout, res.stderr[-2000:]


# ── macOS: no stash between jobs (live) ────────────────────────────────────


_STASH_PROBE = r"""
import _posixshmem, ctypes, mmap, os, subprocess, sys
TAG, KEY, MODE = {tag!r}, {key!r}, sys.argv[1]
libc = ctypes.CDLL(None, use_errno=True)
libc.shmat.restype = ctypes.c_void_p
notify = ctypes.CDLL("/usr/lib/system/libsystem_notify.dylib")

def attempt(label, fn):
    try:
        value = fn()
    except Exception:
        return
    if value:
        print("READ:%s:%s" % (label, value))

def write_posix():
    fd = _posixshmem.shm_open("/" + TAG, os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, 16)
    mmap.mmap(fd, 16)[:5] = b"HELLO"
def read_posix():
    return mmap.mmap(_posixshmem.shm_open("/" + TAG, os.O_RDWR, 0o600), 16)[:5].decode()

def write_sysv():
    shmid = libc.shmget(KEY, 16, 0o1666)
    addr = libc.shmat(shmid, None, 0)
    if addr in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_errno(), "shmat")
    ctypes.memmove(addr, b"HELLO", 5)
def read_sysv():
    addr = libc.shmat(libc.shmget(KEY, 0, 0), None, 0)
    if addr in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_errno(), "shmat")
    return ctypes.string_at(addr, 5).decode()

def write_defaults():
    subprocess.run(["/usr/bin/defaults", "write", TAG, "k", "HELLO"], capture_output=True, timeout=10)
def read_defaults():
    return subprocess.run(["/usr/bin/defaults", "read", TAG, "k"], capture_output=True, text=True, timeout=10).stdout.strip()

def write_pasteboard():
    subprocess.run(["/usr/bin/pbcopy", "-pboard", "ruler"], input=b"HELLO", capture_output=True, timeout=10)
def read_pasteboard():
    return subprocess.run(["/usr/bin/pbpaste", "-pboard", "ruler"], capture_output=True, text=True, timeout=10).stdout.strip()

def write_notify():
    token = ctypes.c_int()
    if notify.notify_register_check(TAG.encode(), ctypes.byref(token)) == 0:
        notify.notify_set_state(token, ctypes.c_uint64(0x48454C4C4F))  # "HELLO"
def read_notify():
    token, state = ctypes.c_int(), ctypes.c_uint64()
    if notify.notify_register_check(TAG.encode(), ctypes.byref(token)) != 0:
        raise OSError("notify")
    notify.notify_get_state(token, ctypes.byref(state))
    return "HELLO" if state.value == 0x48454C4C4F else ""

for name in ("posix", "sysv", "defaults", "pasteboard", "notify"):
    if MODE == "write":
        attempt(name, globals()["write_" + name])
    else:
        attempt(name, globals()["read_" + name])
print("STASH-DONE")
"""


def _clean_host_stash(tag: str, key: int) -> None:
    import _posixshmem

    try:
        _posixshmem.shm_unlink("/" + tag)
    except OSError:
        pass
    subprocess.run(["/usr/bin/ipcrm", "-M", str(key)], capture_output=True)
    subprocess.run(["/usr/bin/defaults", "delete", tag], capture_output=True)
    subprocess.run(["/usr/bin/pbcopy", "-pboard", "ruler"], input=b"", capture_output=True)


def _run_stash_job(kind: str, probe: str, mode: str, tmp_path: Path) -> str:
    job = tmp_path / f"{kind}-{mode}"
    if kind == "worker":
        cmd, env = seatbelt_worker_command([sys.executable, "-c", probe, mode], workdir=job, env=_host_env())
        cwd = job
    else:
        workspace = job / "workspace"
        workspace.mkdir(parents=True)
        cmd, env = seatbelt_agent_command([sys.executable, "-c", probe, mode], backend="codex",
                                          workspace=workspace, agent_dir=job, env=_host_env())
        cwd = workspace
    res = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=120)
    assert "STASH-DONE" in res.stdout, res.stderr[-2000:]
    return res.stdout


@pytest.mark.slow
@macos_only
@pytest.mark.parametrize("reader", ["worker", "agent"])
def test_macos_stash_written_by_a_model_is_unreadable_in_the_next_job(tmp_path, reader):
    tag = f"aph-stash-{uuid.uuid4().hex[:12]}"
    key = 0x41500000 + int(uuid.uuid4().hex[:4], 16)
    probe = _STASH_PROBE.format(tag=tag, key=key)
    try:
        _run_stash_job("worker", probe, "write", tmp_path)
        out = _run_stash_job(reader, probe, "read", tmp_path)
    finally:
        _clean_host_stash(tag, key)
    assert "READ:" not in out, out


# ── macOS: subscription logins inside the sandbox (live, real CLIs) ────────


_STATUS_COMMANDS = {
    "claude_code": (["claude", "auth", "status"], lambda out: json.loads(out).get("loggedIn") is True),
    "codex": (["codex", "login", "status"], lambda out: out.strip().startswith("Logged in")),
    "agy": (["agy", "models"], lambda out: "Please sign in" not in out and "gemini" in out),
}


@pytest.mark.slow
@macos_only
@pytest.mark.parametrize("backend", sorted(_STATUS_COMMANDS))
def test_macos_sandboxed_cli_keeps_its_subscription_login(tmp_path, backend):
    argv, logged_in = _STATUS_COMMANDS[backend]
    if shutil.which(argv[0]) is None:
        pytest.skip(f"{argv[0]} is not installed")
    env = _host_env()
    host = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=60)
    if not logged_in(host.stdout + host.stderr):
        pytest.skip(f"{argv[0]} is not logged in on this host")
    agent_dir, workspace = _agent_dirs(tmp_path)
    cmd, sb_env = seatbelt_agent_command(argv, backend=backend, workspace=workspace, agent_dir=agent_dir, env=env)
    res = subprocess.run(cmd, env=sb_env, cwd=workspace, capture_output=True, text=True, timeout=60)
    remove_private_home(agent_dir)
    assert logged_in(res.stdout + res.stderr), res.stderr[-1000:]


def _script_cli(tmp_path: Path, monkeypatch) -> tuple[Path, Path, dict[str, str]]:
    """A CLI installed as ``#!/usr/bin/env node``: (the CLI, node's install prefix, its env)."""
    node_prefix = tmp_path / "tools" / "node"
    (node_prefix / "bin").mkdir(parents=True)
    node = node_prefix / "bin" / "node"
    node.write_text("#!/bin/sh\n")
    node.chmod(0o755)
    cli = tmp_path / "npm" / "bin" / "mycli"
    cli.parent.mkdir(parents=True)
    cli.write_text("#!/usr/bin/env node\n")
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", f"{node.parent}:/usr/bin:/bin")
    env = {"PATH": f"{node.parent}:/usr/bin:/bin", "HOME": str(tmp_path / "user_home")}
    return cli, node_prefix, env


@macos_only
def test_seatbelt_agent_can_read_a_script_clis_interpreter(tmp_path, monkeypatch):
    """A CLI installed as ``#!/usr/bin/env node`` needs node's install prefix too."""
    cli, node_prefix, env = _script_cli(tmp_path, monkeypatch)
    agent_dir, workspace = _agent_dirs(tmp_path)
    cmd, _ = seatbelt_agent_command([str(cli)], backend="opencode", workspace=workspace, agent_dir=agent_dir, env=env)
    assert f'(subpath "{node_prefix.resolve()}")' in cmd[2]


def test_bwrap_agent_can_read_a_script_clis_interpreter(tmp_path, monkeypatch):
    """A CLI installed as ``#!/usr/bin/env node`` needs node's install prefix too."""
    cli, node_prefix, env = _script_cli(tmp_path, monkeypatch)
    agent_dir, workspace = _agent_dirs(tmp_path)
    argv, _ = bwrap_agent_command([str(cli)], backend="opencode", workspace=workspace, agent_dir=agent_dir,
                                  env=env, bwrap_path="/usr/bin/bwrap")
    assert f"--ro-bind {node_prefix.resolve()} {node_prefix.resolve()}" in " ".join(argv)


# ── macOS: Unix-domain sockets and the keychain (live) ─────────────────────

_UNIX_PROBE = r"""
import os, socket, sys
for label, path in (("own", sys.argv[1]), ("ssh_agent", os.environ.get("APH_SSH_AUTH_SOCK")),
                    ("dns", "/private/var/run/mDNSResponder")):
    if not path:
        continue
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(2)
    try:
        s.connect(path)
        print("CONNECTED:" + label)
    except OSError:
        print("DENIED:" + label)
"""


@pytest.mark.slow
@macos_only
def test_macos_agent_cannot_connect_to_unix_sockets_but_dns(tmp_path):
    """An agent's shell must not reach the user's ssh-agent or any other local socket server; the
    resolver's socket stays reachable so the CLI can look up its API host. Prints no secrets."""
    import tempfile

    short = Path(tempfile.mkdtemp(prefix="aph", dir="/tmp"))  # Unix socket paths are short
    try:
        agent_dir = short / "slot"
        workspace = agent_dir / "workspace"
        workspace.mkdir(parents=True)
        own = workspace / "s.sock"
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(own))
        server.listen(1)
        env = {**_host_env(), "APH_SSH_AUTH_SOCK": os.environ.get("SSH_AUTH_SOCK", "")}
        cmd, sb_env = seatbelt_agent_command([sys.executable, "-c", _UNIX_PROBE, str(own)], backend="codex",
                                             workspace=workspace, agent_dir=agent_dir, env=env)
        sb_env["APH_SSH_AUTH_SOCK"] = env["APH_SSH_AUTH_SOCK"]
        res = subprocess.run(cmd, env=sb_env, cwd=workspace, capture_output=True, text=True, timeout=120)
        remove_private_home(agent_dir)
        server.close()
        assert "DENIED:own" in res.stdout, res.stdout + res.stderr[-1000:]
        assert "CONNECTED:ssh_agent" not in res.stdout, res.stdout
        assert "CONNECTED:dns" in res.stdout, res.stdout + res.stderr[-1000:]
    finally:
        shutil.rmtree(short, ignore_errors=True)


_KEYCHAIN_PROBE = r"""
import ctypes
libsys = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
bootstrap = ctypes.c_uint.in_dll(libsys, "bootstrap_port")
for name in ("com.apple.SecurityServer", "com.apple.security.agent", "com.apple.securityd.xpc",
             "com.apple.securityd.general"):
    port = ctypes.c_uint(0)
    kr = libsys.bootstrap_look_up(bootstrap, name.encode(), ctypes.byref(port))
    print(("REACHED:" if kr == 0 else "DENIED:") + name)
"""


@pytest.mark.slow
@macos_only
def test_macos_worker_cannot_reach_the_keychain_or_its_dialogs(tmp_path):
    workdir = tmp_path / "worker"
    cmd, env = seatbelt_worker_command([sys.executable, "-c", _KEYCHAIN_PROBE], workdir=workdir, env=_host_env())
    res = subprocess.run(cmd, env=env, cwd=workdir, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-1000:]
    assert "REACHED" not in res.stdout and res.stdout.count("DENIED:") == 4, res.stdout
