"""CLI agent backends: shared subprocess runner + Claude Code, Codex, Antigravity (agy), OpenCode.

All four backends share :class:`CliAgentBackend`:

- Runs the CLI inside its own process group (``start_new_session=True``) so timeouts
  kill the CLI and all its subprocesses via ``os.killpg(..., SIGKILL)``.
- Streams stdout (and stderr) directly to ``<call_dir>/agent.jsonl`` (next to
  ``workspace/``) so partial logs survive timeouts and crashes.
- Passes the CLI its subscription login only, never an API key, unless ``allow_api_billing=True``
  (:func:`~auto_psych_harness.runtime.sandbox.agent_environment`).
- Wraps execution in the OS sandbox (:mod:`auto_psych_harness.runtime.sandbox`) when
  ``sandbox=True``, and optionally wraps the agent's shell with the Linux seccomp
  no-network filter (:mod:`auto_psych_harness.runtime.no_network`) when ``network=False``.
- Parses structured JSON/NDJSON events via :mod:`auto_psych_harness.runtime.limits`
  to extract :class:`TokenUsage` and :class:`AccountLimit` (never message-text regexes).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Sequence

from auto_psych_harness.agents import AgentCall, AgentOutcome
from auto_psych_harness.runtime import limits, no_network
from auto_psych_harness.runtime.sandbox import (
    AGENT_SHELL_MOUNT,
    agent_environment,
    remove_private_home,
    wrap_agent_command,
)

STDIN_PROMPT_THRESHOLD = 100_000


class CliAgentBackend:
    """Base runner for CLI-based coding agents."""

    name: str = ""
    default_binary: str = ""

    def __init__(
        self,
        *,
        sandbox: bool = True,
        network: bool = True,
        blocked_paths: Sequence[Path | str] = (),
        readable_paths: Sequence[Path | str] = (),
        max_limit_wait_s: float = 0.0,
        binary: str | None = None,
        extra_args: Sequence[str] = (),
        allow_api_billing: bool = False,
    ) -> None:
        self.sandbox = sandbox
        self.allow_api_billing = allow_api_billing
        self.network = network
        self.blocked_paths = tuple(Path(p) for p in blocked_paths)
        self.readable_paths = tuple(Path(p) for p in readable_paths)
        self.max_limit_wait_s = float(max_limit_wait_s)
        self.binary = binary or self.default_binary
        self.extra_args = tuple(extra_args)

    def uses_stdin(self, call: AgentCall) -> bool:
        return len(call.prompt.encode("utf-8")) > STDIN_PROMPT_THRESHOLD

    def argv(self, call: AgentCall) -> list[str]:
        raise NotImplementedError

    def parse_output(self, stdout: str, stderr: str, returncode: int) -> AgentOutcome:
        raise NotImplementedError

    def _prepare_env(self, call: AgentCall, agent_dir: Path, shell_dir: Path | None) -> dict[str, str]:
        env = dict(os.environ)
        env["PWD"] = str(call.workspace.resolve())
        if shell_dir is not None:
            shell = (AGENT_SHELL_MOUNT if (self.sandbox and sys.platform == "linux") else shell_dir) / "bash"
            env["SHELL"] = str(shell)
            env["CLAUDE_CODE_SHELL"] = str(shell)
        return env

    def _extra_writable(self, agent_dir: Path) -> list[Path]:
        return []

    def _run_once(self, call: AgentCall) -> AgentOutcome:
        workspace = Path(call.workspace).resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        agent_dir = workspace.parent
        log_path = agent_dir / "agent.jsonl"

        raw_argv = self.argv(call)
        stdin_bytes = call.prompt.encode("utf-8") if self.uses_stdin(call) else None
        shell_dir = (
            no_network.offline_shell_dir()
            if (not self.network and sys.platform == "linux")
            else None
        )
        base_env = self._prepare_env(call, agent_dir, shell_dir)

        if self.sandbox:
            cmd, env = wrap_agent_command(
                raw_argv,
                backend=self.name,
                workspace=workspace,
                agent_dir=agent_dir,
                env=base_env,
                blocked_paths=self.blocked_paths,
                readable_paths=self.readable_paths,
                extra_writable=self._extra_writable(agent_dir),
                shell_dir=shell_dir,
                allow_network=True,  # CLI reaches its LLM API; shell gets seccomp when offline on Linux
                allow_api_billing=self.allow_api_billing,
            )
        else:
            cmd = raw_argv
            env = agent_environment(base_env, self.name, allow_api_billing=self.allow_api_billing)
            env["PWD"] = str(workspace)

        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(workspace),
                env=env,
                stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            return AgentOutcome(status="error", detail=f"could not launch {self.binary!r}: {exc}")

        log_lock = threading.Lock()
        with log_path.open("w", encoding="utf-8") as log_file:
            def _pump(stream, sink: list[str], write_log: bool) -> None:
                try:
                    for raw in iter(stream.readline, b""):
                        text = raw.decode("utf-8", errors="replace")
                        sink.append(text)
                        if write_log:
                            with log_lock:
                                log_file.write(text)
                                log_file.flush()
                finally:
                    try:
                        stream.close()
                    except OSError:
                        pass

            def _feed_stdin() -> None:
                if proc.stdin is None or stdin_bytes is None:
                    return
                try:
                    proc.stdin.write(stdin_bytes)
                    proc.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
                finally:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass

            t_out = threading.Thread(target=_pump, args=(proc.stdout, stdout_chunks, True), daemon=True)
            t_err = threading.Thread(target=_pump, args=(proc.stderr, stderr_chunks, False), daemon=True)
            t_out.start()
            t_err.start()
            t_in: threading.Thread | None = None
            if stdin_bytes is not None and proc.stdin is not None:
                t_in = threading.Thread(target=_feed_stdin, daemon=True)
                t_in.start()

            timed_out = False
            try:
                proc.wait(timeout=call.timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            finally:
                if t_in is not None:
                    t_in.join(timeout=2)
                t_out.join(timeout=5)
                t_err.join(timeout=5)
                if self.sandbox:
                    try:
                        remove_private_home(agent_dir)
                    except OSError:
                        pass

        stdout = "".join(stdout_chunks)
        stderr = "".join(stderr_chunks)
        if timed_out:
            partial = self.parse_output(stdout, stderr, proc.returncode if proc.returncode is not None else -9)
            return AgentOutcome(
                status="timeout",
                usage=partial.usage,
                detail=f"{self.name} exceeded timeout of {call.timeout_s:g} s",
            )
        return self.parse_output(stdout, stderr, proc.returncode)

    def run(self, call: AgentCall) -> AgentOutcome:
        if self.max_limit_wait_s > 0:
            return limits.run_with_limit_retries(
                lambda: self._run_once(call),
                max_wait_s=self.max_limit_wait_s,
            )
        return self._run_once(call)


class ClaudeCodeBackend(CliAgentBackend):
    """Claude Code CLI (``claude -p --output-format stream-json ...``)."""

    name = "claude_code"
    default_binary = "claude"

    def __init__(self, *, tools: Sequence[str] | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.tools = tuple(tools) if tools is not None else (
            no_network.CLAUDE_OFFLINE_TOOLS if not self.network else None
        )

    def _prepare_env(self, call: AgentCall, agent_dir: Path, shell_dir: Path | None) -> dict[str, str]:
        env = super()._prepare_env(call, agent_dir, shell_dir)
        env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
        return env

    def argv(self, call: AgentCall) -> list[str]:
        cmd = [
            self.binary,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--dangerously-skip-permissions",
            "--setting-sources",
            "project,local",
            "--strict-mcp-config",
            "--no-session-persistence",
        ]
        if self.tools is not None:
            cmd += ["--tools", ",".join(self.tools)]
        if call.model:
            cmd += ["--model", call.model]
        cmd += list(self.extra_args)
        if not self.uses_stdin(call):
            cmd.append(call.prompt)
        return cmd

    def parse_output(self, stdout: str, stderr: str, returncode: int) -> AgentOutcome:
        return limits.parse_claude_output(stdout, stderr, returncode)


class CodexBackend(CliAgentBackend):
    """OpenAI Codex CLI (``codex exec --json ... -``).

    Without ``allow_api_billing``, ``-c forced_login_method="chatgpt"`` keeps codex on its
    ChatGPT login. Faced with an API-key login in ``auth.json``, codex would log out and delete
    the file, so the run refuses such a login when it opens (``api_billing_policy``).
    """

    name = "codex"
    default_binary = "codex"

    def uses_stdin(self, call: AgentCall) -> bool:
        return True

    def argv(self, call: AgentCall) -> list[str]:
        cmd = [
            self.binary,
            "exec",
            "--json",
            "--sandbox",
            "danger-full-access",
            "--skip-git-repo-check",
        ]
        if not self.allow_api_billing:
            cmd += ["-c", 'forced_login_method="chatgpt"']
        if call.model:
            cmd += ["--model", call.model]
        cmd += list(self.extra_args)
        cmd.append("-")
        return cmd

    def parse_output(self, stdout: str, stderr: str, returncode: int) -> AgentOutcome:
        return limits.parse_codex_output(stdout, stderr, returncode)


class AgyBackend(CliAgentBackend):
    """Antigravity CLI (``agy --output-format stream-json ... -p <prompt>``).

    agy's ``-p``/``--print`` takes the prompt as its value (``agy --help``), so the prompt
    always follows ``-p`` as the last argument, after every other flag. agy reads stdin only
    with ``--input-format stream-json``, so even a large prompt stays on the command line.
    """

    name = "agy"
    default_binary = "agy"

    def uses_stdin(self, call: AgentCall) -> bool:
        return False

    def argv(self, call: AgentCall) -> list[str]:
        cmd = [
            self.binary,
            "--output-format",
            "stream-json",
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
        ]
        if call.model:
            cmd += ["--model", call.model]
        cmd += list(self.extra_args)
        return [*cmd, "-p", call.prompt]

    def parse_output(self, stdout: str, stderr: str, returncode: int) -> AgentOutcome:
        return limits.parse_agy_output(stdout, stderr, returncode)


class OpenCodeBackend(CliAgentBackend):
    """OpenCode CLI (``opencode run --format json ...``)."""

    name = "opencode"
    default_binary = "opencode"

    def _extra_writable(self, agent_dir: Path) -> list[Path]:
        return [agent_dir / ".xdg_data"]

    def _prepare_env(self, call: AgentCall, agent_dir: Path, shell_dir: Path | None) -> dict[str, str]:
        env = super()._prepare_env(call, agent_dir, shell_dir)
        data_home = agent_dir / ".xdg_data"
        data_home.mkdir(parents=True, exist_ok=True)
        env["XDG_DATA_HOME"] = str(data_home)
        if not self.network:
            env["OPENCODE_PERMISSION"] = no_network.opencode_permission(env.get("OPENCODE_PERMISSION"))
        if self.sandbox:
            perm = json.loads(env.get("OPENCODE_PERMISSION") or "{}")
            perm["external_directory"] = "allow"
            env["OPENCODE_PERMISSION"] = json.dumps(perm)
        return env

    def argv(self, call: AgentCall) -> list[str]:
        cmd = [self.binary, "run", "--format", "json"]
        if call.model:
            cmd += ["-m", call.model]
        cmd += list(self.extra_args)
        if not self.uses_stdin(call):
            cmd.append(call.prompt)
        return cmd

    def parse_output(self, stdout: str, stderr: str, returncode: int) -> AgentOutcome:
        return limits.parse_opencode_output(stdout, stderr, returncode)


CLI_BACKENDS = {
    "claude_code": ClaudeCodeBackend,
    "codex": CodexBackend,
    "agy": AgyBackend,
    "opencode": OpenCodeBackend,
}
