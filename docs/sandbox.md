# Sandbox: what is isolated, per platform and channel

`runtime/sandbox.py` runs two kinds of untrusted code with `sandbox: true` (the default):

- **model workers**: model files written by agents, fitted and scored on held-out data;
- **coding agents**: a CLI (`claude`, `codex`, `agy`, `opencode`) and every tool command it runs.

The threat is leakage of hidden or lockbox data, directly (reading a file) or across jobs (a
model that sees held-out responses step by step stashes them for a later model or agent). The
Linux sandbox is the reference. The macOS sandbox is weaker, and this page says where.

**On macOS, sandboxed code (an agent's tool commands, and model workers too) may be able to read
secrets from the environments of the user's other processes** (API keys and tokens passed in
environment variables, through `KERN_PROCARGS2`; see open channels). macOS runs are for
development and stub agents. Real-agent runs belong on Linux.

## Linux (bubblewrap)

| Channel | Model worker | Agent |
|---|---|---|
| File reads | Only what is mounted: `/usr`, `/etc`, `/share/software` (read-only), a fresh `/proc` and `/dev`, the Python runtime, venv and harness package, the task's plug-in dirs, and its temp dir. `blocked_paths` under any mount are masked. | The same, plus the CLI's install prefix (and a script CLI's interpreter prefix), the caller's `readable_paths`, the resolver config, the workspace, a private `$HOME` and `/tmp`. |
| File writes | Its temp dir only. | Workspace, private `$HOME`, private `/tmp`, backend state dirs. |
| Network | None (`--unshare-net`). | Shared with the host so the CLI reaches its API. With `network: false` the agent's shell runs under a seccomp filter (x86-64 only) that refuses `AF_INET`/`AF_INET6` sockets and `io_uring_setup`, but only a shell the CLI starts through `SHELL` / `CLAUDE_CODE_SHELL`; `codex`, `agy` and `opencode` may ignore those and run an unfiltered shell (see open channels). |
| IPC | Own IPC namespace (`--unshare-ipc`) and own `/dev/shm`: System V and POSIX IPC objects die with the job. | Same. |
| Processes | Own PID namespace: cannot see or signal the harness or other jobs; every descendant dies with the sandbox. Own UTS namespace. | Same. |
| Environment | Allowlist; no API keys. | Allowlist plus the backend's own variables by exact name (`BACKEND_ENV`: its subscription token, if any, and what the harness sets for the CLI); no API keys unless `agent.allow_api_billing: true` (then `BACKEND_API_ENV`, the backend's API keys; see below); no whole prefixes such as `CLAUDE_CODE_*`. |

## macOS (Seatbelt, `/usr/bin/sandbox-exec`)

| Channel | Model worker | Agent |
|---|---|---|
| File reads | Denied by default. Allowed: `/` itself, the system (`MACOS_SYSTEM_READ_PATHS`: `/System`, `/usr/{lib,libexec,share,bin,sbin}`, `/bin`, `/sbin`, `/dev`, `/private/etc`, the time-zone database, `/private/var/select`, `/Library/Apple`), the Python runtime, venv and harness package, the task's plug-in dirs, its temp dir. `blocked_paths` are denied even inside those. Ancestors of allowed paths can be `stat`ed, not listed. The harness package's import root (`src/` in an editable install) can be listed, not read. The worker starts in its temp dir. | The same, plus the CLI's install prefix, a script CLI's interpreter prefix, every symbolic link on the way to the CLI, the CLI's login (below), the caller's `readable_paths`, the workspace, private `$HOME` and `TMPDIR`. |
| File writes | Its temp dir, `/dev/null`, `/dev/zero`. | Workspace, private `$HOME` and `TMPDIR`, backend state dirs, `/dev/null`, `/dev/zero`, `/dev/tty`. |
| Network | `(deny network*)`: TCP, UDP and Unix-domain sockets, localhost included. | Unrestricted TCP and UDP, for the CLI and its tool commands alike: Seatbelt cannot tell them apart. Outbound Unix-domain sockets are denied except the resolver's (`/var/run/mDNSResponder`), so no ssh-agent, gpg-agent, Docker or other local socket server; the CLIs need none (their status commands work). Real agents are refused on macOS unless the config sets `allow_agent_network_on_macos: true` (`agent_network_policy`), which warns and is recorded in `run.json`. |
| IPC | `(deny ipc-posix* ipc-sysv*)`: no POSIX shared memory or semaphores; no attaching to, reading or setting System V objects. | Same. |
| User services | Denied lookups (`MACOS_DENIED_SERVICES`): preferences (`cfprefsd`, so no `defaults write`), the pasteboard, notifyd state, distributed notifications, LaunchServices registration; and the keychain services and SecurityAgent's dialogs (`MACOS_KEYCHAIN_SERVICES`: `com.apple.SecurityServer`, secd's `com.apple.securityd.xpc` and `.general`, `com.apple.securityd.systemkeychain`, `com.apple.security.agent` and `.agent.login`, `com.apple.security.KeychainStasher`; secd's iCloud-keychain services are not listed). Spotlight answers only for files the sandbox may read. `launchctl setenv` is refused to sandboxed processes. | The same except the keychain: its services, SecurityAgent's dialogs included, stay reachable, for logins. |
| Processes | No PID namespace: the user's processes are visible, with their arguments and environments (see open channels). | Same. |
| Environment | Allowlist; no API keys. | Allowlist plus the backend's own variables by exact name (`BACKEND_ENV`: its subscription token, if any, and what the harness sets for the CLI); no API keys unless `agent.allow_api_billing: true` (then `BACKEND_API_ENV`, the backend's API keys; see below); no whole prefixes such as `CLAUDE_CODE_*`. |

## CLI logins inside the sandbox

Agents get a private `$HOME`, so a CLI would start logged out. Each backend gets exactly its
login files, read-only, and nothing else from the user's home (`_credential_links`). On
Linux they are bind-mounted read-only; on macOS they are symbolic links in the private home,
and the profile allows reading their targets only. They are never copied into the run dir,
and the private home is removed after each call (removal never follows the links).

| Backend | Login used | Exposed | Checked inside the sandbox (macOS) |
|---|---|---|---|
| `claude_code` | `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`, a subscription token), if set; with `allow_api_billing`, also `ANTHROPIC_API_KEY` | nothing; the variable passes the env allowlist | `claude auth status` with a dummy token: `authMethod: oauth_token`, keychain not exposed |
| | otherwise, macOS | `~/Library/Keychains` (Claude Code reads item `Claude Code-credentials` with `/usr/bin/security`) | `claude auth status`: logged in (`claude.ai`) |
| | otherwise, Linux | `~/.claude/.credentials.json` | unverified |
| `codex` | ChatGPT login: `-c forced_login_method="chatgpt"`, and an API-key `auth.json` refused at run open (both dropped with `allow_api_billing`, which also passes `OPENAI_API_KEY`) | `$CODEX_HOME/auth.json` (default `~/.codex/auth.json`) at `~/.codex/auth.json`; `CODEX_HOME` points into the private home | `codex login status`: logged in using ChatGPT; with `forced_login_method="api"` the same login reads "Not logged in" (codex 0.171.0) |
| `agy` | macOS | `~/Library/Keychains` (item service `gemini`) | `agy models`: lists models |
| | Linux | nothing; where agy keeps its login on Linux is unknown | unverified; expect logged out |
| `opencode` | only with `allow_api_billing` (refused at run open otherwise; see below): `opencode auth login`, and its provider API keys from the env | `~/.local/share/opencode/auth.json` at `$XDG_DATA_HOME/opencode/auth.json` (the agent's data dir) | unverified (not installed) |

### Subscription logins by default; API billing only by opt-in

By default agents run on subscription logins only, and no run bills an API: no API key, no
paid-provider switch (`CLAUDE_CODE_USE_BEDROCK`, `CLAUDE_CODE_USE_VERTEX`,
`GOOGLE_GENAI_USE_VERTEXAI`, AWS or Google Cloud credentials) and no proxy URL
(`ANTHROPIC_BASE_URL`, `OPENAI_BASE_URL`) or token (`ANTHROPIC_AUTH_TOKEN`) reaches a CLI,
whatever the host environment holds. If the host holds one of the backend's API keys, the run
prints a one-line notice at open that it is not passed on (`api_billing_policy`).

To bill an API instead, set `allow_api_billing: true` under `agent` in the run config (next to
`backend` and `model`; `config.py` checks it is a boolean). The backend's API keys
(`BACKEND_API_ENV`) then pass the allowlist, as before this setting existed: `ANTHROPIC_API_KEY`
(`claude_code`; it then replaces claude's stored login), `OPENAI_API_KEY` (`codex`, which also
drops `forced_login_method`), `GEMINI_API_KEY`, `GOOGLE_API_KEY`,
`GOOGLE_GENERATIVE_AI_API_KEY`, `AGY_API_KEY` (`agy`), and those of Google, Anthropic, OpenAI
and OpenRouter (`opencode`). Proxy URLs, auth tokens and paid-provider switches stay out even
then. With the opt-in, calls cost real money, so set `budget_usd` with a priced model and
`max_call_usd` (`require_priced_model` refuses a budget without them).

- **opencode needs the opt-in.** opencode has subscription logins (ChatGPT Plus/Pro, GitHub
  Copilot, OpenCode Go, Claude through Claude Code; opencode.ai/docs/providers), but stores
  them alongside API keys (`opencode auth` manages credentials of types `oauth`, `key` and
  `external` together), and where current releases keep them is unverified here (opencode is
  not installed; the `auth.json` path above is from older docs). The harness cannot expose the
  subscription logins alone, so a run with `backend: opencode` and no opt-in is refused at
  run open.
- **Stored logins are what the user made.** The harness exposes the CLI's login files as they
  are. For `codex`, the run reads `auth.json` at open (never changing it) and refuses an
  API-key login there, or a file it cannot parse, naming `allow_api_billing`: codex 0.171.0
  run with `forced_login_method="chatgpt"` on such a login prints "ChatGPT login is
  required", logs out, deletes `auth.json` and exits 1, which unsandboxed would delete the
  user's own login. `agent.options.extra_args` that set `forced_login_method`,
  `model_provider` or `model_providers.*` (`CODEX_BILLING_KEYS`) are refused too, since they
  follow the harness's flag and could override it. For `claude_code`,
  a Claude Console login stored on the host (keychain or `~/.claude/.credentials.json`) bills
  the API, and `forceLoginMethod` does not refuse a saved Console login (Claude Code's
  authentication docs); check that `claude auth status` reports a claude.ai login, or set
  `CLAUDE_CODE_OAUTH_TOKEN`. A subscription account's own paid extras (extra usage or credits
  past the plan's limits, if the account has turned them on) are outside the harness's control.

Caveats:

- **The agent can read its own credentials.** Its tool commands run in the same sandbox as
  the CLI, so whatever the CLI can read, they can too, and on macOS they have network.
- **The macOS keychain is shared.** Exposing `~/Library/Keychains` lets tool commands run
  `/usr/bin/security` against the whole login keychain. Items that trust that tool (Claude
  Code's does) are readable, so an `agy` agent can read Claude's token and vice versa. Other
  apps' items need their own app or a prompt. Setting `CLAUDE_CODE_OAUTH_TOKEN` keeps the
  keychain out of Claude agents; `agy` has no such option.
- **Refreshed tokens are not saved.** The files are read-only, so a CLI that refreshes its
  token mid-run keeps the new one in memory only. If the provider rotates refresh tokens,
  the host's stored login can become invalid, and the user must log in again on the host.
  Long-lived tokens (`claude setup-token`) avoid this; see below.

### Long runs with `claude_code`

Use a long-lived subscription token for any run that may last hours:

```sh
claude setup-token                       # on the host, once; prints a token for your subscription
export CLAUDE_CODE_OAUTH_TOKEN=<token>   # in the shell or job script that starts the run
```

The harness passes `CLAUDE_CODE_OAUTH_TOKEN` to the agent (table above), and claude then uses it
instead of the stored login. It bills the subscription, not the API.

Without it, agents use the stored login (`~/.claude/.credentials.json` on Linux), read-only.
Its access token lasts about 8 h (seen on Della, 2026-12-11). An agent call that starts near or
after expiry makes claude refresh the token inside the sandbox: the new token cannot be saved,
and if the refresh rotates the refresh token, the host's stored login stops working and every
later call (and the host's own `claude`) needs a new `claude /login`. The run prints a one-line
notice at open in this case. If you must use the stored login, keep runs well under 8 h, or
refresh it on the host (`claude -p` outside the sandbox) before the token expires.

## Open channels

- **macOS: processes.** There is no PID namespace. A model can list the user's processes,
  signal them (stop the harness, say), and leave a double-forked orphan running after its job.
  Such an orphan can pass data to a later job by signals or by its own process title. Only
  Linux closes this.
- **macOS: other processes' arguments and environments.** `sysctl(KERN_PROCARGS2)` returns
  the argv and environment of most of the user's processes, so sandboxed code can read API
  keys and tokens that other programs hold in their environments. Seatbelt rules tried
  (2026-12-09) do not block it: `(deny process-info* (target others))`, `(deny sysctl-read
  (sysctl-name "kern.procargs2"))` and the `kern.proc` name prefix or regex leave it readable,
  and denying all `sysctl-read` or `process-info*` breaks Python. Only Linux (PID namespace)
  closes this; hence real agents belong on Linux.
- **macOS: System V key existence.** Seatbelt does not check the creation of a new System V
  object. A job can create objects under chosen keys; a later job tests each key
  (`IPC_CREAT | IPC_EXCL` fails on an existing one, and `semget` with too many semaphores
  fails on a smaller set), which leaks each key's existence and its semaphore count. The
  harness does not remove such objects after a job: it cannot tell a job's objects from
  other programs' (macOS records no creator for semaphores or message queues, and the user's
  own apps hold semaphores), so removing what appeared during a job could delete another
  program's objects. Only Linux closes this.
- **macOS: agents' network.** See the network row; the opt-in is explicit and recorded.
- **macOS: metadata.** Ancestors of allowed paths can be `stat`ed (size and times, not
  contents or listings).
- **macOS: the keychain from agents.** Agents keep the keychain services for their logins, so
  their tool commands can query the login keychain and raise SecurityAgent dialogs (a
  `security add-generic-password` opens one). Workers cannot look up the services listed in
  `MACOS_KEYCHAIN_SERVICES` (tested by lookup, not by keychain writes).
- **Linux: agents' network.** Without `network: false` the agent's shell has the host's
  network; with it, only on x86-64 (the seccomp filter refuses to install elsewhere), and only
  for shells the CLI starts through `SHELL` / `CLAUDE_CODE_SHELL`, which the harness points at
  the filtered wrapper. `codex`, `agy` and `opencode` may ignore those variables and start
  their own shell, unfiltered.
- **Both: credentials** are readable by the agent's own tool commands (above).
- **Both: the task directory must not hold the venv** (or the harness): it is blocked, so the
  interpreter would be unreadable inside the sandbox.

## Verified on Della (2026-12-10, commit `2e39383`)

Princeton Della: x86-64, RHEL 9.8, `/usr/bin/bwrap` 0.6.3, user namespaces enabled on login and
cpu compute nodes alike.

- **Suites.** Fast suite: 568 passed, 2 skipped (both platform skips), on the login node at
  `2e39383` (not logged) and on cpu node `della-h14n3` at the fix commit (logged). Full
  suite on a cpu compute node (`della-h16n2`, 38 min): 776 passed, 16 skipped (macOS-only tests
  and the non-x86 seccomp check), 3 failed. All 3 failures were tests that called
  `seatbelt_agent_command` without the macOS skip marker; `/usr/bin/sandbox-exec` is absent on
  Linux. They are fixed on branch `della-sandbox-check`: two are macOS-only now, and the
  script-CLI interpreter test is split so its bwrap half runs on Linux (verified on Della).
  The seccomp tests (`tests/test_no_network.py`) ran and passed.
- **bwrap on compute nodes.** `check_sandbox()` returns `available=True` on the login node and on
  two cpu compute nodes.
- **Logins inside the bwrap sandbox.** `codex login status` reports "Logged in using ChatGPT"
  inside the sandbox, as on the host. `claude auth status` reports logged out, but on the host
  too: the Della `~/.claude/.credentials.json` holds an expired refresh token. The sandbox shows
  that file read-only at `~/.claude/.credentials.json`, so the Linux claude login path is
  plumbed but unverified until someone logs in again on Della.
- **`network: false`.** Probed through `ClaudeCodeBackend._run_once` with a stand-in CLI. The
  CLI process reaches `api.anthropic.com` through the compute-node proxy. A shell the CLI
  starts through `$SHELL` (`/.agent_shell/bash`) cannot connect to the proxy (curl exit 7)
  with `network: false`, and gets through (HTTP 404) with `network: true`. The probe's
  direct-IP and Python-socket lines produced no output (DNS fails on compute nodes, so there
  was no address to try); the socket refusal itself is shown by
  `test_no_network.py::test_wrapper_blocks_inet_sockets_on_x86_linux`, which passed on Della.
- **Compute-node network.** Without a proxy, compute nodes can't resolve external hosts. With
  `module load proxy/default` (sets `http_proxy`/`https_proxy`, which pass the agent
  allowlist), `api.anthropic.com` and `api.openai.com` answer, both from the node and from the
  CLI inside the sandbox. The proxy refuses `chatgpt.com` and `auth.openai.com` (403), so a
  `codex` agent on its ChatGPT login probably cannot work on compute nodes (untested: it would
  take a real call); run `codex` agents on a login node or `della-vis2`, or, only with
  `agent.allow_api_billing: true`, on an `OPENAI_API_KEY`.
- **Untested:** `agy` and `opencode` (not installed on Della); real agent calls (none made).
