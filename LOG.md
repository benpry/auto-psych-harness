# LOG

Lessons learned while building the harness. Newest last.

## 2026-12-08: step 1 (skeleton, protocols, toy task)

- **Make the call id the record path.** A call id like `round_001/slot_2/repair` is also its
  directory under `rounds/`, so the saved prompt, the agent outcome and the gate result of any call
  are found without a lookup table, and tests can check "every call saved its prompt" directly.
- **Attribute failures by traceback, not by exception type.** An exception is the model's if it is a
  `ModelFailure` or its traceback passes through the model file (a `KeyError` in `predict`, a numpy
  shape error called from it). Everything else is infrastructure. Exception types alone cannot tell
  a `KeyError` in the model from one in the harness.
- **An unfinished round is dropped, not patched.** Zoo entries and ledger lines carry their round;
  on resume, an incomplete round's entries are removed and the round is redone, while `agent.json`
  boundaries stop finished agent calls from rerunning. This keeps the zoo and ledger append-only
  in every completed round, and makes "resume gives the same result" testable with stubs.
- **pandas 3 is current.** `read_json(..., convert_dates=False)` is deprecated; `dtype=False` alone
  keeps values exactly as stored.
- **A toy split with 40 groups gives only 6 hidden groups** (8 under the first, unhashed split,
  where the true model led the 1-feature seed by about 15 ± 11 nats). Clustered SEs of gaps are
  wide. That is fine for a fixture but
  is a reminder that the number of groups, not trials, sets the power of the ranking.

## 2026-12-08: step 1 review fixes

- **Hide held-out responses from model code by process, not by API.** Passing hidden `ModelData`
  (with `y`) to a fitter that runs model code let an adversarial model walk the stack to `y` and
  score −2e-10. The fix is a process boundary: model code runs in a worker started by a fork
  server (a fresh interpreter, so it inherits none of the harness's memory). The worker gets
  visible rows and held-out contexts only, and the harness scores the returned predictions.
  `tests/models/adversary.py` (stack, `gc`, globals) is the regression test.
- **Never unpickle what model code can touch.** The model controls the worker, so its result is
  read as JSON with a shape check. An unpickled result could run code in the harness.
- **A fork server costs little.** With numpy, pandas and scipy preloaded, a worker job adds
  ~50 ms. The suite went from 3 s to 11 s for about 60 worker jobs.
- **Rejection reasons are an output channel.** "17 held-out log-likelihoods are not finite" tells
  an agent how many held-out responses are 0. Reasons that reach agents are generic, and details
  stay in harness-only records.
- **Prove a test can fail.** Two mutations (admitting untrusted fits, not dropping an unfinished
  round's zoo entries) passed the whole suite. For a test of existing behavior, apply the mutation
  and watch the test fail before trusting it. A resume test only tests resume if the stopped round
  had already changed state.
- **Judge duplicates trial by trial.** Per-group sums can hide differences that cancel within a
  group.
- **Hash each group into its split.** Permuting the sorted group list moves every group when one
  is added, which breaks a growing dataset's lockbox. Hashing the id with the seed keeps existing
  assignments, at the cost of fractions that are met only on average.
- **When every seed fails alike, blame the task.** Seeds are trusted code, so a shared exception
  type (a context missing a column) is more likely the task's bug than four models' bugs.

## 2026-12-08: step 1 second review

- **A leak test must look for each held-out split on its own.** Searching for the combined
  hidden+lockbox response list missed three obvious leaks (hidden y in prompts, lockbox y in a
  workspace file, hidden y in `workspace.json`). Trace each split by sentinels that are unique to
  it (group ids, context values that never occur in visible data, the response vector as a run of
  0/1 tokens in any format), and test the detector itself.
- **Attribute worker failures by when they happen, not by what they look like.** Before model code
  is imported, the worker hand-shakes; a failure before that is infrastructure. After it, the model
  controls the process, so anything (death, signal, timeout, malformed or forged results,
  `KeyboardInterrupt`) is the model's failure. The seed rule (every seed failing alike means
  infrastructure) is the backstop for harness bugs after the handshake.
- **Python evaluates `f(g())` by fetching `f` before calling `g()`.** A model that patched
  `json.dumps` during `execute` could not forge the worker's result that way. A forgery test has to
  patch what runs afterwards (`Connection.send_bytes`); check that an adversarial test exercises the
  path it claims to.
- **Scripts that use a fork server need `if __name__ == "__main__":`.** Without the guard the child
  re-runs the script and never hand-shakes, which the harness then reports as an infrastructure
  failure.
- **Kill process groups, not processes.** The worker calls `setsid` before the handshake, so
  `killpg` on timeout also kills subprocesses the model started, and a watchdog thread kills the
  group when the harness's liveness pipe closes.
- **Hash with a domain label.** Two hashes of the same id with the same seed are the same number;
  with `seed == lockbox_seed` only 4.8% of groups went to hidden. Label each use ("lockbox",
  "split").
- **Memory isolation is not disk isolation.** With the task path removed from `workspace.json`
  and the worker in an empty temp dir, a model can still find `data.csv` from the harness
  package's location. Only the step-2 filesystem sandbox closes that; the adversary's test is
  `xfail(strict=True)` so it flips loudly when the sandbox lands.

## 2026-12-08: third review (forged numbers, stalled reads, text channels)

- **Validate every number a model process sends, not just its type.** `10**400` is a valid JSON
  integer and passed an `isinstance(v, (int, float))` check, then `float()` raised
  `OverflowError` outside any handler and killed the run (and the resumed run). Require floats
  that convert without overflow, finite where they must be, of the exact shape, with no extra
  keys; booleans are ints in Python and must be excluded by hand.
- **`poll()` then `recv_bytes()` is not a timeout.** `poll` returns as soon as one byte arrives, so
  a model that writes a length header and one byte blocks `recv_bytes` forever. Read the raw pipe
  with `select` against a deadline and cap the announced size.
- **Copy agent-written files as bytes.** Any harness-side `read_text` of a file an agent wrote can
  raise `UnicodeDecodeError`; treat undecodable content as the model's failure.
- **Text is a channel.** Code that has seen held-out contexts can spell them into an exception's
  class name, parameter names or a note, and any of those reached prompts. Split the worker into
  a visible phase (the only one whose text reaches agents) and a held-out phase that may return
  numbers only, with one fixed reason for any failure. Compute in-sample fit statistics in the
  harness from visible predictions.
- **Leak detectors must scan substrings.** A token regex with word-boundary lookbehind missed
  `k0_0.1257`. Scan for each held-out value at the data's precision wherever it sits, guarded only
  against being part of a longer number, and test the detector on embedded forms first.
- **`gc.get_objects()` does not list numpy arrays or dicts holding only arrays** (CPython untracks
  them). A memory-search test must walk references from stack frames instead, or it passes
  vacuously.
- **Process groups stop honest models only.** A double fork plus `setsid` escapes `killpg`, and
  model code can patch `os.killpg`. Likewise a `converged` flag computed beside model code can be
  forged. Document such limits next to the claim; the step-2 PID namespace is the real guarantee.

## 2026-12-08: fourth review (model files, harness killers, causal reveal, sizes)

- **Every harness-side read of an agent-written path is an attack surface.** A directory, a
  mode-000 file, a FIFO, a link to `/dev/zero` or a 2 MB deep expression crashed or hung the gates,
  and every resume repeated it. `lstat`, require a regular file under a cap, open with
  `O_NOFOLLOW | O_NONBLOCK`, read once, and pass those bytes everywhere (worker, zoo, repair), so
  the evaluated file is the stored file.
- **A model can kill the harness, so resume must not re-run it blindly.** Write a marker before
  each evaluation; a marker without a finished result means the run died there, and the candidate
  is rejected. Record the rejection so later resumes do not re-evaluate it. Count attempts and re-run the
  first unfinished one: a Ctrl-C, a Slurm preemption or a time limit looks the same, and must not
  cost a good candidate; a second unfinished attempt is final (for a trusted seed, an
  infrastructure error). The repair call can
  inherit the same file and kill the harness once more, so expect one extra resume per attempt.
- **A held-out split predicted in one batch leaks through history-carrying contexts.** If trial
  t + 1's context holds y_t, a model looks it up (−3.1 nats vs. chance −27.7 on 40 fair flips).
  Reveal held-out trials step by step (each group's t-th trial per step, contexts built by the
  harness from earlier steps only); round trips equal the longest group.
- **Separate "one trial" from "one number".** Families now give each trial's prediction size from
  the trusted context, and every reply is checked against those sizes; a stub family with
  varying option sets keeps that path tested before any real categorical family exists.
- **Read parameter names from the file, not from the model's report.** The harness parses
  `PARAMS`'s literal keys; a fit with any other names is invalid, so a model cannot write text
  into zoo tables through its parameter names.
- **A test for a cleanup line needs a case only that line covers.** Timeouts kill the process
  group twice (explicitly and in `finally`), so only a job that returns normally while leaving a
  subprocess behind fails when the `finally` kill is removed.

## 2026-12-08: fifth review (lockbox resumes, shared processes, task plug-ins, torn lines)

- **Every job that runs model code needs the attempt rule, not just admission.** A zoo model
  that killed the harness only at lockbox time did so on every resume, and the run never
  finished. Save results per unit of work as soon as each is known, and mark each job with an
  attempt count while it runs.
- **A process shared between jobs is a channel between them.** One model SIGSTOPped the shared
  fork server; the next candidate's `process.start()` hung and the innocent candidate was blamed.
  Spawn a fresh interpreter per job (about 0.5 s vs. 0.005 s; the suite went from 1 to 4
  minutes), and put a deadline on everything the harness waits for, start included. Only a PID
  namespace truly separates jobs.
- **Test plug-in paths at the loop level, not just the unit level.** The `module:attribute`
  family worked in worker tests, but the loop passed the family's name instead of its spec.
- **Hide what is derived from the response, not just the response.** Let the task declare
  response-derived columns; drop them from current trials and keep them in history. Rank with
  ties (`dense`) when several trials share a position.
- **Do anything that can fail on harness-built data in the main thread.** Pickling in a send
  thread swallowed the error and the candidate timed out and was blamed.
- **Atomic writes do not cover appends.** Drop a torn final JSONL line with a warning (and cut it
  before the next append); raise on corruption anywhere else.
- **Prompts must take family-specific text from the family**, or a new family silently gets
  the wrong instructions.

## 2026-12-08: step 2 (runtime extraction & sandboxing)

- **Wrap raw `os.pipe()` descriptors in `multiprocessing.connection.Connection` across `subprocess.Popen`.**
  Switching the model worker from `multiprocessing.Process` to `subprocess.Popen` lets `bwrap` and
  `/usr/bin/sandbox-exec` wrap the interpreter while `pass_fds` preserves the exact two-phase
  framed protocol, handshake, deadline-bounded raw pipe reads, and existing adversarial tests.
- **In macOS Seatbelt profiles, list both unresolved and resolved paths and re-allow nested workspaces after denies.**
  `/var` and `/tmp` symlink to `/private/...` on macOS, so emitting both forms prevents symlink
  mismatches; placing `(allow file-read-metadata ...)` on ancestors and `(allow file-read* ...)`
  on the workspace after `(deny file-read* (subpath run_dir))` lets agents work inside
  `run_dir/rounds/.../workspace` while blocking `run_dir/split.json` and `run_dir/zoo/*/fit.json`.
- **Resolve plug-ins before `chdir` into the worker temp dir.** Calling `_plugins(job)` before
  `os.chdir(workdir)` keeps relative `cwd` imports for custom `module:attr` families working even
  after the worker moves to its isolated directory.
- **Detect CLI usage limits strictly from structured JSON fields, never message-text regexes.**
  Reading `is_error`, `api_error`, `rate_limit_event`, and HTTP status codes avoids both missing
  reworded limit messages and false-positive triggers when an agent discusses limits in prose.
- **Never emit non-standard JSON constants (`-Infinity`/`NaN`) into on-disk records.** Guarding
  `_lockbox_score` with `math.isfinite` records non-finite lockbox scores as `null` with an
  explicit error message instead of invalid JSON.
- **Mark unknown model prices explicitly instead of logging `$0`.** Separating `price_unknown`
  and `usage_missing` in `token_usage.jsonl` and `run.json["spend"]` prevents unpriced models
  from silently masquerading as free spend.

## 2026-12-08: step 2 review fixes

- **Mask `blocked_paths` explicitly in Linux `bwrap`, never assume mount allowlists exclude them.**
  A mounted ancestor (package dir, custom plug-in dir, or shared readable tree) can contain a
  blocked directory or file; overlaying `--tmpfs <dir>` / `--ro-bind /dev/null <file>` after
  read-only mounts and re-binding writable workspaces afterwards closes the leak while keeping
  nested workspaces accessible. Only add `cwd` to worker import paths when a custom `:` plug-in
  actually resolves from it.
- **Feed large subprocess stdin asynchronously after starting stdout/stderr readers.** Writing
  >64 KiB synchronously to `proc.stdin` before `proc.wait(timeout=...)` deadlocks if the child
  fills stdout or stalls without draining stdin, bypassing `timeout_s`.
- **Let a terminal successful `result` supersede earlier transient `rate_limit_event`s.** Claude
  Code can recover from a mid-run rate limit and finish with `subtype="success", is_error=false`;
  treating the earlier event as fatal discards a completed run.
- **Normalize YAML parse errors and unhashable field types into `ValueError` in config loaders.**
  `yaml.safe_load` raises `YAMLError`, and membership tests (`val in CONTRACTS`) raise `TypeError`
  on YAML lists/dicts unless type-checked first.

## 2026-12-08: step 3 (response families, nuisance params, jax_mle, numpyro_nuts)

- **Float32 JAX breaks SciPy's finite-difference gradients.** SciPy L-BFGS-B probes with `eps = 1e-8`,
  which rounds to zero in float32, stalling `mle` on a JAX model. Run JAX fitters inside a scoped
  `with jax.enable_x64():` block so L-BFGS-B and NUTS get float64 values and gradients without
  mutating global state, and avoid forcing float64 dtypes inside `families.py` when JAX is in
  default float32 mode.
- **Accept 1-D JAX arrays alongside NumPy arrays in flat-prediction checks.** `jax.Array` is not an
  instance of `np.ndarray`; checking `isinstance(x, np.ndarray)` alone misclassified flat 1-D JAX
  predictions as sequences of per-trial vectors.
- **Guard both branches of `jnp.where` against zero denominators or `log(0)`.** JAX differentiates
  both arms before masking, so an unguarded `jnp.log(0)` produces `0 * inf = NaN` gradients even
  on the untaken branch; substitute a safe constant inside the `log` before `jnp.where`.
- **Vectorize variable-length softmax with segment ops in JAX.** Unrolling a Python list
  comprehension over hundreds of trials inflates XLA trace/compile time by an order of magnitude
  (18 s vs. ~1 s per NUTS test); `jax.ops.segment_max` / `segment_sum` compiles once cleanly.
- **Nuisance parameters belong in `all_param_bounds`, not `module.predict`.** Strip family nuisance
  parameters before calling model `predict`, forbid collisions with model `PARAMS` at validation,
  and pass `nuisance` to both `family.log_prob` and `family.sample`. Worker phase-1 reply validation
  (`worker.py`) still checks `model_file.param_names` only and needs updating in step 4 integration
  for nuisance-bearing families run through the worker.

## 2026-12-09: step 2+3 integration & review notes

- **Validate worker phase-1 parameter names against model params plus family nuisance params, forbidding collisions.**
  Checking `(*model_file.param_names, *family.nuisance_params)` with a uniqueness guard rejects forged
  extra keys, missing nuisance params (which otherwise raised `KeyError` in `nuisance()`), and forged
  `"ok"` replies from models declaring a colliding nuisance parameter name.
- **Narrow Linux `bwrap` CLI mounts for `~/.local/bin` and `~/bin` binaries.**
  Mounting `parent.parent` when a CLI lives at `~/.local/bin/<cli>` overlays all of host `~/.local`
  read-only onto the agent's private home, exposing host files and making `XDG_STATE_HOME` and
  `XDG_DATA_HOME` read-only.
- **Resolve top-level package roots for dotted `module:attr` plug-ins.**
  Using `Path(spec.origin).parent` on `pkg.submod` points inside the subpackage rather than the
  `sys.path` root; looking up `mod.split(".", 1)[0]` via `submodule_search_locations` (regular and
  namespace packages) or `has_location` works for single modules, nested packages, and namespace
  packages alike.
- **Ignore earlier transient `error` events only when a completion event follows and exit code is 0.**
  Tracking `saw_completion` and `terminal_error` across `codex`, `agy`, and `opencode` parsers matches
  `parse_claude_output`: recovered runs succeed while non-zero exits and terminal errors after an
  earlier turn still fail.

## 2026-12-09: core review fixes (task code, posterior draws, response validation)

- **Ship task code to workers by path, never the task directory.** A context holding a dataclass
  from `task.py` pickles as `apharness_task_<hash>.Stimuli`, which no worker could import, and a
  family module beside `task.py` was unreachable because the loop blocks the whole task dir (it
  holds the data). Copy the `.py` files beside the task file into a code-only dir per run, make it
  readable to workers, and unpickle with an `Unpickler` that loads the task file under its module
  name on first use (lazily, so tasks with plain contexts never execute `task.py` in a worker).
  Workspaces get the same copy for `check-model`. Test it through the CLI, where pytest's
  `sys.path` cannot hide a missing import, and with the task directory moved away.
- **Prove an isolation test's adversary can win.** The data-reading adversary is run unsandboxed
  first (it beats chance by far), then sandboxed (held to chance); it also searches `sys.path`, so
  it would find data copied into the code dir.
- **With posterior draws, score log mean_s p(y | θ_s), not p(y | mean_s prediction).** Averaging
  predictions is wrong for count families (a mixture of Poissons is not a Poisson at the mean
  rate) and ignores each draw's nuisance values. Return per-draw predictions (a fixed, recorded
  draw count, so reply sizes stay exact) and let the harness compute the log-mean-exp.
- **Store what was scored, so the lockbox scores the same thing.** The NUTS lockbox used to fall
  back to the plug-in posterior mean because it passed point parameters and had no cached draws.
  Store the draws in `fit.json` and pass them to the lockbox job: one scoring path for hidden and
  lockbox, for every fitter.
- **Validate responses against the family when the run opens.** A RefBank `timed_out` choice
  (outside the option set) crashed scoring mid-run. Check each split with the sizes the scorer
  uses and raise one task error with counts and examples; filtering belongs in `load_data`, where
  the data hash sees it.
- **Re-check old lessons when the mechanism changes.** "Scripts that use a fork server need
  `if __name__ == "__main__":`" stopped applying when workers became `python -m
  auto_psych_harness.worker` subprocesses: a script calling `run()` without the guard works
  (checked 2026-12-09). The README now says so.
- **Mark slow tests by what they do, not by a time threshold alone.** Anything that spawns a
  process (worker, sandbox, CLI, git), runs the loop or runs MCMC is `slow`; the rest (190 tests)
  runs in about 4 s, the slow 141 in about 15 min.
- **Editing the worktree during a long test run breaks resume tests.** `code_commit` hashes the
  dirty tree, so a run started before an edit refuses to resume after it. Don't edit while the
  slow suite runs, or rerun the failures.

## 2026-12-09: history moved out of design.md

design.md now states the current design only. Background that used to sit there:

- A shared fork server let one model `SIGSTOP` it and hang the next job's start, and that
  innocent candidate was rejected as unfinished; workers are now spawned per job (~0.5 s each,
  against minutes per agent call).
- Before causal reveal, `tests/models/reads_next_history.py` scored −3.1 nats on 40 held-out
  fair flips (chance −27.7) by reading the next trial's history.
- Before the two-phase worker, a model could spell hidden `x` values into an exception's class
  name (which reached the repair prompt) or into forged parameter names and notes (the zoo
  table).
- A reviewer's adversary walked the stack to held-out `y` and scored −2e-10 before the worker
  existed; `tests/models/adversary.py` is now held to chance.
- The open campaign once "scored" +121,409 nats with held-out log-probabilities above 0, which
  is why such a fit is untrusted.
- Before `modelfile.py`, a 2 MB deep expression, a directory, a mode-000 file, a FIFO or a link
  to `/dev/zero` crashed or hung every resume.
- A review left a double-forked orphan running under PID 1; `killpg` cannot reach it, and only a
  PID namespace (Linux) guarantees that a model's processes die with its worker.
- Claude's result event can carry `is_error: true` with `api_error: "usage_limit_reached"` while
  its `subtype` reads `"success"`; limits are read from such structured fields only.
- Lockbox scoring at stored point parameters was MLE-only; NUTS needed stored draws (done above).

## 2026-12-09: core and runtime integration

- **Read the other side's diff when merging a log, not only the conflict.** fix-runtime's LOG
  commit held a copy of fix-core's entries (taken from the other worktree) instead of its own
  lessons; the conflict looked like a one-line overlap. Kept fix-core's superset; the runtime
  lessons live in `docs/sandbox.md`.
- **Start a sandboxed worker in its own temp dir.** Started in the harness's directory, a
  Seatbelt worker had to be allowed to list it (Python needs `getcwd`), and a model could list
  it too. With `cwd = workdir` on both platforms the profile needs no listable start dir.
- **Allow agent variables by exact name, never by prefix.** `CLAUDE_CODE_*` passed every
  variable a host Claude Code session sets for itself (entry point, IDE port) to a nested
  agent. Each backend now lists its login variable and the ones the harness itself sets
  (`CLAUDE_CODE_SHELL`, `CLAUDE_CODE_DISABLE_AUTO_MEMORY`, `OPENCODE_PERMISSION`).
- **Refuse a run before it writes anything.** The unpriced-budget and macOS agent-network checks
  run first in `Run.__init__`, so a refused config leaves no run directory to resume.
- **Don't clean up what you cannot attribute.** macOS records no creator for System V
  semaphores or message queues and the user's own apps hold some, so removing objects that
  appeared during a job could delete another program's; the one-bit key-existence channel is
  documented instead.
- **An allow-list can already cover a new need; test it before building.** `check-model` in the
  agent sandbox already worked (venv and package are on the allow-list, `task_code/` is in the
  workspace); the new test is a regression test, not a RED one.

## 2026-12-09: integration review fixes

- **Copy only the task code that is imported.** Copying every `.py` beside `task.py` shipped the
  toy's `generate_data.py` (true parameters, seed) to agents, who regenerated the full data,
  held-out splits included. Task code is now `task.py`, its task-local family and what they
  import (an `ast` walk); anything copied is visible to agents, so generators live elsewhere.
- **A Seatbelt sandbox does not hide other processes.** `KERN_PROCARGS2` returns most of the
  user's processes' argv and environment, and no rule tried blocks it without breaking Python.
  macOS is for development and stub agents; real agents run on Linux.
- **Allowing network allows Unix sockets too.** The agent profile reached the ssh-agent. Deny
  outbound Unix sockets and allow only the resolver's (`/var/run/mDNSResponder`), without
  which DNS fails; put each allowed path in its own rule (two `path-literal`s in one
  `remote` matched nothing).
- **Estimate the first call before any cost exists.** A budget whose estimate is the
  costliest call so far starts at $0, and calls without usage counted as $0; a required
  `max_call_usd` bounds both.

## 2026-12-09: flexible YAML splits and eager config validation

- **Never mutate the parsed YAML dict in `load_config`.** `config_hash` hashes the raw YAML
  mapping so backwards-compatible defaults (such as `split.strategy = "hash"` or
  `contract_options = {}`) leave existing runs' hashes untouched.
- **Validate plug-in options by constructing the plug-ins at config load time.** Calling
  `get_contract(name, **contract_options)` and `get_fitter(name, **fitter.options)` in
  `load_config` catches both typoed option names (`TypeError`) and invalid option values
  (`ValueError`, e.g., `predictive_draws` out of range) before a run opens, without importing
  optional JAX/NumPyro backends.
- **Check group constancy and missing values on every split-defining column.** Pandas
  `.astype(str)` silently turns `NaN` into `"nan"`, and row-level split columns can split one
  group across splits; checking `isna().any()` and per-group constancy before assignment catches
  both as `TaskError` before `run.json` or `split.json` is written.

## 2026-12-09: yaml-splits review fixes

- **Stratified splitting needs within-stratum ranking, not independent per-group hashing.**
  Comparing each group's hash against global thresholds inside a stratum produces the exact same
  assignments as unstratified hashing. Sorting within each stratum by the domain-labeled lockbox
  and split hashes and slicing exact per-stratum counts (requiring at least 3 groups per stratum)
  guarantees within-stratum balance while keeping the lockbox fixed by `lockbox_seed`, at the
  explicit tradeoff of append-stability when groups are added to a stratum.
  *Superseded (2026-12-10):* the quotas did not keep the lockbox fixed (appending one group
  moved existing lockbox groups to visible in 9 of 55 cases) and over-allocated tiny strata;
  splits are per-group again (see below).
- **Forward plug-in options across every boundary that reconstructs the plug-in.** Validating
  `contract_options` in `load_config` and passing them in `Run.__init__` is incomplete if worker
  jobs (`FitJob`) and `workspace.json`/`check-model` still call `get_contract(name)` with defaults;
  audit every construction site across process and workspace boundaries.
- **Validate option values in plug-in constructors, not only in `load_config`.** Eager
  `get_fitter(name, **options)` in `load_config` catches bad values (booleans, non-positive
  integers, non-finite or out-of-range probabilities) only when each fitter validates its own
  arguments in `__init__`, which also protects direct callers and worker jobs.

## 2026-12-10: torch_distribution contract, torch_mle, and binary Phase-1 payloads

- **Check `MultivariateNormal` `min_scale` via `svdvals(scale_tril)`, not the Cholesky diagonal.**
  A lower-triangular factor with unit diagonal and large off-diagonal shear (e.g. `[[1, 0], [50, 1]]`)
  still has a tiny minimum covariance eigenvalue; the smallest singular value of `scale_tril` equals
  the exact minimum directional standard deviation without squaring the condition number.
- **Treat `ContractViolation` during L-BFGS-B line search as `NON_FINITE_PENALTY`, then validate the optimum.**
  Box bounds on correlated `MultivariateNormal` parameters (`sigma`, `rho`) can momentarily violate
  `min_scale` in a box corner during line search even when the optimum is well inside the valid
  region; penalizing line-search probes lets L-BFGS-B backtrack cleanly while `validate`, post-fit
  scoring, and harness deserialization still strictly reject any invalid optimum.
- **Preserve `probs` vs. `logits` parameterization when serializing discrete PyTorch distributions.**
  Inspecting `"logits" in dist.__dict__` avoids turning `probs = 0.0` into `-inf` logits (which fail
  finite checks) and avoids underflowing large finite `logits` to `0.0` probabilities (which distort
  `log_prob`), keeping round-trip parity to `1e-12`.
- **In PyTorch `Independent`, the wrapped distribution attribute is `base_dist`, not `base_distribution`.**
- **Split Phase-1 visible predictions into a compact JSON metadata frame plus a raw binary `float64` frame.**
  Moving visible floats out of JSON keeps Phase-1 metadata small even for high-dimensional embedding
  models while preserving exact byte caps, deadline-bounded pipe reads, and every existing JSON
  parameter-forgery check.

## 2026-12-10: torch_distribution review fixes

- **Close `min_scale` on every allowlisted continuous family, failing closed on any unhandled class.**
  Enforcing `min_scale` only on `.scale` leaves Dirac-spike bypasses through `Uniform(0, 1e-8)`,
  `Exponential(1e8)`, `Gamma(100, 1e6)`, `Beta(1e6, 1e6)`, `Dirichlet([1e8]*3)`, and
  `LogNormal(-20, 0.05)` (where log-space `scale` is 0.05 while `stddev` is ~1e-10). Every
  continuous allowlisted class must have an explicit scale/width/`stddev` check, with an explicit
  `ContractViolation` fallback so a newly added class can never bypass it silently.
  *Correction (2026-12-10):* this did not close every bypass. A width bound does not bound
  density: `Gamma`/`Beta`/`Dirichlet` with concentration below 1 and `LogNormal` with a large
  sigma each scored about +23 nats per trial at y = 1e-12 under `min_scale`. Those classes
  were removed from the allowlist (see below).
- **Enforce `family.is_discrete` when specified instead of letting a model override discreteness.**
  Letting the returned distribution alone flip `assess(..., is_discrete=...)` would let a continuous
  `Normal` bypass the `<= 0` check on a discrete task; generic `torch_distribution` uses
  `is_discrete=None` to infer from the reconstructed tree, while explicit `True`/`False` is
  enforced in both `validate` and harness deserialization.
- **Cap wire tensor rank and wrap all NumPy/PyTorch wire reconstruction errors as `ContractViolation`.**
  NumPy's 64-dimension limit causes `buf.reshape([1]*65)` to raise an uncaught `ValueError` in the
  harness; capping `MAX_TENSOR_NDIM = 8` and catching `(ValueError, RuntimeError, OverflowError, TypeError)`
  during wire reconstruction guarantees hostile specs always fail as `model_failure`.
- **Round-trip distributions through `serialize_distribution` + `deserialize_distribution` (`validate_args=True`) in `validate` and `check_model`.**
  A model constructing an invalid distribution with `validate_args=False` otherwise passes
  `check-model` and only fails inside the harness worker.
- **Always enforce concrete `batch_shape` and `event_shape` before `dist.log_prob(y)`.**
  Without inferring `expected_event_shape = tuple(y_vis.shape[1:])` when `family.event_shape` is
  `None`, returning `Independent(Normal((n, 1)), 1)` on scalar `y` broadcasts `(n,)` against
  `(n, 1)` and multiplies `log_prob` by `n` while still returning shape `(n,)`.
- **Wrap `(ValueError, RuntimeError)` in `predict_dist`, `validate_distribution`, and `pointwise_loglik_torch` as `ContractViolation`.**
  Invalid intermediate optimizer states (such as negative `cov_diag` in `LowRankMultivariateNormal`)
  raise `_LinAlgError` (`RuntimeError`) inside PyTorch; translating them to `ContractViolation` lets
  `TorchMLEFitter` treat probes as `NON_FINITE_PENALTY` and ensures `check-model` never crashes.

## 2026-12-10: step 4a standalone sandboxed critic package

- **Isolate each critic statistic in its own OS-sandboxed subprocess after a pre-import handshake.**
  Running one fresh worker per `stat_*.py` via `wrap_worker_command` prevents cross-statistic state
  poisoning (in-place DataFrame mutation, monkeypatching) and gives hard process-group timeout kills
  and crash isolation (`os._exit`, sandbox `PermissionError`) without risking the harness or sibling
  statistics; pre-pickling the shared `(human_df, replicate_dfs, boot_indices)` payload once keeps
  per-stat overhead small.
- **Encode zero-SD infinite `gap_human_sds` as `"+inf"`/`"-inf"` in JSON records.**
  When a statistic is constant across human bootstrap resamples (`human_boot_sd == 0`) while the
  model differs, Python's signed `inf` preserves both direction and top ranking by `|gap_human_sds|`,
  while string encoding in `to_record`/`from_record` guarantees strict RFC 8259 JSON (`allow_nan=False`)
  with lossless round-trip.
- **Account for BH multiplicity when sizing test replicate fixtures.**
  With `m` valid statistics and `n_replicates` replicates, the smallest achievable BH q-value for a
  single extreme statistic is `2 * m / (n_replicates + 1)` (so `n_replicates = 45` with `m = 2`
  yields `q = 4/46 = 0.087 > 0.05` even though `2/(n_replicates + 1) < 0.05`).


## 2026-12-10: Linux sandbox probe under bwrap's /tmp shadowing

- **A sandbox probe's write-block target must be a path the sandbox shows read-only, never an
  unlisted path under `/tmp`.** `bwrap_worker_command` binds the worker's `workdir` over `/tmp`
  and creates mountpoint ancestors there, so on Linux an "outside" file under the probe's temp
  dir is legitimately writable (it lands in `workdir`) and the probe failed falsely. Write into a
  read-only-mounted directory (`ro_dir`) and into the venv (`sys.prefix`), which workers can read
  and a malicious model would most like to modify.
- **Make a probe's positive checks prove its negative ones are not vacuous.** The probe now must
  read a file in `ro_dir` before it tries to write there, and the blocked directory sits inside
  `ro_dir`, so `blocked_paths` masking (not mere absence of a mount) is what blocks the read.
  Negative controls (no sandbox, no `blocked_paths`, no `readable_paths`) each fail the probe.

## 2026-12-10: step 4 CLI check, status and report

- **A pre-flight check should run the real code path in a throwaway place, not a copy of it.**
  `check` constructs `Run` on the config with `run_dir` replaced by a temporary directory and a
  stub agent, then calls `seed_zoo`; a first draft re-implemented splitting, response
  validation, worker jobs and held-out scoring (about 150 lines) and would have drifted from
  `run`. Reusing `Run` also checks the budget and macOS-network refusals for free.
- **Read-only report commands should read records, not re-derive them by parsing prose.**
  Rejections are listed with their ledger reasons rather than bucketed by string prefixes,
  which break whenever a reason's wording changes.

## 2026-12-10: step 4 integration

- **Run the whole suite before committing loop concurrency.** `parallel_slots` (default on)
  broke `test_loop_records_spend_in_jsonl_and_run_json_and_enforces_budget`, unnoticed until
  integration: with a budget and no `max_call_usd` (allowed for the stub backend), a call in
  flight is estimated at the costliest call so far, which is $0 before any call has finished,
  so every slot launches and the budget overshoots. Fixed the same day (below).
- **Under concurrency, a fail-closed budget reserves before launch and serializes the unknown.**
  Each call in flight reserves `max(max_call_usd or 0, costliest call so far)`; a launch needs
  spent + reserved + its own estimate within the budget. While that estimate is 0 (no cost
  known), a call waits on a `Condition` until nothing is in flight, so one unpriced call runs
  at a time.
- **Gates that police agent behaviour should not apply to human reference models.** The
  no-hand-set-numbers gate now skips seeds (by the `seed__` prefix); proposals and repairs stay
  gated.

## 2026-12-10: step 4 integration review fixes

- **Code that walks agent-written ASTs must not recurse, or must tolerate RecursionError.**
  `copy.deepcopy`, `ast.unparse` and `ast.NodeVisitor` recurse once per nesting level, so a sum
  of ~250 terms crashed the harness (an unattributed `RecursionError`) on every candidate. The
  hand-set-numbers finder is now an explicit-stack walk; complexity measurement returns
  "unknown" instead of failing (`try_measure_complexity`).
- **A test survives a mutation when its fixture cannot tell the variants apart.** Three slots
  could not show a missing budget reservation; `gap_se = 1.0` could not show a missing SE
  scaling. Choose fixture values where the mutant gives a different answer, and check it does.
- **Don't cache what is already recorded once.** Lockbox scores already live in
  `final/lockbox/`; a second store only adds a way for them to disagree.
- **A heuristic gate should say what it allows and state itself up front.** The hand-set-numbers
  gate exempts integers and epsilons ≤ 1e-6, is named in the proposer and repair prompts, and
  is documented as evadable (`1 / 2`, `float("0.3")`, `math.pi`).

## 2026-12-10: step 4 critic in the loop

- **Get visible-data predictions through the held-out reveal path, not a new worker frame.**
  The critic's replicates need the incumbent's per-draw predictions for the visible trials;
  passing the visible reveal steps as the split to predict, with the stored draws, returns them
  through phase 2's exact-size frames, so `worker.py` and its wire format stay unchanged and the
  worker never receives a held-out context (it fits nothing, trains on visible data only).
- **Mark each untrusted-code step of a stage, not the whole stage.** The critic stage runs the
  incumbent's code, then an agent call, then the critic's statistics. One marker around all three
  would count a Ctrl-C during a long agent call as an attempt; a marker per code-running step
  (`replicating.json`, `evaluating.json`) plus the `agent.json` boundary keeps "interrupted once:
  retry; twice: give up and record" without charging the agent call twice.
- **Leak tests need a sentinel that a text scan cannot miss and a probe that sees what never
  reaches disk.** A string and a numeric sentinel in columns no model reads, set only on held-out
  rows, must appear in no critic file or prompt; and a statistic that counts them must be 0 on the
  human data, every replicate and every bootstrap, since the statistic workers' pickled data are
  never written anywhere a scan could look.
- **Tests should read which model is the incumbent, not assume it.** On the toy, the best seed on
  the hidden split is `seed__bias`, not `seed__logistic_x`; the test reads `incumbent_before`.
- **An optional config section that defaults off preserves `config_hash`** because the hash covers
  the parsed YAML, not the resolved dataclass; the toy config's pinned hash test guards this.

## 2026-12-10: split and torch_distribution review fixes

- **A width bound is not a density bound.** `min_scale` bounds a Normal's density, but not that
  of a class whose density diverges at a boundary (`Gamma`/`Beta`/`Dirichlet` with concentration
  < 1) or whose mode narrows as sigma grows (`LogNormal`). Allow a continuous class only with a
  proof that its density is bounded under the constraint; the allowlist is now `Normal`,
  `Categorical`, `Poisson`, `NegativeBinomial`, `Independent`, `MixtureSameFamily`.
- **Check shapes from the wire before constructing.** `validate_args=True` materializes the
  broadcast parameters, so a 256 KB spec with `loc [N,1]`, `scale [1,N]` used ~500 MB before the
  batch-shape check ran. Compute batch and event shapes from the spec's tensor shapes, compare
  them, and cap the total broadcast size first; test it with peak RSS in a subprocess.
- **Count everything the untrusted side sends.** Phase 1 checked one spec per draw, Phase 2 did
  not, so extra specs were averaged into the held-out score as draws.
- **Fix discreteness per run, not per model.** Inferring it from each model's distribution let
  pmf and density scores rank in one zoo. The run config states `is_discrete`, and a continuous
  run states its density bound (`min_scale`) or opts out explicitly, so `run.json` shows it.
- **Stability and exact stratum quotas conflict; pick stability.** Any rule where a group's
  split depends on other groups moves groups as data grow. Per-group hashing is append-stable,
  meets fractions on average, and makes `stratify_by` a column check only.
- **A listed split value that matches nothing is a bug, not a no-op.** Raise on every unmatched
  entry; values compare as strings, so YAML `1` silently misses data `1.0`.
- **Check run-level consistency where the run opens, not where models run.** A run/family
  discreteness mismatch checked only in the worker wrote `run.json`, then failed every seed as a
  worker error on every resume. Plug-in compatibility checks belong in `Run.__init__`.
- **A defence the worker also applies needs a test that disables the worker's copy.** With the
  child's checks monkeypatched away by the model, only the harness-side check stands; without
  such a test, removing it passed every test. Likewise, a shape guard that PyTorch would catch
  later needs a test with constructors disabled.
- **Bound what the harness keeps, not just each reply.** Phase 2 keeps every step's
  distributions until scoring, so a per-reply cap still grew with the step count; cap the total.

## 2026-12-10: critic-loop review fixes

- **Attribute an error where the code knows whose input it was.** `evaluate_statistics` raised
  the same `ValueError` for a missing stat dir (the agent's output) and for bad parameters (the
  caller's), so the loop could not tell them apart and crashed until the attempt cap gave up.
  Raise `ContractViolation` for anything the agent wrote, keep `ValueError` for the caller's
  arguments, and let the caller catch only the former; never catch `ValueError` to cover it.
- **An agent can break its workspace, not just its files.** Test the deleted or replaced
  directory as well as malformed files inside it.
- **A test that passes at once proves nothing until a mutation makes it fail.** For tests that
  pin existing behaviour, break the line each one guards (reorder a record write and a check,
  drop a marker cleanup, catch the wrong type) and watch it fail before trusting it.

## 2026-12-10: torch_distribution element cap as a contract option

- **A cap sized against hostile payloads also bounds honest ones: make it an option and check it
  against the data when the run opens.** The fixed 2^22-element cap rejected every model, seeds
  included, once trials × event size passed it, each with the cause buried in its rejection.
  Compute the smallest footprint any valid reply could have and fail at open with the value to set.
- **A run-open size check must use a lower bound every valid model shares.** Use draws × trials ×
  prod(event_shape), never a typical size, so the check can never refuse a run some model could serve.
- **When a limit is forwarded through several layers, test raising it past the default end to end.**
  Lowering it shows one layer enforces it; raising it shows no layer still applies the old constant.
- **Limits on one path stack.** The worker's byte cap on a reply buffer still binds after the element
  cap is raised; document every ceiling on the path together.

## 2026-12-10: Della sandbox verification

- **A test of platform-specific code needs the platform's skip marker even when it only builds a
  command.** Three Seatbelt tests built a profile without running it and so looked
  platform-neutral, but the builder checks that `sandbox-exec` exists; the first Linux run failed
  them. Run the full suite on each supported platform before claiming support for it.
- **A seccomp no-network filter stops DNS before it stops connections.** Name resolution opens an
  `AF_INET` datagram socket, so a probe by host name fails with "could not resolve" and does not
  show the socket refusal. Probe a direct IP, and through the proxy where there is one, to
  confirm the filter itself.
- **On HPC clusters the network a sandbox passes through is not the host's default.** Della
  compute nodes reach APIs only through a proxy module that sets `https_proxy` and allows
  specific hosts. Check the env allowlist passes the proxy variables, and check every host a
  CLI's login needs (a subscription login may use hosts other than the public API).
- **A login file that exists is not a working login.** Check the CLI's own status on the host
  before you blame the sandbox for a logged-out result.
- **Import order can hide a cycle.** `runtime.cli_agents` couldn't be imported before `agents`
  (`agents` built its backend registry at import, importing `cli_agents` back while it was
  half-initialized). Every test imported `agents` first, so none saw it. Test a module's import
  in a fresh interpreter, and register plug-ins where they are looked up, not at import.
- **Split a test that covers two platforms rather than skipping it.** A skip marker on the whole
  test would have dropped its bwrap half on Linux, the reference platform.

## 2026-12-10: RefBank example (examples/refbank)

- **When a codebook and the code that writes the data disagree, trust the writer.** RefBank's
  codebook differs from the tables `refbank-import` uploads (`validate.R`, `merge_and_export.Rmd`)
  in five column names as well as the choices table's name (`rep_num`/`round_num`,
  `option_set`/`image_options`, `target`/`target_image`, `choice_id`/`selected_image`,
  `message_number`/`message_num`). Accept both, map them to one vocabulary, and raise an error
  when a table holds both.
- **A run config cannot pass options to a task, so each data source gets its own thin task file.**
  `task.py` (the user's data) and `task_fixture.py` (synthetic) each import the shared class from
  a sibling module. Sibling modules are copied as task code; a module in a subdirectory would not be.
- **Read task-directory files lazily.** Workers import the task code but cannot read the task
  directory, so `description_*.md` and `lenses_*.md` are read in methods, never at import.
- **Read exported CSVs as strings.** Ids that look numeric would otherwise stop matching the
  `;`-split option strings, or turn into floats when a column has gaps.
- **Build game histories once per call, not with a filter per row.** Group the history by game,
  then slice each row's prefix with `searchsorted`. A filter per row is O(N^2), and the context is
  rebuilt at every held-out step.
- **Pure-Python seeds can cache features by context identity.** Fitters call `predict` many times
  on one context object. A one-slot cache holding the object (so its id cannot be reused) keeps
  `mle` fits on 33k trials to a few seconds.

## 2026-12-10: RefBank review fixes

- **Find the key that makes a row unique in the writer's validation, not in the column names.**
  `validate.R` makes trials unique by (game_id, room_num, trial_num). Grouping history by
  `trial_num` silently merged parallel rooms: one room's choices got attached to the other
  room's target. Key records on `trial_id`, and test against the raw tables with a fixture that
  has the case.
- **Anything time-stamped after the response is outcome information.** Chat after a choice
  ("no, the other one") gives the answer away. The current trial gets only messages strictly
  before its earliest selection; later ones reach later trials only. When timing is missing,
  fail closed with an explicit opt-out, because the schema allows missing values.
- **Static per-trial records keep trials that have no response row in the history.** Build the
  records once in `load_data` and fill in kept choices from `history` alone, so dropped trials
  stay visible with an unknown outcome, and no response can come from anywhere but `history`.
- **Say exactly what a filter does to a statistic.** Dropping `unk`, which is always wrong,
  removes only errors; in a dataset that recorded no wrong images, every kept choice is correct.
- **Check a fail-closed default against the real data's coverage before shipping it.** Several
  RefBank datasets have no time stamps, so the default refuses the whole export. Say so where
  users read about the default, with each option's cost, rather than calling it a rare case.
- **A join that drops unmatched rows hides export mismatches.** Count the orphans and raise,
  like the loader's other consistency checks.

## 2026-12-10: number game reference port

- **A JAX model's precision is set by its caller, not by the model.** `jnp` code runs in float32
  unless the call is under `jax.enable_x64()`. The fitters fitted under x64 but predicted
  without it, so P(yes) = 1 − 1e-9 became 1 and a "no" scored −inf. Every path that evaluates
  model code for a score (fit, predict, check) must set the precision itself.
- **Match a fixed-prior fitter by reparameterising, not by changing the fitter.** With uniform
  priors over `PARAMS`, a parameter that is a prior quantile (pushed through the inverse CDF)
  has exactly the source's prior. Use the tail where floats are dense for the direction the
  data push: an upper-tail quantile for a scale that grows (the near-1 end of (0, 1) is coarse).
- **Merge hypotheses the data cannot tell apart, with their summed prior.** Two concepts that
  are the same set leave only their summed weight identified; one concept with the sum's prior
  (Gamma(2) + Gamma(2) = Gamma(4)) predicts the same and drops a direction that mixes slowly.
- **Estimate the Monte Carlo SE on both sides before calling a parity gap a bug.** A held-out
  score from 200 posterior draws had an SE of about 9 nats for a 45-parameter model on 61k trials
  (0.2 for 1–2 parameters); a 13.5-nat gap to a 4,000-draw reference looked systematic but was
  1.5 SE. A suspected O(1/S) bias of log mean_s p was not the cause: the reference's own
  200-draw estimate was higher than its 4,000-draw one, not lower.
- **Pointwise log-likelihoods are participant data.** log p versus log(1 − p) reveals each
  binary response, so parity references derived from real trials go in the git-ignored data
  directory, never in the repo.
- **Store a parity reference with the hash of the data it came from, and the split it used,** so
  a test against stale or mismatched references fails rather than passing by accident.
- **Test a reparameterised model where its posterior lives.** Mid-range parameter vectors
  missed the extreme quantiles the posteriors sit at (q near 1e-5, weights near 0); the layer-1
  reference now includes vectors at 1e-6, 1e-4 and 1 − 1e-4.
- **`pgrep -f <pattern>` in a wait loop matches the loop's own command line,** so it never ends;
  wait on a PID, or use a pattern the waiting shell's arguments cannot contain.

## 2026-12-10: Game of 24 port and the sequential_step contract

- **A likelihood that only scores the observed action cannot run on held-out data under the
  invariant.** Fit on observed steps (visible responses may reach the model), but predict every
  step, visible and held out, as a full distribution over the task's candidates and let the
  family check it sums to 1 and score it. The candidate distribution reproduced the observed-step
  scores to 1e-15, so nothing was lost by the stricter route.
- **When a scoring rule depends on the observed action beyond its index, carry that in the
  response, never in the context.** Think-aloud's lapse denominator depends on the action (its
  goal's subgoal count, its legality, the participant's stated results); the response is
  `(index, n_lapse)`, so the harness scores it and no context reveals it.
- **Filter state can be recomputed from the context's earlier steps instead of living in the
  worker.** A padded History of each trace's known steps gives the state before any step, for
  visible and held-out trials alike; padding needs an explicit real-step mask, since padded steps
  collide with real ones in scatters.
- **Frozen code meets inputs its source never gave it.** Think-aloud built candidate lists only for
  simulated traces; people's subgoals hold fractions, which its decomposition cannot take. Run a
  port over all the real data before trusting it, and record each guard added.
- **Optimizer parity holds only to the objective's last bits.** The same objective computed with a
  different reduction layout or jax/scipy version differs by ulps, and L-BFGS-B stops anywhere
  within its tolerance, so on flat ridges fitted parameters differ in the sixth digit (held-out
  score: 0.013 nats of 74,000). Compare fits by objective value and relative held-out score, and
  pin the source's environment to show the residual is the environment.
- **A synthetic fixture from a nested model makes its nest duplicates.** Data simulated from
  best_first made plan_until_habit fit to it within the duplicate tolerance; simulate from the
  richest model and long enough traces that the seeds stay distinguishable.
- **Do not name a task module `task`.** Two task files sharing code must import it from a
  uniquely named module; `import task` would collide across tasks in one process.

## 2026-12-10: Game-of-24 review fixes

- **Set parity tolerances per case, from the evidence, and say where the evidence came from.**
  One loose bound sized for the worst seed hid regressions in the six that agree to 1e-6; tight
  defaults plus one commented exception (with the pinned-environment gap that explains it) keep
  the test sensitive. The reference was made in think-aloud 62c68ec9b (jax 0.12.0.1, numpy 2.4.4,
  scipy 1.17.1); there the two loose seeds agree to 4.4e-11 and 5.2e-10 nats.
- **Bound every enumeration a model controls, and refuse it as the model's fault before fitting.**
  A product of integer ranges grows without limit, and a time limit is a poor gate: it reports a
  slow model, not a mis-declared one. `jax_mle_screened` caps the grid at 64 and the contract
  refuses wider grids when the file loads.
- **Keep data a test depends on where a reboot cannot remove it.** Symlinks into a scratch
  directory make the parity tests skip after a reboot; a skip looks like a pass.
- **A scoring rule that reproduces the source can still be improper; flag it, don't silently fix
  it.** An action-dependent lapse denominator rewards a model that knows it; the choice between
  parity and propriety belongs to the project owner.

## 2026-12-11: RefBank time stamps opt-in

- **Make the option that can refuse real data opt-in, and keep it strict.** The listener loader
  now ignores time stamps by default (all current-trial messages, `message_num` order) and
  `filter_by_time_stamp=True` keeps pre-choice messages, raising on any missing time stamp. One
  boolean replaced a three-way mode (`error`/`omit`); a lenient "omit" mode silently empties
  contexts and is worse than either clear choice. Supersedes the fail-closed default in "2026-12-10: RefBank review fixes".
- **When a column is read only under an option, require it only under that option.** Otherwise
  "ignored by default" is false: the export still had to carry `time_stamp`, and the
  message-length loader cast it. Test it by dropping and garbling the column.
- **Check whether a briefed change already exists before planning a RED step.** The target was
  already in the listener context on main; a test pinning existing behaviour cannot fail first.
- **When an input leaves the context, remove what can only exist with it, and test the stubs.**
  Dropping the listener's current target left `accuracy_by_rep` with nothing to condition on,
  so it was removed rather than rewritten into a new, uncited model. The fixture stub proposal
  read the target too; only the slow e2e run would have caught it, so a fast test now runs every
  stub proposal through the predictive contract.
- **Worktrees lack gitignored data, so data-gated tests skip there.** The full suite in a
  worktree skips 18 more tests (Game-of-24 and number-game parity) than in the main checkout.
  Read the skip reasons before comparing counts; a skip looks like a pass.
## 2026-12-11: RefBank speaker task (utterance embeddings, CLIP option)

- **A contract whose parameters are scalars cannot learn vector quantities; give them to the
  model as data that no split contains.** A per-image 768-D population mean cannot be a `PARAMS`
  entry, and held-out contexts never show other games, so the speaker task sets aside hashed
  reference games, in no split, whose means enter every context. Deriving such statistics from
  all games (or from the task's own guess at the split) would leak held-out responses.
- **Share, don't copy, large per-trial objects in history.** Pickle stores an object once however
  many lists refer to it; building each earlier trial's record and embedding once per context call
  keeps a context linear in trials instead of quadratic. Test it with `is`, not timing.
- **The worker's reply byte cap, not `max_dist_elements`, bounds embedding tasks.** It allows 4,096
  floats per trial, at least 64 MiB and at most 512 MiB, and serializes parameters at their
  broadcast shape: a 768-D `Normal` fits at most 43,690 trials per reply, a two-component mixture
  21,831, a three-component one 1,819 (under the 64 MiB floor only). All of RefBank does not fit;
  a dataset subset does. Compute such limits from the cap function, not by hand: the first draft
  got two of three wrong.
- **A seed that can reach another seed's predictions at a bound becomes its duplicate.** A CLIP
  kernel that includes the target itself converged to the population mean and was rejected as a
  duplicate; excluding the target and shrinking by reference count made it a distinct model.
- **Libraries that fetch in background threads can hang a process at exit.** transformers starts a
  safetensors-conversion download for PyTorch-only checkpoints (openai/clip-vit-*); it hung on
  this machine. `DISABLE_SAFETENSORS_CONVERSION=1` stops it. `faulthandler.dump_traceback_later`
  found it in one run.
- **System libraries behind optional Python packages fail with OSError, not ImportError.**
  cairosvg raises OSError when libcairo is off the loader path (uv's Python does not search
  /opt/homebrew/lib); skip on both in tests and document `DYLD_FALLBACK_LIBRARY_PATH`.

## 2026-12-11: subscription logins by default (branch subscription-only)

- **Stripping API-key variables is not enough to keep a CLI off API billing; check its stored
  login too.** codex's `auth.json` can hold an API-key login (`auth_mode: apikey`), so the env
  allowlist alone left a billing route. codex has `-c forced_login_method="chatgpt"` (checked
  without a model call: `codex -c forced_login_method="api" login status` turns a ChatGPT login
  into "Not logged in", codex 0.171.0), but on an API-key login it does not merely refuse: it
  logs out, deletes `auth.json` and exits 1. So the run reads `auth.json` at open and refuses an
  API-key login before any call; the flag only backs that up. Claude Code has no equivalent:
  `forceLoginMethod` does not refuse a saved Console login, so it stays a documented residual.
- **Before relying on a CLI's enforcement flag, find out what it does to the user's files when
  it fires.** A flag that "restricts the login method" can be destructive; test the failure
  path (with a dummy credential in a temp home), not only the success path.
- **Flags the harness adds for safety must not be overridable by user `extra_args`.** They are
  appended after the harness's own, so check them at run open for the keys that matter.
- **Classify a CLI's credential file by how the CLI reads it, not by what its fields suggest.**
  A codex `auth.json` with no `auth_mode`, an `OPENAI_API_KEY` and ChatGPT tokens looked like an
  older ChatGPT login, but codex 0.171.0 reports "API key configured" and, forced to ChatGPT,
  deletes it. Without a mode, any key now means an API-key login; `codex login` rewrites the
  file in the current form.
- **Parse CLI flags in every spelling the CLI accepts.** codex takes `-ckey=value` as well as
  `-c key=value`, `--config key=value` and `--config=key=value`; a check that misses one is no
  check.
- **Compare a full run's results with the collected test ids (`--junitxml` against
  `--collect-only`) before trusting counts.** At fdbd32f they match exactly (976); an earlier
  run reported 2 more results than were collected, a gap not reproduced.
- **When a CLI keeps subscription and API-key credentials in one store, refuse it by default
  rather than filter the store.** opencode's credential store holds `oauth`, `key` and
  `external` credentials together and its location changed across releases; filtering an
  unverified format would be speculative, so `opencode` needs `agent.allow_api_billing: true`.
- **Make a security opt-in reachable from one config key only.** The loop assigns (not
  `setdefault`) `allow_api_billing` into backend options, so `agent.options` cannot opt in
  around the run-open checks.
- **Order run-open refusals before warnings.** Putting `api_billing_policy` before
  `agent_network_policy` means a refused opencode run does not also emit the macOS warning.

## 2026-12-11: first real-agent smoke run on Della (branch smoke-fixes; incomplete)

Number game synthetic fixture, `claude_code` on Ben's subscription, cpu node `della-h12n8` with
`module load proxy/default`, 2 rounds x 3 slots, critic on. Seeding, replicates, the critic call
and critic scoring worked inside bwrap; the run exited rc=1 after 28 min during round 1's slots
(cause not yet read: the ssh session to Della dropped; the coordinator reports a subscription
usage limit). Game of 24 and RefBank speaker not yet run.

- **Check the docs' model name against the live CLI before a run.** `claude-sonnet-4-5` (the
  RefBank configs' suggestion) is not available on the subscription; `sonnet` resolves to
  `claude-sonnet-5-5`, which `MODEL_PRICES` lacks, so a budgeted run would be refused.
  `claude-sonnet-4-6` works and is priced.
- **The critic is `predictive`-only**, so `sequential_step` (Game of 24) and
  `torch_distribution` (RefBank speaker) runs cannot enable it; config load refuses.
- **One critic call can use most of `max_call_usd`.** The round-1 critic cost $3.14
  API-equivalent (5.6M cache-read tokens, ~70 exploratory tool calls before writing any
  statistic). With an incumbent that nests the generating model it found no misfit and kept
  searching. The critic prompt should say that finding no misfit is a valid result and to write
  statistics early.
- **Agents ignore the critic's per-statistic time limit unless they test it.** 3 of 12
  statistics exceeded 2 s (one statistic over 401 tables); the prompt states the limit but not
  how to check it.
- **The sandbox's read-only claude login cannot save a refreshed token.** Della's
  `~/.claude/.credentials.json` holds an 8-hour access token; an agent that refreshes it inside
  the sandbox may rotate the refresh token and log the host out. Keep agent calls out of the
  minutes around expiry and let a host-level `claude -p` refresh it (the smoke job script does
  this), or use `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`.
- **Non-interactive bash runs background jobs with SIGINT ignored**; a job script that must
  stop a run with SIGINT (so in-flight calls finish) needs `set -m`.

## 2026-12-11: smoke fixes (prices, critic prompt, long-run login)

- **Price tables go stale with each model release; source them from the pricing page.**
  `MODEL_PRICES` lacked every Claude 5.x model and priced Opus 4.5/4.6 at the Opus 4.1 rate
  ($15/$75, now $5/$25). All Claude entries now come from
  platform.claude.com/docs/en/about-claude/pricing (fetched 2026-12-11), cache writes at the
  5-minute rate; none are derived. Cache-read multipliers differ by model (0.05x on Opus 5.5 and
  Sonnet 5.5, 0.025x on Fable 5.2), so the old "0.1x input" convention would have been wrong.
- **Budgets check the config's model string, not the model the CLI reports.**
  `require_priced_model` and `SpendTracker.record` see `agent.model`, so `model: sonnet` was
  refused. Claude Code's aliases (and `[1m]`) now map to model IDs in `CLAUDE_CODE_ALIASES`; the
  aliases move with releases, so docs recommend a pinned ID (`claude-sonnet-5-5`).
- **Give agents the check, not just the limit.** The critic prompt now carries a `python -c`
  command that times a statistic on the visible table `n_bootstrap + 1` times plus every
  replicate (the harness has no check tool), and says that no misfit is a valid result and to
  write a statistic early. Checked by running the rendered command in a toy critic workspace.
- **Long claude_code runs need `CLAUDE_CODE_OAUTH_TOKEN`.** Documented in docs/sandbox.md; the
  run prints a one-line notice at open when claude_code would use its stored login.

## 2026-12-14: RefBank visible-split LOGO population means (branch refbank-visible-means)

- **Compute population context statistics in a post-split `prepare_visible` hook rather than
  holding out extra games or duplicating split logic in the task.** Giving `Run._open()` an
  optional `task.prepare_visible(visible_rows.copy())` hook right after splitting and before
  `reveal_steps`/`model_data` keeps 100% of games in the splits (`DEFAULT_REFERENCE_FRACTION = 0.0`)
  and stays compatible with every split strategy (`hash`, `column`, `values`) with zero held-out
  leakage.
- **On visible trials, use exact Leave-One-Game-Out (LOGO) means with a LOGO global-mean
  fallback.** Subtracting `(game, target)` sums/counts from visible `target` sums/counts prevents
  a visible game's own utterances from entering its `population_mean` while matching full visible
  means on held-out trials (where visible-game counts are zero) without `0/0` NaNs.
- **Guard numeric options against booleans and non-finite floats in both loader and task
  constructor.** Rejecting `bool`, `nan`, `inf`, `< 0`, or `>= 1` in `validate_reference_fraction`
  catches invalid `reference_fraction` values before data loading or splitting.

## 2026-12-15: Composable gates, configurable roles, and complexity-penalized selection (branch gates-roles-penalties)

- **Re-run all zoo-dependent gates (`DuplicateGate` and `AcceptanceGate`) on live parallel-slot
  admission.** Snapshot-only evaluation lets two concurrent slots pass against the start-of-round
  incumbent/Pareto frontier even when slot 0 raises the bar; generalizing `_recheck_duplicate`
  to `_recheck_zoo_gates` preserves deterministic sequential admission without extra worker runs.
- **Never mutate parsed YAML `raw` before computing `config_hash` when applying defaults.**
  Computing defaulted `slots = len(roles)` into local variables keeps `config_hash` tied
  strictly to the authored YAML and preserves hashes for existing configs that omit new keys.
- **Keep raw `score` separate from `penalized_score` and index `lens` roles by lens-slot
  count.** Storing `penalized_score` alongside raw `score` keeps rankings and `gap_se` intact,
  while counting `lens`-policy slots rather than raw slot index avoids skipping lenses when custom
  `roles` reorder slots.

## 2026-12-15: posterior predictive critic for torch_distribution (branch critic-torch)

- **Sample `torch_distribution` replicates under `torch.random.fork_rng(devices=[])` and lazy-import
  `torch`.** Reconstructing allowlisted distributions already happens in the harness via Phase 2 on
  `visible` reveal steps; sampling `dist.sample()` inside `fork_rng(devices=[])` keeps `seed`
  deterministic without mutating global PyTorch RNG state or importing `torch` at module load time.
- **Assign 2-D per-replicate arrays with `list(y)` and store >2-D replicates in compressed `.npz`.**
  Pandas refuses direct column assignment of a 2-D `(n_trials, D)` ndarray (`ValueError: Expected a 1D array`);
  `list(y)` stores per-trial vectors cleanly for JSONL serialization (`write_table`/`read_table`) and
  pickled statistic workers, while atomic `replicates.npz` (`allow_pickle=False`, opened binary file
  handle so NumPy does not append `.npz` to `.partial`) avoids multi-megabyte JSON files on embedding tasks.

## 2026-12-15: task adapters, `init`, `run.log` & TTY confirmation (branch adapter-init-runlog)

- **Keep `load_config`'s raw YAML dict immutable when supporting mapping-form `task`.** Copying
  `dict(raw["task"])` before popping `"path"` preserves `config_hash` for existing string-form
  configs, while `config_source_path` stays excluded from both `config_hash` and `to_record()`.
- **Separate `BaseTask`/`TabularTask` lazy I/O from module import.** Deferring data, description,
  and lenses reads until `load_data()`, `description()`, and `.lenses` keeps `task.py` safe to
  import in `copy_task_code` and worker discovery, and `task_options` calls `make_task(**options)`
  without widening `copy_task_code`.
- **Snapshot `config.yaml` and `task.md` only after `Run._open()` succeeds and guard `run.log` with
  a `threading.Lock`.** Writing provenance snapshots and opening `run.log` after split/response
  validation prevents failed `TaskError` or resume checks from mutating `run_dir`, and locking
  `RunLog.log` keeps `parallel_slots` output line-atomic.
- **Gate TTY pre-run confirmation on both `stdin.isatty()` and `stdout.isatty()` (and pass
  backend options conditionally).** Non-interactive test and Slurm invocations skip prompting,
  and `init` avoids passing `sandbox`/`allow_api_billing` kwargs to `StubAgentBackend`.

## 2026-12-17: size-cap feedback for torch_distribution agents (branch worker-cap-feedback)

From the first RefBank speaker run on Della (768-D responses), and the fix on this branch.

- **Put a 768-D harness `run_dir` on GRIFFITHS scratch (`/scratch/gpfs/GRIFFITHS/benpry/`), not
  Della home.** Home is near quota, and such a run writes gigabytes.
- **Refresh the Claude OAuth token on the login node, over ssh to `$SLURM_SUBMIT_HOST`.** On
  compute nodes `claude -p` cannot refresh it (401 through the proxy).
- **Export `REDIVIS_API_TOKEN` where non-interactive shells see it.** It lives in `.bash_profile`,
  which non-interactive ssh does not load.
- **Give 768-D runs with a critic at least 64 GB of RAM.** The critic wrote a ~7.4 GB
  `replicates.npz` per round and the job peaked at 56.6 GB.
- **Tell agents a cap's numbers, not just that something failed.** The worker's byte cap
  rejected 5 of 6 round-1 proposals (3-component 768-D mixtures, 4,611 values per trial over a
  4,096 budget) as "the model's worker returned an invalid result", and repairs repeated the
  mistake. Now the prompt states the per-trial budget, and `SizeCapExceeded` reasons give the
  model's size and the cap, per trial and in all; `validate` (so `check-model`) applies the byte
  cap too.
- **Compute agent-facing budgets from the visible split and the config only; never echo what a
  model sent for held-out trials.** Held-out contexts hold earlier held-out responses, so the
  size of a held-out reply is a channel model code controls. A held-out cap failure says only
  that it was the size cap and repeats the visible-size budget.
- **PyTorch broadcasts `Normal`'s `loc` and `scale` to one shape at construction, so a shared
  `scale` does not shrink the wire buffer.** Count 2·K·D + K values per trial for a K-component
  D-dimensional mixture (`docs/design.md` had claimed a shared scale doubled the trials).
- **Re-raise a wrapped `ContractViolation` as `type(exc)(...)`** so subclasses such as
  `SizeCapExceeded` survive the "at params ..." prefix and name the `error_type` in `run.log`.
- **An empty `_RoundSnapshot` lets a fast test build a proposer prompt from an opened `Run`**
  without seeding the zoo (which spawns workers).
- **Make a self-check apply caps at the same draw count as the worker.** The worker caps all S
  draws of a reply together; a check at one draw is looser for S > 1, so it may pass a model the
  worker rejects. A peek at a refused reply's first bytes tells a malformed spec from values
  over the byte cap without reading the rest.

## 2026-12-17: critic failures reported as ok (branch critic-failures)

From the second RefBank speaker run on Della (`speaker_sonnet_v2`, 768-D): every statistic of
all three critic rounds errored, yet `critic.json` said `ok` and `run.log` said
`critic ok stats=8 significant=0`. Proposers got no misfit section (`misfit_summary` returns `""`
when nothing computed), so they were not misled, but the failure was invisible.

- **A critic with no computed statistic is a failure, not a clean bill of health.** The stage is
  now `failed` (report kept, first error in the reason) when no statistic was written or every one
  errored; `run.log` counts `computed=` and `failed=`; `status` and `report` show each critic
  round. The next critic's `previous_results.json` is the latest scored report even if it failed,
  so it sees the errors.
- **Tell agents to read tables the way the harness passes them.** The prompt said
  `pd.read_json(path, lines=True)`, which turns digit strings into integers (`game_id` "1000" ->
  1000). The round-2 and round-3 critics subsampled with `game_id % 10 == 0`, which worked in
  their workspace and raised `TypeError: not all arguments converted during string formatting`
  on the string ids the harness passes. The prompt now loads tables with `load_table` (below).
- **2 s per statistic is too tight for 768-D responses.** Each statistic runs on n_bootstrap +
  n_replicates + 1 = 401 tables, so 2 s is ~5 ms per table. The round-1 statistics (a Python loop
  over trials, ~15-20 ms per table) timed out; the critic knew it ("about 20 ms per table across
  roughly 400 tables is over the budget") and submitted anyway. The fixes it then made for speed
  (first 8 embedding dimensions, 1 game in 10) are what triggered the `% 10` bug. The limit is now
  `critic.per_stat_timeout_s` (default 2.0), and the prompt states the per-table budget.
- **Don't make a timing check read gigabytes.** The old timing command read all 200 replicate
  JSONL files (13 GB for RefBank); critics timed on 30 instead. It now times the visible table
  n_bootstrap + 1 times and one replicate n_replicates times.
- **Give the critic the harness's tables, not a JSON approximation of them.** JSON loses
  dtypes (digit strings become integers under pandas' default) and arrays (they come back as
  lists). `np.stack` of 6,293 x 768 lists takes ~60 ms per table on a Mac (0.15-0.23 s on
  Della) but ~2.4 ms for the arrays the harness passes, so critics timed vector statistics ~25x
  too slow and cut them down. The workspace now has `load_table.py` (a standalone copy of
  `critic/load_table.py`) and `data/schema.json` (each table kind's column dtypes and array
  dtypes); the prompt loads every table with it, and a test checks that the prompt's own load
  calls reproduce the harness's tables value by value and type by type.
- **Open:** the critic has no repair call within a round; each statistic worker is sent the
  pickled visible table, replicates and bootstrap indices (~8 GB for RefBank at 200 replicates).

## 2026-12-18: a critic repair call (branch critic-repair)

- **Give the critic one repair call, as proposers get one, when none of its statistics
  computed** (none written, or every one errored): call `round_RRR/critic/repair` in the same
  workspace, prompted with each statistic's name and error (only what `critiques.md` already
  records, from visible data), the rule (one finite float per table, N tables within the limit),
  then the original prompt. Partial failures and contract breaks (too many files, an unreadable
  file, a removed workspace) get none: a partial critique is already useful, and the others are
  not an error in a statistic's code.
- **Persist the first outcome before a repair edits the files it was computed from.** The
  repair works in the scored workspace, so a resume that re-scored "the first attempt" would
  score the repaired files. `before_repair.json` holds the first scoring's outcome until
  `critic.json` (which keeps it as `before_repair`) is written; the repair's scoring has its own
  marker (`repair/evaluating.json`).
- **Print agent-facing numbers as plain rounded numbers.** `.2g` printed RefBank's 60 s over
  401 tables as "1.5e+02 ms per table"; round to two significant figures, then format with `g`.
- **RefBank 768-D critics need ~60 s per statistic**, not the 2 s default (~5 ms per table over
  401 tables, while stacking one table's embeddings alone takes a few ms). The speaker configs'
  real-search block now shows `critic: {enabled: true, per_stat_timeout_s: 60}`; the default
  stays 2 s.

## 2026-12-18: user docs (branch docs)

- **Check user docs against the code by running every command they show**, not from memory or
  older docs: `init`'s fitter default comes from the contract while a config without `fitter`
  gets `mle`; `hash` splits meet their fractions only on average (the toy gets 24/6/10 of 40).
- **Any file change in the harness checkout blocks resume** (`code_commit` hashes uncommitted
  and untracked files), so editing docs between runs refuses to resume them. Users need to know
  this; it is in the guide's troubleshooting.
- README holds the quickstart; `docs/guide.md` is the user guide. Change them with the CLI or
  config they describe.
