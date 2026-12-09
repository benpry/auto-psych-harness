# auto-psych-harness: interfaces (step 1)

The harness runs the inner loop of agent-driven cognitive modeling on a fixed dataset. Coding
agents propose models as Python files; the harness validates, fits and scores each one on
held-out data, admits or rejects it through gates, ranks the zoo, and repeats for a set number
of rounds. At the end it scores a lockbox once.

Five plug-ins vary between runs, each chosen by name in the run config: the `Task`, the
`Contract`, the `ResponseFamily` (named by the task), the `Fitter` and the `AgentBackend`.
Everything else (split, gates, ledger, zoo, ranking, resume, lockbox) is harness code and is
the same for every run. Step 1 implements one of each plug-in: the `predictive` contract, the
`bernoulli` family, the `mle` fitter and the `stub` agent backend. Sections marked *planned*
are designs only.

## Data passed between plug-ins

```python
@dataclass(frozen=True)
class ModelData:          # one split, as models and fitters see it
    context: Any          # Task.context(rows): whatever the task's models read
    y: np.ndarray         # the response column, one entry per trial
    groups: np.ndarray    # the grouping unit of each trial, as strings
```

The harness builds a `ModelData` for each split. A fitter never sees the data table, only these.

## The invariant: model code never holds a held-out response

No process that executes model code ever holds a held-out response. Every protocol below is
shaped by this rule, and every new contract and fitter must keep it.

- The harness process loads no model code. It holds the data, splits it, and scores.
- For each evaluation it starts a **model worker** (`worker.py`): a child process started by a
  fork server, so it shares none of the harness's memory. The worker works in two phases.
  - **Phase 1 (visible).** The worker gets the model file, the plug-in names and the visible
    `ModelData` with its responses, and nothing held out. It runs `Contract.validate`,
    `Fitter.fit` and `Fitter.predict` on the visible rows, and replies in JSON: the
    parameters, convergence, the fitter's note and the visible predictions, or the model's
    error. Phase 1 is the only phase whose text may reach agents.
  - **Phase 2 (held out).** Only after phase 1's reply does the harness send the hidden (or,
    at the end, lockbox) **context only**, with no `y` and no groups. The worker replies with
    numbers only: one float64 per trial, in a binary message of the exact expected size.
    Any failure, malformed reply or timeout in phase 2 rejects the candidate with one fixed
    reason ("the model failed while predicting held-out trials").
- The harness computes the in-sample log-lik from the visible predictions and responses, so
  the model cannot forge it. It checks the held-out predictions with `family.check_prediction`
  and scores them with `family.log_prob` against the held-out responses. It reads replies as
  JSON of an exact shape (parameters must be finite floats) or as raw floats, never unpickles
  them (the model controls the worker and could send objects that run code when unpickled),
  and reads them against the deadline with a size cap.

A second rule follows: **no text made by model code that has seen a held-out context reaches
an agent.** Before the two phases, a model could spell hidden `x` values into an exception's
class name (which reached the repair prompt) or into forged parameter names and notes (which
reached the zoo table). In RefBank, contexts carry earlier responses in the same game, so that
channel would leak responses too. `tests/test_loop.py` runs three such adversaries and scans
every prompt and workspace for hidden values embedded in any string. Step 1 assumes each
family predicts one number per trial; a family with richer predictions needs a size per trial
in the phase-2 format.

A reviewer's adversarial model walked the stack to the held-out `y` and scored a held-out
log-lik of −2e-10 before this rule existed. `tests/models/adversary.py`, which searches the
stack, `gc` objects and module globals, is now held to chance. The rule covers memory only; the
step-2 sandbox adds filesystem and network isolation around the worker, which also closes
the disk as a channel (phase-2 code could write held-out contexts to a file an agent later
reads).

## Task

```python
class Task(Protocol):
    name: str
    group_column: str      # the unit for splits and clustered SEs (stimulus, game, problem)
    response_column: str   # what the models predict
    family: str            # the ResponseFamily of response_column
    lenses: Sequence[str]  # optional exploration prompts for explore slots
    def load_data(self) -> pd.DataFrame: ...
    def context(self, rows: pd.DataFrame) -> Any: ...
    def description(self) -> str: ...                     # markdown: the task as participants saw it
    def seed_models(self, contract: str) -> dict[str, Path]: ...
    def simulate(self, model: LoadedModel, params: Mapping[str, float],
                 rng: np.random.Generator) -> pd.DataFrame: ...
```

- **The data table** is one row per trial. The harness hashes it into the run manifest and
  refuses to resume a run whose data changed.
- **The split** is by `group_column`, never by trial: `split_groups` assigns every group to
  `visible`, `hidden` or `lockbox` (default 60/20/20, met on average). Grouping by trial would
  leak: trials of one stimulus or game move together.
  - Each group's split is a hash of its own id with a seed, so adding groups (RefBank's data
    grow) never moves an existing group between splits. The lockbox and hidden hashes carry
    different domain labels, so they stay independent even when `seed == lockbox_seed`.
  - The lockbox test hashes with a fixed `lockbox_seed` (default 0), so replicate runs that
    differ only in `seed` share one lockbox and reshuffle only visible vs. hidden
    (think-aloud's rule).
- **`context(rows)`** gives models everything they may read about those trials. It must not
  contain the response of any trial it is asked to predict. It may contain earlier responses
  within the same group (a game's history), because a group is never split.
  It is called once per split.
- **`seed_models(contract)`** returns literature models written for the named contract; a
  task can offer seeds for several contracts.
- **`simulate`** draws a synthetic dataset with the real data's design from a model at given
  parameters. It is used to generate the toy data and, later, for recovery studies and
  simulate-and-refit checks.

Why a protocol and not a config file: what a model reads differs per task (SR features, RSA's
`Context`, think-aloud's precompiled `History`), so `context` has to be code. The rest of the
task is plain attributes.

## ResponseFamily

```python
class ResponseFamily(Protocol):
    name: str
    def check_prediction(self, prediction: Any, n: int) -> Any: ...   # raises ContractViolation
    def log_prob(self, y: np.ndarray, prediction: Any) -> np.ndarray: ... # pointwise, length n
    def sample(self, prediction: Any, rng: np.random.Generator) -> np.ndarray: ...
```

The family turns a model's prediction into a likelihood. Under the default contract the agent
writes the prediction and the harness owns the likelihood, so "likelihood hacking" is not
possible and no data-contract gate is needed. `check_prediction` is the family's half of the
contract: `bernoulli` needs a finite array of n probabilities in [0, 1].

*Planned:*
- `categorical_varying`: a list of n probability vectors, each the length of its trial's
  option set, with y the chosen option's index in that set.
- `poisson` and `negative_binomial` for counts.
- `sequential_action`: see `sequential_step` below.

Families with nuisance parameters (negative-binomial dispersion, a lapse) will declare them as
`nuisance_params: dict[str, tuple[float, float]]`, fitted alongside the model's own. Step 1 has
none, so the field does not exist yet. Each new family gets a simulate-and-refit test.

## Contract (decision 2: a plug-in per run)

```python
class Contract(Protocol):
    name: str
    model_filename: str               # what the agent writes in its workspace
    fitters: tuple[str, ...]          # the Fitters that can fit this contract's models
    def prompt_fragment(self) -> str: ...   # markdown that explains the contract to agents
    def validate(self, path: Path, data: ModelData, family: ResponseFamily) -> LoadedModel: ...
    def check_model(self, path: Path, data: ModelData, family: ResponseFamily,
                    fitter: Fitter) -> str: ...

class LoadedModel(Protocol):          # what a Fitter consumes; its shape is the contract's
    path: Path
    hypothesis: str                   # the model's docstring, for the ledger and briefs
```

- **`validate`** loads the file and checks it against data (the visible split). It runs in the
  model worker, never in the harness process (see the invariant above).
  - It raises `ContractViolation` with a reason the repair agent can act on.
  - Any exception raised while executing the model's own code counts as a model failure too
    (see "Failure attribution").
- **`check_model`** is the same validation plus a fit on the visible data. It returns a short
  report: parameters, in-sample log-lik, and parameters at a bound.
  - Agents run it from their workspace with `auto-psych-harness check-model --workspace .`, in
    their own process, which holds visible data only.
  - The admission gate runs the same checks, so a model that passes `check_model` fails
    admission only on its fit or as a duplicate.
- **`fitters`** is checked against the run config at load time, so a run cannot pair a PyMC
  contract with an MLE fitter.

The run config names one contract per run (`contract: predictive`). Different runs, even on one
task, can use different contracts; their zoos are not comparable across runs except through
held-out log-lik on the same split.

How the three contracts map onto this:

| | `predictive` (default, step 1) | `pymc_full` (*planned*) | `sequential_step` (*planned*) |
|---|---|---|---|
| Model file defines | `PARAMS = {name: (low, high)}`, `predict(params, context)`, docstring | `build_model(data) -> pm.Model` with an observed `y`, priors, docstring | `PARAM_NAMES/BOUNDS/INITIAL_PARAMS`, `step_prob(step, values, params, tables)` and optional hooks |
| Who owns the likelihood | the harness: `family.log_prob(y, predict(...))` | the agent, for fitting on visible rows; held-out scoring is the harness's | the harness: lapse mixture over legal actions, latent filter |
| `validate` checks | bounds finite, `predict` returns a valid prediction at the bound midpoint and at random draws | a data contract: the observed RV is exactly `y`, no `Potential` on responses, finite logp | normalized step probabilities, `checkify` (no NaN or out-of-range index), finite gradient |
| Context | the task's `context` | the task's `context`, bound as `pm.Data` | the task's precompiled `History` |
| Family | any | the task's family, used only to score held-out predictions | `sequential_action` |
| Fitters | `mle` (step 1); `numpyro_nuts` later | `nuts`: `fit` builds the model on the visible rows and samples; `predict` swaps in the held-out context with `pm.set_data` and returns posterior-mean predictive probabilities of each response | `jax_mle` |

`pymc_full` keeps the invariant even though the agent writes the likelihood: the agent's model is
built and sampled on visible rows only in the worker, and only its posterior predictive
probabilities for held-out contexts come back. The harness scores them. PSIS-LOO on visible rows
remains available as a diagnostic, not as the ranking score.

## Fitter

```python
@dataclass(frozen=True)
class Fit:                           # what a fitter reports from the worker
    params: dict[str, float]
    train_loglik: float              # in-sample, visible split (the harness recomputes it)
    converged: bool
    note: str                        # why it did not converge

class Fitter(Protocol):              # runs in the model worker
    name: str
    def fit(self, model: LoadedModel, train: ModelData, *, seed: int) -> Fit: ...
    def predict(self, model: LoadedModel, params: Mapping[str, float], context: Any,
                n: int) -> Any: ...  # the family's prediction for n trials

@dataclass(frozen=True)
class FitResult:                     # assembled by the harness from a Fit and the scores
    params: dict[str, float]
    train_loglik: float
    heldout_pointwise: np.ndarray    # log_prob(hidden y, prediction), computed by the harness
    heldout_groups: np.ndarray       # each hidden trial's group
    converged: bool
    trusted: bool                    # converged, all values finite, pointwise <= 0
    reason: str                      # why not trusted ("" when trusted)
    wall_time_s: float
    fitter: str
    score = property(lambda self: float(self.heldout_pointwise.sum()))
```

- `fit` sees only the visible rows. `predict` sees a held-out context without responses, so
  a fitter cannot score held-out data itself: the harness does it with the family.
- Pointwise held-out values let the harness compute clustered SEs, duplicate checks and
  (later) any selection rule without refitting.
- The lockbox is a second worker job: the stored parameters are passed in, the worker skips
  fitting, and it predicts the lockbox contexts.
- `mle` (step 1): scipy L-BFGS-B from `n_starts` uniform starts within the bounds, using
  finite-difference gradients. A non-finite objective at a point counts as +1e10. The best start
  must report convergence.
- An untrusted fit is rejected at admission and never scored. Held-out lpd > 0 counts as
  untrusted; the open campaign once "scored" +121,409 nats this way.
- The trust gate stops only honest models. The fitter runs in the worker beside model code,
  so `converged` and the note are whatever the model lets the optimizer report (model code
  can patch scipy or forge the phase-1 reply). The harness recomputes the in-sample log-lik
  and scores held-out data itself, so a forged `converged` admits a fit that did not
  converge but cannot inflate its score. A trustworthy convergence check needs a fitter
  outside the model's process, which step 1 does not have.
- Seeds are derived from the run seed and the entry id, so refits are reproducible.

A task can bring its own fitter (think-aloud needed JAX gradients and shape bucketing). This
is why the Fitter is a protocol and not a function.

## AgentBackend

```python
@dataclass(frozen=True)
class AgentCall:
    call_id: str            # "round_002/slot_1" or "round_002/slot_1/repair"
    prompt: str             # the full assembled prompt, already saved to disk by the engine
    workspace: Path         # the agent's only writable directory
    model_filename: str
    model: str | None       # the LLM, e.g. "claude-opus-5-5"
    timeout_s: float

@dataclass(frozen=True)
class AgentOutcome:
    status: Literal["completed", "timeout", "limit", "error"]
    limit: AccountLimit | None = None    # AccountLimit(waitable: bool, resets_at: str | None)
    usage: TokenUsage = TokenUsage()     # input, output, cache_read, cache_write tokens
    detail: str = ""

class AgentBackend(Protocol):
    name: str
    def run(self, call: AgentCall) -> AgentOutcome: ...

class CliAgentBackend(AgentBackend, Protocol):     # planned, step 2
    def argv(self, call: AgentCall) -> list[str]: ...
    def parse_output(self, stdout: str, stderr: str, returncode: int) -> AgentOutcome: ...
```

- `run` is all the engine sees. Step 1's `StubAgentBackend` copies a predetermined file (keyed
  by `call_id`) into the workspace, or writes nothing when none is configured.
- The CLI backends (step 2) share one `run`: start the process group, enforce the timeout,
  write the stream to disk, and call `parse_output`.
- **Limits are read from structured fields.** For example, Claude's result event carries
  `is_error: true` with `api_error: "usage_limit_reached"`, and its `subtype` still reads
  `"success"`. Think-aloud's regex over the message text missed the current wording, and
  43 rounds recorded six failed slots for that reason.
- Planned backends, each with a choice of model:
  - `claude_code` (`claude -p --output-format stream-json ...`);
  - `codex` (`codex exec --json`);
  - `agy` (Antigravity CLI);
  - `opencode` (`opencode run --format json`).

## RunConfig

```yaml
schema_version: 1
label: exploratory          # or confirmatory (hub rule: every analysis is labelled)
run_dir: runs/toy           # relative paths resolve against the config file's directory
task: task.py               # a Python file that defines TASK
contract: predictive
fitter: {name: mle, n_starts: 4}
agent: {backend: stub, model: null, timeout_s: 1800, options: {proposals: {...}}}
rounds: 2
slots: 3
split: {visible: 0.6, hidden: 0.2, lockbox: 0.2, seed: 1, lockbox_seed: 0}
duplicate_tolerance: 0.001  # nats, mean absolute pointwise held-out log-prob difference
model_timeout_s: 600        # wall-clock limit per candidate worker job; seeds have none
```

The family is not in the config: it is a property of the task's response. `run.json` records
the resolved config (absolute paths) and `config_hash`, a hash of the parsed YAML before paths
are resolved, so comments, formatting and moving the directory do not change it.

**Slot roles.** One slot gets `[explore]`, two get `[explore, refine_best]`, and three or more
get `explore × (N−2)`, then `refine_best` and `refine_other`. Explore slots take the task's
lenses in rotation. A `refine_other` slot targets the ranked zoo's entries after the best, in
rotation by round.

## Run directory and records

```
<run_dir>/
  run.json                  manifest: schema_version, label, resolved config, config_hash,
                            data_hash, split sizes, harness version
  split.json                group -> visible | hidden | lockbox (never in a workspace)
  ledger.jsonl              one line per seed or candidate attempt: admitted or rejected
  zoo/<entry_id>/           model.py, fit.json, origin.json  (seed__<name>, round_002__slot_1)
  seeding_complete.json
  rounds/round_002/
    slot_1/prompt.md        the full prompt of this agent call
    slot_1/agent.json       AgentOutcome (boundary: the agent is not rerun)
    slot_1/evaluation.json  gate outcome
    slot_1/workspace/       the agent's directory: model.py, data/visible.jsonl,
                            data/visible_model_data.pkl, zoo/<entry_id>.py, TASK.md,
                            workspace.json (plug-in names only, no paths outside)
    slot_1/repair/...       the same four for the repair call
    round_complete.json     admitted, rejected, ranking with clustered SEs (the round is
                            immutable from here)
  final/selection.json      the model chosen on the hidden split, written before the lockbox
  final/lockbox.json        every zoo entry's lockbox score at its visible-split fit (no
                            refit); written once
```

- Every JSON record carries `schema_version: 1`. Readers refuse other versions, not unknown
  keys.
- Every write is atomic (temporary file, then rename), and zoo entries are renamed into place
  as whole directories.
- **Resume.**
  - A round with `round_complete.json` is never touched.
  - For an unfinished round, the harness drops that round's zoo entries and ledger lines, then
    redoes it. A slot whose `agent.json` exists reuses its workspace instead of calling the
    agent again.
  - The zoo and ledger are append-only except for an unfinished round's entries.
- **Lockbox.** It is scored only when `final/lockbox.json` is absent. Selection is written
  first and never reads lockbox scores. Each entry is scored at the parameters it was ranked
  with (fit on the visible split), so the lockbox tests exactly the model that was selected.
  The lockbox data never reach disk.
- *Planned for step 2:* code commit, a refusal to resume on changed code, and token and spend
  totals in `run.json`.

## Gates and failure attribution

A candidate is admitted only if all of these hold, in order:
1. The agent wrote `model_filename`.
2. `contract.validate` passes.
3. The fit is trusted and its held-out log-lik is finite.
4. It is not a duplicate: its mean absolute pointwise held-out log-prob difference from every
   zoo entry, earlier admissions in the same round included, is above `duplicate_tolerance`.

A rejected candidate gets one repair call, whose prompt carries the rejection reason; the repair
result goes through the same gates. A rejection has a `reason`, which reaches agents through the
ledger digest and repair prompts, and a `detail`, kept in the ledger and `evaluation.json` for
the harness only. Reasons never describe held-out rows: "the held-out log-likelihood is not
finite", not how many trials, and any failure while predicting held-out trials gets one fixed
reason (see the invariant). Admission runs in slot order, so duplicates resolve
deterministically.

**A model's failure is not an infrastructure failure.**

| | Example | Result |
|---|---|---|
| Model failure | anything that goes wrong in the model worker after its handshake: an exception (including `ContractViolation`, `KeyboardInterrupt`, errors inside numpy called from the model), a model file that is not UTF-8, the worker dying (exit, signal, out of memory), not delivering a whole reply within `model_timeout_s` (a reply that stalls midway included), a reply announced as larger than the cap, a phase-1 reply that is not JSON of the exact shape (numbers that are not finite floats, or nesting too deep to parse), a reported `error` (which the model could forge), any phase-2 failure; also invalid held-out predictions, an untrusted fit, a duplicate, no file written, agent timeout | the candidate is rejected with a generic reason |
| Infrastructure failure | a model worker that fails to start or to hand-shake (before model code is loaded), every seed failing with the same exception type, `AgentOutcome.status` of `limit` or `error` | `InfrastructureError` is raised; the round is not recorded and reruns on resume |

Seeds are trusted code, so if every seed fails with the same exception type (a `KeyError` from
a context that lacks a column, say), the harness blames the task and raises
`InfrastructureError` rather than starting a run with an empty zoo.

**The handshake.** Before importing model code, the worker starts its own process group, starts
a thread that kills that group when the harness goes away, builds the contract, family and
fitter, and sends `ready`. Model code cannot forge that message because it has not been loaded.
So a failure before `ready` is the harness's, and any failure after it is attributed to the model.
A harness bug that strikes after the handshake would reject every model alike; the seed rule
above is the backstop that turns that into an infrastructure error.

**Limits.** Candidates get `model_timeout_s` of wall-clock time after the handshake (default 600),
both phases together; the deadline bounds the reads themselves. Seeds are never time-limited,
since their time is the baseline. On timeout, and whenever the harness finishes with a worker,
it kills the worker's process group; if the harness itself is killed, the worker's watchdog
kills the group. That stops honest models and their ordinary subprocesses, **not a hostile
model**: a double fork plus `setsid` puts a process in a new group that `killpg` never reaches
(a review left such an orphan running under PID 1), and model code can patch `os.killpg` in
the worker so the watchdog does nothing. Only the step-2 sandbox's PID namespace guarantees
that everything a model started dies with its worker.

Step 1 evaluates candidates in the model worker, and agent workspaces are ordinary
directories. Two partial measures keep paths away from model code: `workspace.json` names
nothing outside the workspace (`check-model` reads the pickled visible `ModelData` instead of
importing the task), and the worker runs in a fresh temporary directory that holds only a copy
of the model file, so `__file__` and the working directory lead nowhere.

That does not stop code from reading the disk by absolute path or from the harness package's
location. `tests/models/reads_data_by_path.py` finds the toy's `data.csv` that way and beats
chance; its test is `xfail(strict=True)` until step 2. The run directory is also readable:
`zoo/*/fit.json` stores pointwise hidden log-probabilities and `split.json` the split.

**Hard requirement for step 2:** the model worker and the agent run in a filesystem sandbox that
cannot see the task data, the run directory, or other processes, and the worker runs in its
own PID namespace, so ending it ends everything the model started. On Linux that is bubblewrap
(as in think-aloud and auto-psych). macOS needs its own answer (`sandbox-exec` profiles are one
candidate); without one, real runs are Linux-only and a Mac runs only stub agents.
- The sandbox (step 2) wraps the worker in filesystem and network isolation. The worker's
  result protocol already separates model failures from infrastructure failures, so this table
  stays the same.
- The **critic** stage (planned) slots in before the proposers, and its output enters the
  prompt like the zoo summary does.

## RefBank, sketched

RefBank's iterated reference games become one Task per modeled response; both share a loader.

- **`refbank_listener`**, which predicts choices:
  - `group_column = "game_id"`.
  - Each trial row has `game_id, rep_num, trial_num, option_set` (a list of image ids whose
    length varies), `target` and `choice_id`.
  - The free-text messages are joined in as a per-trial `messages` column of speaker text.
  - `context` gives, per trial, the option set, the messages, `rep_num`, and the game's earlier
    trials (target, messages, choice). Earlier trials are allowed because games are never split.
  - The response is the index of `choice_id` in `option_set`.
  - The family is `categorical_varying`.
  - Models are `predictive`: `predict` returns one probability vector per trial, and text-based
    models can compute features from `context["messages"]`.
- **`refbank_message_length`** predicts counts:
  - It uses the same groups and context, without the listener's choice on the current trial.
  - The family is `poisson` or `negative_binomial`, whose dispersion is the first nuisance
    parameter.

Their loaders read the Redivis export. The token and the CC-BY-NC licence stay with the user.
The loader accepts either table name, `choices` or `selections`.
