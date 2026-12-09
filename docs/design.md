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
    context: Any          # Task.context(rows, history): whatever the task's models read
    y: np.ndarray         # the response column, one entry per trial
    groups: np.ndarray    # the grouping unit of each trial, as strings
```

The harness builds a `ModelData` for each split. A fitter never sees the data table, only these.

## The invariant: what a model may see when it predicts a held-out trial

When model code predicts a held-out trial, it has seen exactly:

- the visible data, responses included;
- the contexts of held-out trials at the same or an earlier step (see below), which the task
  built from the held-out responses of earlier steps of their own groups;
- nothing else: never the response of that trial, of a trial at the same step, or of a later
  one, and nothing the model wrote earlier that depended on them.

Every protocol below is shaped by this rule, and every new contract and fitter must keep it.

- The harness process loads no model code. It holds the data, splits it, builds every
  context from the task (never from model code), and scores.
- For each evaluation it starts a **model worker** (`worker.py`): a fresh interpreter spawned
  by the harness itself, so it shares none of the harness's memory and no process with other
  jobs. (A shared fork server let one model `SIGSTOP` it and hang the next job's start, and
  that innocent candidate was rejected as unfinished. Spawning costs about 0.5 s per job, against
  minutes per agent call.) Starting the worker and its handshake must finish within
  `START_TIMEOUT_S` (120 s), or the harness raises `InfrastructureError`. The worker works in
  two phases.
  - **Phase 1 (visible, batch).** The worker gets the model file, the plug-in names and the
    visible `ModelData` with its responses, and nothing held out. It runs
    `Contract.validate`, `Fitter.fit` and `Fitter.predict` on the visible rows, and replies in
    JSON: the parameters (exactly the names the file declares plus the family's nuisance
    parameters, with no collisions), convergence, the fitter's note
    and the visible predictions, or the model's error. Phase 1 is the only phase whose text
    may reach agents.
  - **Phase 2 (held out, step by step).** Only after phase 1's reply does the harness reveal
    the hidden (or, at the end, lockbox) split, in the causal order of `task.reveal_steps`.
    Step t holds every held-out group's trials at its t-th position by the task's
    `order_column` (tied trials, such as several listeners on one trial, share a step; a task
    with no order has one step). The harness sends step t's contexts, built with the responses of
    steps before t as history, and reads the predictions for step t before it sends step
    t + 1, whose contexts may hold step t's responses. Steps are batched across groups, so
    round trips equal the most trials any group has. The worker replies with numbers only:
    exactly the float64 values `family.prediction_sizes` gives for the step's trials, in a
    binary message of that size. Any failure, malformed reply or timeout in phase 2 rejects
    the candidate with one fixed reason ("the model failed while predicting held-out
    trials").
- The harness computes the in-sample log-lik from the visible predictions and responses, so
  the model cannot forge it. It checks the held-out predictions with `family.check_prediction`
  and scores them with `family.log_prob` against the held-out responses. It reads replies as
  JSON of an exact shape (declared model plus family nuisance parameter names, finite floats) or as raw floats, never
  unpickles them (the model controls the worker and could send objects that run code when
  unpickled), and reads them against the deadline with a size cap (for phase 1, 256 KiB plus
  40 bytes per visible prediction value).

Why step by step: if a trial's context carries its group's earlier responses (RefBank games,
think-aloud histories), trial t + 1's context holds y_t, and a model given a whole split at
once can look it up. `tests/tasks/coin_flips` (fair flips, each context holding its game's
history) and `tests/models/reads_next_history.py` show it: predicted in one batch, the model
scored −3.1 nats on 40 held-out flips where chance is −27.7; revealed step by step it is held
to chance.

A second rule follows: **no text made by model code that has seen a held-out context reaches
an agent.** Before the two phases, a model could spell hidden `x` values into an exception's
class name (which reached the repair prompt) or into forged parameter names and notes (which
reached the zoo table). In RefBank, contexts carry earlier responses in the same game, so that
channel would leak responses too. `tests/test_loop.py` runs three such adversaries and scans
every prompt and workspace for hidden values embedded in any string.

**What agents do learn from held-out data.** Agents see these, and nothing else, derived from
hidden responses:

- each zoo entry's summed hidden log-lik, its gap to the best and the gap's clustered SE (the
  zoo table);
- whether each candidate was admitted or rejected, and the fixed rejection reasons that
  depend on held-out scores ("the held-out log-likelihood is not finite", "a held-out
  log-probability is above 0", "the model failed while predicting held-out trials");
- for a duplicate, the id of the zoo entry it duplicates.

Lockbox scores reach no agent.

A reviewer's adversarial model walked the stack to the held-out `y` and scored a held-out
log-lik of −2e-10 before the worker existed. `tests/models/adversary.py`, which searches the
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
    response_derived_columns: Sequence[str]  # optional: columns computed from the response
    order_column: str | None  # the order of trials within a group; None if they are independent
    family: str            # the ResponseFamily of response_column
    lenses: Sequence[str]  # optional exploration prompts for explore slots
    def load_data(self) -> pd.DataFrame: ...
    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> Any: ...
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
- **`context(rows, history)`** gives models everything they may read about `rows`, which come
  without their responses or `response_derived_columns` (RefBank's `choice_id` and
  `correct`: dropping only the response would let them through). `history` holds rows with responses; a trial's context may use those
  of its own group that come before it by `order_column` (a game's history), because a group
  is never split, and never its own response or a later one.
  - For the visible split it is called once (`rows` are all visible trials, `history` the same
    rows with responses; the task picks each trial's earlier ones).
  - For a held-out split it is called once per step (`reveal_steps`): `rows` are each group's
    t-th trials and `history` holds exactly the earlier steps. The harness builds these
    contexts; model code never does.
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
    nuisance_params: tuple[str, ...]                            # fitted alongside the model's own
    nuisance_param_bounds: Mapping[str, tuple[float, float]]    # bounds for each nuisance param
    prediction_description: str                                 # what a prediction is, for the prompt
    def prediction_sizes(self, context: Any, n: int) -> np.ndarray: ...  # numbers per trial
    def check_prediction(self, prediction: Any, sizes: np.ndarray) -> np.ndarray: ...
        # the flat canonical form (sizes.sum() floats, trial after trial); raises ContractViolation
    def log_prob(self, y: np.ndarray, prediction: np.ndarray, sizes: np.ndarray,
                 nuisance: Mapping[str, float]) -> np.ndarray: ...  # pointwise, length n (NumPy or JAX)
    def sample(self, prediction: np.ndarray, sizes: np.ndarray, rng: np.random.Generator,
               nuisance: Mapping[str, float] | None = None) -> np.ndarray: ...
```

The family turns a model's prediction into a likelihood. Under the default contract the agent
writes the prediction and the harness owns the likelihood, so "likelihood hacking" is not
possible and no data-contract gate is needed. `check_prediction` is the family's half of the
contract: `bernoulli` needs a finite array of n probabilities in [0, 1].
`prediction_description` is the family's other half: the contract's prompt says what a
prediction is in the family's words (`bernoulli`: P(response = 1) per trial), so a task with
another family never tells agents to return probabilities of a binary response.

A prediction may hold a different number of values on each trial. The harness computes each
trial's size from the trusted context with `prediction_sizes` (1 for `bernoulli`, `poisson`,
and `negative_binomial`; the option set's size for `categorical_varying`; legal-action count for
`sequential_action`) and checks that every reply carries exactly that many values.
`check_prediction` must accept its own flat output (including 1-D JAX arrays), which is how the
harness re-checks worker replies. Every built-in family's `log_prob` dispatches cleanly to JAX
when given JAX arrays or tracers so `jax_mle` and `numpyro_nuts` get exact automatic
differentiation, while keeping core imports free of JAX when the optional `jax` extra is not
installed. A family a task brings is named `module:attribute`; `tests/stub_family.py` exercises
custom variable-size families.

Registered families (step 3), each covered by simulate-and-refit recovery tests:
- `bernoulli`: binary response `y in {0, 1}`, prediction is `P(y = 1)` in `[0, 1]`.
- `categorical_varying`: variable-length option set per trial (reads `context["option_sizes"]`,
  `context["option_sets"]`, or `context["option_set"]`), prediction is one probability vector per
  trial (sequence of 1-D arrays or flat concatenation, non-negative, finite, summing to 1 within
  `1e-5`), `y` is the chosen option's 0-based index.
- `poisson`: non-negative integer counts `y >= 0`, prediction is positive rate `lambda > 0`.
- `negative_binomial`: overdispersed non-negative integer counts `y >= 0`, prediction is positive
  mean `mu > 0`, with nuisance parameter `dispersion` (`r > 0`, variance `mu + mu**2 / r`, bounded
  in `(1e-3, 100.0)`), sampled via Gamma-Poisson mixture.
- `sequential_action`: variable number of legal actions per step (reads `context["n_legal"]`,
  `context["legal_sizes"]`, or `context["option_sizes"]`), prediction is one probability vector
  per step over legal actions, with optional fixed uniform `lapse` in `[0, 1)` (default `0.0`).

Families with nuisance parameters declare their names in `nuisance_params` and their bounds in
`nuisance_param_bounds`. `PredictiveContract.validate` rejects any model whose `PARAMS` collides
with `family.nuisance_params`. Fitters optimize or sample `model.all_param_bounds` (model params
plus family nuisance params), while `PredictiveModel.predict` passes only the model's own
`PARAMS` to `module.predict` and forwards `nuisance(family, params)` to `family.log_prob` and
`family.sample`. Worker phase-1 reply validation in `worker.py` checks that returned parameter
names match `(*model_file.param_names, *family.nuisance_params)` with no collisions (rejecting
forged, extra, or missing names), and both `worker.py` and `loop.py` forward
`nuisance(family, params)` to `family.log_prob` on visible, hidden, and lockbox splits.

## Contract (decision 2: a plug-in per run)

```python
class Contract(Protocol):
    name: str
    model_filename: str               # what the agent writes in its workspace
    fitters: tuple[str, ...]          # the Fitters that can fit this contract's models
    def prompt_fragment(self, family: ResponseFamily) -> str: ...  # explains the contract to agents
    def declared_params(self, tree: ast.Module, filename: str) -> tuple[str, ...]: ...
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
  - The admission gate runs the same checks, so a model that passes `check_model` can still be
    rejected only for what `check_model` cannot see: an untrusted fit on held-out data, a
    duplicate, exceeding `model_timeout_s`, or any failure while predicting held-out trials.
- **`fitters`** is checked against the run config at load time, so a run cannot pair a PyMC
  contract with an MLE fitter.

The run config names one contract per run (`contract: predictive`). Different runs, even on one
task, can use different contracts; their zoos are not comparable across runs except through
held-out log-lik on the same split.

How the three contracts map onto this:

| | `predictive` (default, step 1) | `pymc_full` (*planned*) | `sequential_step` (*planned*) |
|---|---|---|---|
| Model file defines | `PARAMS = {name: (low, high)}` as a dict literal (the harness reads the names without running the file), `predict(params, context)`, docstring | `build_model(data) -> pm.Model` with an observed `y`, priors, docstring | `PARAM_NAMES/BOUNDS/INITIAL_PARAMS`, `step_prob(step, values, params, tables)` and optional hooks |
| Who owns the likelihood | the harness: `family.log_prob(y, predict(...))` | the agent, for fitting on visible rows; held-out scoring is the harness's | the harness: lapse mixture over legal actions, latent filter |
| `validate` checks | bounds finite, `predict` returns a valid prediction at the bound midpoint and at random draws | a data contract: the observed RV is exactly `y`, no `Potential` on responses, finite logp | normalized step probabilities, `checkify` (no NaN or out-of-range index), finite gradient |
| Context | the task's `context`; held-out trials step by step | the task's `context`, bound as `pm.Data`; held-out trials step by step | the task's precompiled `History`, built per step for held-out games |
| Family | any | the task's family, used only to score held-out predictions | `sequential_action` |
| Fitters | `mle`, `jax_mle`, `numpyro_nuts` (steps 1 & 3) | `nuts`: `fit` builds the model on the visible rows and samples; `predict` swaps in the held-out context with `pm.set_data` and returns posterior-mean predictive probabilities of each response | `jax_mle` |

`pymc_full` keeps the invariant even though the agent writes the likelihood: the agent's model is
built and sampled on visible rows only in the worker, and only its posterior predictive
probabilities for held-out contexts come back. The harness scores them. PSIS-LOO on visible rows
remains available as a diagnostic, not as the ranking score.

**`sequential_step` under causal reveal.** Think-aloud scores a whole history at once: a latent
filter runs over a game's steps, and step t's probability conditions on the actions before t.
Held out, that history must arrive step by step: the task precompiles each step's `History`
from earlier steps only, the worker predicts step t's legal-action probabilities, and only then
does the harness send step t + 1 with step t's action in its history. The filter state may
live in the worker between steps, because it holds only responses already revealed. A
precompiled `History` covering a whole held-out game must never be sent at once. Visible games
can still be fitted in one batch with `jax_mle`, as now.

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
- `mle` (step 1, extended in step 3): scipy L-BFGS-B from `n_starts` uniform starts within
  `all_param_bounds` (model parameters plus family nuisance parameters), using finite-difference
  gradients. A non-finite objective at a point counts as +1e10. The best start must report
  convergence.
- `jax_mle` (step 3, requires optional `jax` extra): scipy L-BFGS-B with exact automatic
  differentiation via `jax.jit(jax.value_and_grad(...))` under scoped `jax.enable_x64()` from
  `n_starts` uniform starts within `all_param_bounds`. Non-finite values or gradients return
  `+1e10` with zero gradient so line search backtracks cleanly.
- `numpyro_nuts` (step 3, requires optional `jax` extra): NumPyro NUTS (`chain_method="vectorized"`,
  scoped `jax.enable_x64()`) with `Uniform(lo, hi)` priors over `all_param_bounds`. Enforces the
  `auto-psych` convergence gate (`r_hat <= 1.05`, rank-normalized `bulk ESS >= 100`,
  `divergences <= 0.1%`), with one automatic near-miss refit at `target_accept_prob = 0.95`
  (near-miss: `r_hat <= 1.2`, `bulk ESS >= 20`, `divergences <= 2%`, derived seed). Posterior
  draws are cached on the fitter instance during `fit()` so `predict()` returns the
  posterior-mean predictive distribution (flat canonical array), falling back to point evaluation
  when called with explicit point parameters and no cached draws. `Fit.params` reports posterior
  means.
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

class CliAgentBackend(AgentBackend, Protocol):     # step 2 (runtime/cli_agents.py)
    def argv(self, call: AgentCall) -> list[str]: ...
    def parse_output(self, stdout: str, stderr: str, returncode: int) -> AgentOutcome: ...
```

- `run` is all the engine sees. `StubAgentBackend` copies a predetermined file (keyed
  by `call_id`) into the workspace, or writes nothing when none is configured.
- The CLI backends (`runtime/cli_agents.py`) share one `CliAgentBackend.run`: start the
  process group (`start_new_session=True`), wrap in the OS sandbox (`runtime/sandbox.py`),
  stream stdout to `<call_dir>/agent.jsonl`, enforce the timeout with `os.killpg(..., SIGKILL)`
  (preserving partial `TokenUsage` streamed before timeout), clean up the agent's private home,
  and call `parse_output`.
- **Limits are read from structured fields (`runtime/limits.py`).** For example, Claude's result
  event carries `is_error: true` with `api_error: "usage_limit_reached"`, and its `subtype`
  still reads `"success"` (and newer CLIs emit `rate_limit_event`). Codex, `agy`, and OpenCode
  emit structured `error` / `turn.failed` events with HTTP status codes (`429`/`529`) or error
  codes (`rate_limit_exceeded`, `RESOURCE_EXHAUSTED`, `insufficient_quota`). Ordinary assistant
  prose discussing limits is never misclassified. `run_with_limit_retries` optionally waits out
  waitable limits up to a configurable `max_limit_wait_s`.
- Registered CLI backends, each accepting `model`:
  - `claude_code` (`claude -p --output-format stream-json --verbose --dangerously-skip-permissions --setting-sources project,local --strict-mcp-config --no-session-persistence ...`);
  - `codex` (`codex exec --json --sandbox danger-full-access --skip-git-repo-check ... -`);
  - `agy` (`agy -p --output-format stream-json --dangerously-skip-permissions --disable-slash-commands ...`);
  - `opencode` (`opencode run --format json ...`).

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
budget_usd: null            # optional USD ceiling across agent calls; raises InfrastructureError when reached
sandbox: true               # run model workers and CLI agents inside the OS sandbox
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
                            data_hash, code_commit, split sizes, harness version, spend summary
  split.json                group -> visible | hidden | lockbox (never in a workspace)
  token_usage.jsonl         one versioned record per agent call (tokens, reported/estimated USD, price_unknown)
  ledger.jsonl              one line per seed or candidate attempt: admitted or rejected
  zoo/<entry_id>/           model.py, fit.json, origin.json  (seed__<name>, round_002__slot_1)
  seeding/                  <seed>.evaluating.json while a seed is evaluated (attempt count)
  seeding_complete.json
  rounds/round_002/
    slot_1/prompt.md        the full prompt of this agent call
    slot_1/agent.json       AgentOutcome (boundary: the agent is not rerun)
    slot_1/evaluating.json  written before the gates run, with the attempt count
    slot_1/evaluation.json  gate outcome
    slot_1/workspace/       the agent's directory: model.py, data/visible.jsonl,
                            data/visible_model_data.pkl, zoo/<entry_id>.py, TASK.md,
                            workspace.json (plug-in names only, no paths outside)
    slot_1/repair/...       the same four for the repair call
    round_complete.json     admitted, rejected, ranking with clustered SEs (the round is
                            immutable from here)
  final/selection.json      the model chosen on the hidden split, written before the lockbox
  final/lockbox/            one record per zoo entry as it is scored, and a marker with
                            the attempt count while its job runs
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
  - A slot with `evaluating.json` but no finished `evaluation.json` stopped mid-evaluation:
    a Ctrl-C, a Slurm preemption (common on `sc-loprio`), a job time limit, or a model that
    killed the harness (it can find the harness's pid with `ps`). The marker counts attempts.
    The first unfinished attempt is re-run on resume; after a second, the candidate is rejected
    ("the model's evaluation did not finish") without being run again, and stays rejected on
    later resumes. So an interruption never costs a good candidate. The count is in
    `evaluation.json` and the ledger (`attempts`); the marker is removed once
    `evaluation.json` is written. An `InfrastructureError` clears the marker.
  - This bounds a harness-killing model, not the run. Each such candidate costs two killed
    runs, and so does each repair that keeps its code, and again at the lockbox (below). A
    model that stops the harness with `SIGSTOP` hangs the run with nothing to resume. A model
    can also leave an orphan (double fork, `setsid`) that later stops or alters another
    job's worker, and that job's candidate is blamed. Only the step-2 sandbox, whose PID
    namespace hides the harness and other jobs from model code, isolates jobs from the
    harness and from each other.
  - Seeds carry the same marker, in `seeding/`, while each is evaluated. A seed that twice
    fails to finish raises `InfrastructureError`: seeds are trusted, so the task, the seed or
    the machine is at fault, not the model.
  - The zoo and ledger are append-only except for an unfinished round's entries.
- **Lockbox.** It is scored only when `final/lockbox.json` is absent. Selection is written
  first and never reads lockbox scores. Each entry is scored at the parameters it was ranked
  with (fit on the visible split), so the lockbox tests exactly the model that was selected.
  The lockbox data never reach disk.
  - Each entry's result goes to `final/lockbox/<entry_id>.json` as soon as it is known, and
    a marker with the attempt count (`<entry_id>.scoring.json`) exists while its job runs. A
    resumed run reuses saved results and re-runs a job that stopped once; after two unfinished
    jobs, the entry is recorded as "lockbox unscored (model failure)" and the run finishes.
  - Scoring at stored point parameters works for `mle`. It will not carry over to NUTS or
    `pymc_full`, whose fit is a posterior: those need a seeded refit in the lockbox job or
    stored posterior draws.
- **Code provenance and strict resume (`runtime/provenance.py`).** `run.json` records
  `code_commit`: the git HEAD SHA (plus `-dirty-<12-hex-hash>` hashing tracked diffs and
  untracked file contents when the working tree is modified, or `pkg-<version>` outside git).
  Resuming refuses if `code_commit`, `config_hash`, or `data_hash` changed.
- **Spend and budget tracking (`runtime/spend.py`).** Every agent call appends a versioned
  record to `token_usage.jsonl` and updates `run.json["spend"]`. When a CLI reports `cost_usd`
  that value is used; otherwise cost is estimated from `MODEL_PRICES`, explicitly marking
  unknown models with `price_unknown: true` and `cost_usd: null` rather than silently logging
  `$0`. When `budget_usd` is configured, `SpendTracker.check_budget` raises `InfrastructureError`
  before launching a new agent call once cumulative spend reaches the ceiling.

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
| Model failure | anything that goes wrong in the model worker after its handshake: an exception (including `ContractViolation`, `KeyboardInterrupt`, errors inside numpy called from the model), a model file the harness cannot take (a directory, FIFO, symbolic link, unreadable or larger than 1 MiB file, one too deep to parse, not UTF-8, or `PARAMS` that is not a dict literal), the worker dying (exit, signal, out of memory), not delivering a whole reply within `model_timeout_s` (a reply that stalls midway included), a reply announced as larger than the cap, a phase-1 reply that is not JSON of the exact shape (parameter names other than the declared model and family nuisance ones, numbers that are not finite floats, the wrong number of visible values, or nesting too deep to parse), a reported `error` (which the model could forge), any phase-2 failure, an evaluation a stopped run left unfinished; also invalid held-out predictions, an untrusted fit, a duplicate, no file written, agent timeout | the candidate is rejected with a generic reason |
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

**Model files are read once, by `modelfile.py`.** The harness never trusts what sits at a
workspace's model path. It `lstat`s it and accepts only a regular file (not a symbolic link)
of at most 1 MiB, opens it with `O_NOFOLLOW | O_NONBLOCK`, reads the bytes once, and parses
them for the docstring and the declared parameter names. Any problem is the model's failure.
The same bytes go to the worker, into the zoo entry and into a repair workspace, so what was
evaluated is what is stored. Before this, a 2 MB deep expression (`RecursionError`), a
directory, a mode-000 file, a FIFO or a link to `/dev/zero` crashed or hung every resume.

**Limits.** Candidates get `model_timeout_s` of wall-clock time after the handshake (default 600),
both phases together; the deadline bounds the reads themselves. Seeds are never time-limited,
since their time is the baseline. On timeout, and whenever the harness finishes with a worker,
it kills the worker's process group; if the harness itself is killed, the worker's watchdog
kills the group. That stops honest models and their ordinary subprocesses, **not a hostile
model**: a double fork plus `setsid` puts a process in a new group that `killpg` never reaches
(a review left such an orphan running under PID 1), and model code can patch `os.killpg` in
the worker so the watchdog does nothing. Only the step-2 sandbox's PID namespace guarantees
that everything a model started dies with its worker.

**OS sandboxing and network isolation (`runtime/sandbox.py`, `runtime/no_network.py`).**
Model workers and CLI agents run inside the host OS's sandbox whenever `sandbox: true` (the
default), with environments scrubbed through strict allowlists (`worker_environment` strips all
API keys, Prolific/Firebase tokens, and `SLURM_*`; `agent_environment` passes only the selected
backend's own credentials):

- **Linux (`bwrap` / bubblewrap):** model workers run with `--unshare-user --unshare-pid
  --unshare-net --die-with-parent`, read-only system/Python/package mounts, and only their
  ephemeral temp dir writable (also mounted at `/tmp`). Any existing `blocked_paths` under a
  mounted ancestor are masked after `--ro-bind` mounts (`--tmpfs` for blocked directories,
  `--ro-bind /dev/null` for blocked files; non-existent blocked paths are skipped because
  `bwrap` requires an existing mount point). Agents run with `--unshare-user --unshare-pid
  --die-with-parent`, read-only shared mounts, `--tmpfs`/`/dev/null` masks over `blocked_paths`,
  writable workspace bound after masks (so workspaces nested under a masked `run_dir` remain
  accessible), private `.home` and `scratch` at `/tmp`, and shared network so the CLI reaches
  its LLM API; when `network=False`, `runtime/no_network.py` wraps the agent's shell (`SHELL` /
  `CLAUDE_CODE_SHELL`) with an x86-64 Linux seccomp-BPF filter denying
  `socket(AF_INET|AF_INET6)` with `EACCES`.
- **macOS (`/usr/bin/sandbox-exec` Seatbelt):** model workers get `(deny network*)`,
  `(deny file-write*)` outside their ephemeral temp dir, and `(deny file-read*)` on blocked
  paths (task directory and `run_dir`). Agents get `(deny file-write*)` outside their workspace,
  private `scratch`, private `.home`, and backend state dirs, and `(deny file-read*)` on blocked
  paths (with explicit re-allows for their workspace when nested under `run_dir`).
  **Platform difference:** macOS Seatbelt covers filesystem and network isolation, whereas Linux
  `bwrap` additionally provides PID namespaces (hiding the harness and sibling jobs and
  guaranteeing that double-forked orphans die with the sandbox). On macOS, process-group
  cleanup (`os.killpg` + liveness watchdog) stops honest models and ordinary subprocesses.
- `check_sandbox()` runs a live probe verifying read, outside-write, and network denial on the
  current host. `tests/models/reads_data_by_path.py` is now blocked by the real OS sandbox and
  `test_model_code_cannot_read_held_out_data_from_disk` passes without `xfail`.
- The worker's result protocol already separates model failures from infrastructure failures, so
  the attribution table above stays the same.
- The **critic** stage (planned) slots in before the proposers, and its output enters the
  prompt like the zoo summary does.

## RefBank, sketched

RefBank's iterated reference games become one Task per modeled response; both share a loader.

- **`refbank_listener`**, which predicts choices:
  - `group_column = "game_id"`.
  - Each trial row has `game_id, rep_num, trial_num, option_set` (a list of image ids whose
    length varies), `target` and `choice_id`.
  - The free-text messages are joined in as a per-trial `messages` column of speaker text.
  - `order_column` is the trial's position in its game (from `rep_num` and `trial_num`).
  - `context(rows, history)` gives, per trial, the option set, the messages, `rep_num`, and the
    game's earlier trials from `history` (target, messages, choice). Earlier trials are allowed
    because games are never split. Held-out games are revealed one trial position at a time
    across all games (`reveal_steps`), so a model never sees a held-out choice before it has
    predicted it; that takes about as many round trips as the longest game has trials.
  - The response is the index of `choice_id` in `option_set`.
  - The family is `categorical_varying`: `prediction_sizes` is each trial's option-set size.
  - Models are `predictive`: `predict` returns one probability vector per trial, and text-based
    models can compute features from `context["messages"]`.
- **`refbank_message_length`** predicts counts:
  - It uses the same groups, order and context, without the current trial's message or the
    listener's choice on it.
  - The family is `poisson` or `negative_binomial`, whose dispersion is the first nuisance
    parameter.

Their loaders read the Redivis export. The token and the CC-BY-NC licence stay with the user.
The loader accepts either table name, `choices` or `selections`.
