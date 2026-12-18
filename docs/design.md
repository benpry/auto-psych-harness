# auto-psych-harness: design

The harness runs the inner loop of agent-driven cognitive modeling on a fixed dataset. Coding
agents propose models as Python files; the harness validates, fits and scores each one on
held-out data, admits or rejects it through gates, ranks the zoo, and repeats for a set number
of rounds. At the end it scores a lockbox once.

Five plug-ins vary between runs: the `Task` (a file), the `Contract`, the `ResponseFamily`
(named by the task), the `Fitter` and the `AgentBackend` (named in the run config). Everything
else (split, gates, ledger, zoo, ranking, resume, lockbox) is harness code, the same for every
run. Sections marked *planned* are designs only. The history behind these rules is in
`LOG.md`; the sandbox is described in [`docs/sandbox.md`](sandbox.md).

## The invariant

When model code predicts a held-out trial, it has seen exactly the visible data (responses
included) and the contexts of held-out trials at the same or an earlier step, which the task
built from the responses of earlier steps of their own groups. Never the response of that
trial, of a trial at the same step or a later one, and nothing the model wrote earlier that
depended on them. A second rule follows: **no text made by model code that has seen a held-out
context reaches an agent.** Every protocol below keeps both, and every new contract and fitter
must.

```python
@dataclass(frozen=True)
class ModelData:          # one split, as models and fitters see it
    context: Any          # Task.context(rows, history): whatever the task's models read
    y: np.ndarray         # the response column, one entry per trial
    groups: np.ndarray    # the grouping unit of each trial, as strings
```

### The model worker (`worker.py`)

The harness process loads no model code. It holds the data, builds every context from the task,
and scores. For each evaluation it spawns a fresh interpreter (`python -m
auto_psych_harness.worker`), wrapped in the OS sandbox, which shares no memory or process with
the harness or other jobs.

- **Handshake.** Before any model code is imported, the worker starts its own process group,
  starts a watchdog that kills the group when the harness's liveness pipe closes, unpickles the
  job, builds the contract, family and fitter, and sends `ready`. Start and handshake must
  finish within `START_TIMEOUT_S` (120 s). A failure before `ready` is the harness's
  (`InfrastructureError`); anything after it is the model's.
- **Phase 1 (visible).** The worker gets the model file's bytes (in a fresh temp dir that is
  its working directory), the plug-in names and the visible `ModelData`. It validates, fits
  (or takes given draws) and predicts the visible rows once per draw. It replies with two
  frames: first a compact JSON metadata frame of exact shape (`params`: the names the file's
  `PARAMS` literal declares plus the family's nuisance parameters, finite floats; `draws`: S
  finite values of each; `converged`; `note`; plus `visible_specs` for `torch_distribution`),
  immediately followed (on `status == "ok"`) by a raw little-endian `float64` binary tensor
  frame (`8 · S · Σ prediction_sizes` bytes for `predictive`, or exact `8 · total_floats`
  matching `visible_specs` for `torch_distribution`). Phase 1 is the only phase whose text may
  reach agents.
- **Phase 2 (held out, step by step).** Then the harness reveals the hidden (or lockbox) split
  in the causal order of `task.reveal_steps`. Step t holds every held-out group's trials at its
  t-th position by `order_column` (tied trials share a step; no order column means one step).
  The harness sends step t's contexts and reads back step t's reply before sending step t + 1,
  whose contexts may hold step t's responses:
  - For `predictive`: exactly 1 + 8 · S · Σ`prediction_sizes` bytes (a success byte `0x01`,
    then S rows of little-endian `float64` predictions).
  - For `torch_distribution`: `0x01` + 4-byte big-endian uint32 JSON spec length + UTF-8 JSON
    spec tree + contiguous little-endian `float64` parameter buffer (or `0x00` on failure).
    The harness checks that the reply carries exactly one spec per draw, then validates the
    exact-class allowlist, shapes (from the wire shapes, before constructing anything),
    `min_scale`, and the run's discreteness before sending step t + 1.
  Round trips equal the most trials any group has. Any failure, wrong size, allowlist or
  `min_scale` violation, or timeout rejects the candidate with one fixed reason ("the model
  failed while predicting held-out trials"). A `torch_distribution` reply over a size cap (the
  byte cap or `max_dist_elements`) adds only that it was the size cap and the run's budget per
  trial at the visible split's size (`held_out_size_cap_reason`): never a held-out split's size,
  nor the size of what the model sent, which model code could use to encode held-out contexts.
  A reply whose spec JSON overflows its cap is malformed, not over the budget, and gets the
  fixed reason.
- Replies are read from the raw pipe against a deadline with a size cap (phase-1 JSON: 256 KiB
  plus 40 bytes per parameter number, plus 64 KiB/draw for distribution specs; phase-1 and
  phase-2 binary frames capped per contract), and never unpickled: the model controls the worker.
- The harness computes the in-sample log-likelihood from the visible predictions (or
  reconstructed distributions) and scores held-out predictions itself, so a model can forge
  neither. It cannot check `converged`, which the model can forge (the fitter runs beside model
  code); a forged flag admits a fit that did not converge but cannot raise its score.

**What agents learn from held-out data:** each zoo entry's summed hidden log-likelihood, its
gap to the best and the gap's clustered SE (and so which entry is the incumbent the critic
examines); whether a candidate was admitted; the fixed
rejection reasons that depend on held-out scores ("the held-out log-likelihood is not finite",
"a held-out log-probability is above 0", the phase-2 reason); and the id a duplicate
duplicates. Lockbox scores reach no agent.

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
    def load_data(self) -> pd.DataFrame: ...                # one row per trial
    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> Any: ...
    def description(self) -> str: ...                       # markdown: the task as participants saw it
    def seed_models(self, contract: str) -> dict[str, Path]: ...
    def simulate(self, model, params, rng) -> pd.DataFrame: ...
```

- **The split** is always by `group_column`, never by trial, and configured by `split.strategy`
  (`split.assign_splits`). Every strategy enforces group integrity (any column it reads must exist,
  have no missing values, and be constant within each group) and requires all three splits to be
  non-empty, failing with `TaskError` when the run opens before writing `run.json` or `split.json`:
  - `hash` (the default): each group's split is a domain-labeled hash of its id with `seed` (and
    `lockbox_seed` for the lockbox), so adding groups never moves an existing one and replicate
    runs that differ only in `seed` share one lockbox. Fractions (default 60/20/20) are met on
    average. Optional `stratify_by` names a column that must be constant within every group;
    each group is still assigned by its own hashes, so the fractions hold within every stratum on
    average, not exactly, and appending groups never moves an existing one. Exact per-stratum
    quotas were tried and dropped: they moved existing groups, the lockbox included, whenever a
    stratum grew, and over-allocated tiny strata. So `stratify_by` checks the column but does not
    change any group's split; a stratum that needs guaranteed representation in every split needs
    the `column` or `values` strategy.
  - `column`: reads each group's split directly from `split.column` (`visible`, `hidden` or
    `lockbox`).
  - `values`: maps values of `split.by` (as strings) via `lockbox_values`, `hidden_values` and
    optional `visible_values`; when `visible_values` is omitted, all remaining values go to
    `visible`, and when specified, any unassigned value raises `TaskError` (no silently dropped
    rows). Every listed value must occur in the data, compared as strings (so YAML `1` does not
    match data `1.0`), else `TaskError`: a typo must not send the groups it meant to hold out
    to `visible`.
- **Optional post-split visible hook (`prepare_visible(visible_rows: pd.DataFrame) -> None`).**
  Right after splitting and before `reveal_steps` and `model_data` build any context, `Run._open()`
  calls `task.prepare_visible(rows["visible"].copy())` if defined. Tasks that compute
  population-level context features (such as RefBank speaker's Leave-One-Game-Out means) use this
  hook so those features come strictly from the visible split without leaking hidden or lockbox
  data and without duplicating split logic in the task.
- **`context(rows, history)`** gives models everything they may read about `rows`, which come
  without the response and `response_derived_columns`. `history` holds rows with responses; a
  trial's context may use the earlier trials of its own group. The visible split's context is
  built once (rows and history are all visible trials); a held-out split's once per step, with
  exactly the earlier steps as history, and never all at once. Contexts may be any picklable
  object, including instances of classes the task defines.
- **Responses are validated when the run opens, before any agent runs.** Each split's
  responses must be valid for their family and context (`ResponseFamily.valid_responses`, with
  the sizes the scorer uses). Otherwise the run raises `TaskError` with the count, the family
  and examples (group and value). A task that wants such rows gone (RefBank's `timed_out`
  choices) filters them in `load_data`, so the data hash covers what is modeled.
- **Task code and task data.** `load_task` loads the task file under a module name of its own
  (`apharness_task_<hash of path>`) and appends its directory to `sys.path`, so modules beside
  it (a family named `module:attr`, helpers) import by name. Model workers and agents never see
  the task directory. They get a copy of its code, made once per run into a temp dir
  (`copy_task_code`): the task file, the family's module if it sits beside it, and the modules
  beside it that these import with `import` statements, transitively (found with `ast`;
  `importlib` imports are not followed). Nothing else is copied: no packages or other
  subdirectories, no data. A module the task needs but that was not copied fails loudly: the
  worker cannot load the task code before its handshake (`InfrastructureError`), and
  `check-model` raises an `ImportError`. Workers read that copy
  (read-only) and put it on `sys.path`; workspaces get it as `task_code/`. Both unpickle
  contexts with `task.load_pickle`, which loads the task file under its module name when the
  data name a class from it. **Anything copied as task code is visible to agents**, so task code
  must not encode the data or the true model (the toy's generator lives in `data_gen/`), and
  must not read data when imported. The task directory must not hold the venv: it is blocked.
- **`BaseTask` and `TabularTask` (`task.py`).** Most tasks do not need to implement the full
  `Task` protocol from scratch:
  - `BaseTask` implements lazy `description()` (reads `description_path`), `seed_models(contract)`
    (scans `seeds_dir / contract / "*.py"`), lazy `lenses` (reads optional `lenses_path` bullets),
    and default `simulate()` raising `NotImplementedError`. Subclasses supply metadata,
    `load_data()`, and `context(rows, history)`.
  - `TabularTask(BaseTask)` loads `.csv`, `.parquet`, or `.jsonl`/`.ndjson` files lazily in
    `load_data()` (with optional `filter_fn` and `drop_na`) and builds a dict `context` of
    `feature_columns` (or all columns except `group_column`, `response_column`,
    `response_derived_columns`, and `order_column` by default) as NumPy arrays (numeric/bool) or
    lists.
- `simulate` draws a synthetic dataset with the real design (toy data now; recovery studies
  later). Why a protocol and not a config: what a model reads differs per task, so `context` has
  to be code.

## ResponseFamily

```python
class ResponseFamily(Protocol):
    name: str
    nuisance_params: tuple[str, ...]                            # fitted alongside the model's own
    nuisance_param_bounds: Mapping[str, tuple[float, float]]
    prediction_description: str                                 # what a prediction is, for the prompt
    is_discrete: bool | None                                    # True: discrete; False: continuous; None: undeclared (torch_distribution: the run config fixes it)
    def prediction_sizes(self, context: Any, n: int) -> np.ndarray: ...   # numbers per trial
    def check_prediction(self, prediction: Any, sizes: np.ndarray) -> np.ndarray: ...
        # the flat canonical form (sizes.sum() floats); raises ContractViolation
    def valid_responses(self, y: np.ndarray, sizes: np.ndarray) -> np.ndarray: ...  # bool per trial
    def log_prob(self, y, prediction, sizes, nuisance) -> np.ndarray: ...  # pointwise (NumPy or JAX)
    def sample(self, prediction, sizes, rng, nuisance=None) -> np.ndarray: ...
```

Under the `predictive` contract the agent writes the prediction and the family owns the
likelihood, so a model cannot hack its likelihood. Sizes come from the trusted context, and
every reply must carry exactly that many values; `check_prediction` must accept its own flat
output (1-D JAX arrays included). `log_prob` dispatches to JAX on JAX values, for `jax_mle` and
`numpyro_nuts`, while core imports stay free of JAX. A task's own family is named
`module:attribute` (`tests/stub_family.py`, `tests/tasks/local_code/local_family.py`).

| Family | Response | Prediction per trial |
|---|---|---|
| `bernoulli` | 0 or 1 | P(y = 1) in [0, 1] |
| `categorical_varying` | 0-based index into the option set (`option_sizes`, `option_sets` or `option_set` in the context) | a probability vector over the options |
| `poisson` | count ≥ 0 | rate λ > 0 |
| `negative_binomial` | count ≥ 0 | mean μ > 0; nuisance `dispersion` r in (1e-3, 100), variance μ + μ²/r |
| `sequential_action` | 0-based index among legal actions (`n_legal`, `legal_sizes` or `option_sizes`) | a probability vector; optional fixed uniform `lapse` |
| `sequential_step` | a pair `(index, n_lapse)`: the action's index among the step's candidates (`n_options` in the context; the size for an action outside them) and how many actions the lapse spreads over for it | each candidate's probability, summing to 1 or to 0; scored `log((1 - lapse) p + lapse / n_lapse)`, lapse 0.01 (used with the `sequential_step` contract) |
| `torch_distribution` | scalar or vector/tensor (e.g. embeddings); optional `event_shape`, `is_discrete` (a declaration the run must agree with), `min_scale` (can only tighten the contract's) | an allowlisted `torch.distributions.Distribution` (used with the `torch_distribution` contract) |

Nuisance parameters are fitted with the model's own (`all_param_bounds`); a model whose
`PARAMS` collides with them is rejected. `predict` gets only the model's own parameters, and
`log_prob` and `sample` get `nuisance(family, params)`.

**The held-out score** of a trial is its log posterior predictive over the fitter's S draws,
`log mean_s p(y | θ_s)` (`families.log_posterior_predictive`, which also checks each draw's
prediction). Each draw's nuisance values enter its own term, so count families are scored as
mixtures, never at an averaged prediction. With one draw (MLE) it is `log p(y | θ̂)`. The same
function scores visible (in-sample), hidden and lockbox trials.

## Contract

```python
class Contract(Protocol):
    name: str
    model_filename: str               # what the agent writes in its workspace
    fitters: tuple[str, ...]          # the Fitters that can fit this contract's models
    def prompt_fragment(self, family) -> str: ...
    def declared_params(self, tree: ast.Module, filename: str) -> tuple[str, ...]: ...
    def validate(self, path: Path, data: ModelData, family) -> LoadedModel: ...
    def check_model(self, path: Path, data: ModelData, family, fitter) -> str: ...
```

- `validate` runs in the worker. It raises `ContractViolation` with a reason the repair agent
  can act on; an exception raised in the model's own code is a model failure too.
- `check_model` is validation plus a fit on the visible data, reported as parameters (flagging
  those at a bound) and in-sample log-likelihood. Agents run `auto-psych-harness check-model
  --workspace .`; it reads the model file as the gate does and unpickles the visible data with
  the workspace's `task_code/` (`cli.visible_model_data`, which agents can call too), so it
  needs nothing outside the workspace. A model that passes can still be rejected only for what
  it cannot see: an untrusted held-out fit, a duplicate, the time limit, or a phase-2 failure.
- `fitters` and contract/fitter options are validated eagerly when the run config loads:
  `contract` may be a string (`predictive`) or a mapping (`{name: predictive, ...options}`),
  checked via `get_contract(name, **options)` and `get_fitter(name, **options)` (whose constructors
  validate option types and bounds). `contract_options` are forwarded to every worker job
  (`FitJob.contract_options`) and written into `workspace.json` so `check-model` reconstructs the
  same contract.

The `predictive` contract's model file has a docstring (the hypothesis), `PARAMS = {name: (low,
high)}` as a dict literal (the harness reads the names without running the file) and
`predict(params, context)`; `validate` checks finite bounds and a valid prediction at the
bounds' midpoint and at random draws. The harness owns the likelihood (`family.log_prob`).

The `torch_distribution` contract (optional `torch` extra; fitted by `torch_mle`) lets a model
file return a `torch.distributions.Distribution` from `predict(params, context)` where `params`
maps each name in `PARAMS` to a scalar `float64` PyTorch tensor. Its options, all recorded in
`run.json`: `is_discrete` (required) fixes the run's discreteness, so every model returns a pmf
or every model a density and the two never rank in one zoo; a continuous run also needs
`min_scale: float > 0` or an explicit `allow_unbounded_density: true`; `max_dist_elements`
(a positive integer, default 2^22) caps the broadcast size of one reply (below). A task family
that declares the opposite `is_discrete` is a `TaskError` when the run opens, before `run.json`
is written. The agent prompt states the run's discreteness and its `min_scale`, and the loop
appends a size budget (`size_budget`): the `float64` parameter values and broadcast elements one
trial's distribution may use, the byte cap and `max_dist_elements` spread over the visible
trials (`budget_per_trial`), with both totals. It is computed from the visible split and the
contract options only, so it suffices on held-out trials only if each held-out split is no
bigger than the visible one (a phase-2 job caps a whole split at `max_dist_elements`); stating a
held-out budget would disclose the split's size.

Only exact allowlisted classes (`type(dist) is cls`, never `isinstance`, so custom subclasses
cannot forge `.log_prob()`) are accepted: `Normal`, `Categorical`, `Poisson`, `NegativeBinomial`,
and recursive compositions up to depth 8 (`Independent`, `MixtureSameFamily` with exact
`Categorical` mixture); any other class fails closed. The list was trimmed on 2026-12-10: `Gamma`,
`Beta`, `Dirichlet` (concentration below 1) and `LogNormal` (large sigma) have unbounded density
however `min_scale` bounds their scale (each scored about +23 nats per trial at y = 1e-12), and
the other classes (`MultivariateNormal`, `LowRankMultivariateNormal`, `StudentT`, `Laplace`,
`Cauchy`, `Exponential`, `Uniform`, `Bernoulli`, `Geometric`) were unused. Add a class back only
when a task needs it and it has a density bound under `min_scale`.

Distributions cross the worker boundary as a compact JSON schema tree (nesting depth ≤ 8, tensor
rank ≤ 8) plus one contiguous little-endian `float64` buffer (zero pickle). Before constructing
anything, the harness computes every spec's batch and event shapes from its tensor shapes as
PyTorch would broadcast them, rejects any mismatch with the expected shapes, and caps the
broadcast size of one reply's distributions at the contract's `max_dist_elements` (default
`MAX_DIST_ELEMENTS`, 2^22; phase 2 caps all its steps together, since it keeps them until
scoring), so a small payload cannot exhaust harness memory. `validate`, `check_model` and both
worker phases apply the same cap, and `validate`, `check_model` and phase 1 also apply the byte
cap (`dist_binary_cap`, below) at the visible size. `check_model`, like phase 1, predicts at all
of the fitter's S draws and caps them together; `validate` caps one draw, which is looser for
S > 1 and so never refuses what the worker would accept (`torch_mle`, this contract's only
fitter, has S = 1). A reply over either cap raises
`SizeCapExceeded`, whose reason reaches agents and the repair prompt: "its distributions exceed
the run's size cap: they hold 8,392,704 float64 parameter values (4,098 per trial, over 2,048
trials), but the cap is 8,388,608 (4,096 per trial)", the model's size and the cap per trial and
in all (per trial and draw for S > 1). The harness then reconstructs genuine PyTorch distributions with
`validate_args=True`, enforces `min_scale` on every `Normal` scale (the larger of the contract's
and the family's), enforces the run's `is_discrete`, and evaluates `dist.log_prob(y)` itself.
`validate` and `check_model` round-trip through the same `validate_args=True` wire
serializer/reconstructor and verify finite `log_prob` and finite autograd gradients at the
midpoint and random draws.

*Sizing `max_dist_elements`.* No allowlisted distribution with batch shape `(n,)` and event
shape `E` spans fewer than `n × prod(E)` elements, and a reply holds one distribution per
predictive draw (S, 1 for `torch_mle`). So the smallest reply spans `S × n × prod(E)`, with `n`
the visible trials for phase 1 and a held-out split's trials for phase 2 (each phase-2 job
predicts one split, the hidden or the lockbox). When the run opens, `check_dist_elements` takes
the largest of these and, if it exceeds the cap, raises a `TaskError` that names the value to
set, before `run.json` is written; otherwise every model, seeds included, would be rejected one
by one. The default fits about 5,400 trials of 768-dimensional embeddings (2^22 / 768 ≈ 5,461).
Each element is a `float64` (8 bytes), so a cap of N costs about 8N bytes per broadcast
parameter tensor (32 MiB at 2^22; a `Normal` has two), and `log_prob`'s temporaries are a few
times that (2^25 elements once peaked near 1.3 GB, about 40 bytes per element). For example,
20,000 trials of 768-dimensional embeddings need `max_dist_elements: 15360000`: about 117 MiB
per tensor and, at 40 bytes per element, about 0.6 GB at peak. The worker's byte cap on a
reply's buffer (`dist_binary_cap` in `contracts/torch_distribution.py`: at least 64 MiB, 4,096
floats per trial and draw, at most 512 MiB) still applies to the phase-1 reply and to each
phase-2 step, whatever the cap. A 768-dimensional `Normal` reply tops out near 43,690 / S trials
for S draws (about 43,000 for an MLE fitter, about 218 at S = 200); PyTorch broadcasts `loc` and
`scale` to one shape, so a shared `scale` does not shrink the buffer. The run-open check does not cover this byte cap: broadcasting lets a reply's buffer be
far smaller than its elements, so no useful lower bound exists.

*Open issue (embeddings):* continuous models of RefBank message embeddings are wanted, but exact
repeats break their scores. In the `refbank_embeddings` fixture 65% of trials repeat an earlier
message exactly; a model that predicts a repeat pins its sigma at `min_scale`, and at real
embedding dimensionality each repeat would score about 1,000 nats, which dominates the ranking.
Not fixed yet. The RefBank speaker task (below) keeps `min_scale` as a fixed floor in its configs
(0.01 at 768 dimensions, where a copied repeat can gain up to about 2,800 nats) and reports the
exact-repeat rate (`refbank_speaker_data.exact_repeat_rate`; 0.31 on its fixture).

The `sequential_step` contract (`contracts/sequential_step.py`; fitted by `jax_mle_screened`)
is think-aloud's `step_prob` contract for sequential tasks, where a trial is one step of a trace.
The model file defines `PARAM_NAMES` (a list literal), `PARAM_BOUNDS`, `INITIAL_PARAMS`,
optional `PARAM_TYPES` (`int` parameters are enumerated) and `SEARCH_SPACING`, and
`step_prob(step, values, params, tables)` in JAX, with optional `state_features`,
`prepare_versions`, `version_values`, `latent_prior` and `carry_init`/`carry_update`. The task's
context is `{n_options, sequence}`; the `sequence` (task code) builds the arrays: the observed
steps of whole visible traces (`fit_arrays`), and per batch of trials the observed steps of their
traces known to the context plus every candidate action at each trial's snapshot
(`prediction_plan`). The harness owns think-aloud's objective: the fit maximizes the summed
`log((1 - lapse) p + lapse / n_legal)` over observed visible steps, `p` mixed over the latent's
posterior (Bayes' rule along the trace) or along the carried state; every prediction (visible in
phase 1, held-out step by step in phase 2) is the filtered distribution over a trial's
candidates, which the `sequential_step` family checks (it sums to 1 or 0) and scores. The filter
state is recomputed in the worker from the context's earlier steps, so a held-out prediction
never sees its own action. An action outside the candidates gets probability 0. The Game of 24
(`examples/game_of_24/`) is its first task. *Open question (for Ben):* think-aloud's
`n_lapse` depends on the action taken, so the rule is not strictly proper: a model that knew each
candidate's `n_lapse` could gain about `lapse / n` of mass. The alternative for agent models is a
lapse that depends only on the context (uniform over `n_options`), which no longer reproduces
think-aloud's scores. `no_hand_set_numbers` reads `PARAMS`, so it would flag
this contract's bounds; it is not meant for it. The critic needs `predictive`.

*Planned:* `pymc_full` (the agent writes `build_model(data)` with an observed `y`; a data
contract forbids `Potential`s on responses; a `nuts` fitter returns per-draw predictions for
held-out contexts via `pm.set_data`). It keeps the invariant: contexts arrive step by step, only
predictions return.

## Fitter

```python
@dataclass(frozen=True)
class Fit:                            # what a fitter reports in the worker
    params: dict[str, float]          # the point summary (MLE; posterior means for NUTS)
    train_loglik: float               # in-sample (the harness recomputes it)
    converged: bool
    note: str                         # why it did not converge
    draws: dict[str, list[float]] | None = None   # S values per parameter; None: one draw at params

class Fitter(Protocol):               # runs in the model worker
    name: str
    predictive_draws: int             # S, fixed before the job, so reply sizes are exact
    def fit(self, model, train: ModelData, *, seed: int) -> Fit: ...
    def predict(self, model, params: Mapping[str, float], context: Any, n: int) -> Any: ...
        # the family's prediction for n trials at one parameter setting
```

- `mle`: L-BFGS-B from `n_starts` uniform starts within `all_param_bounds`, finite-difference
  gradients, a non-finite objective counted as 1e10; the best start must converge. S = 1.
- `jax_mle` (optional `jax` extra): the same with exact gradients from
  `jax.jit(jax.value_and_grad(...))` under scoped `jax.enable_x64()`. S = 1.
- `jax_mle` and `numpyro_nuts` also run `predict` under `jax.enable_x64()`, so a `jax.numpy`
  model's predictions in the worker are float64 (in float32, P(y = 1) = 1 − 1e-9 rounds to 1).
- `torch_mle` (optional `torch` extra): the same for `torch_distribution` models with exact
  PyTorch `float64` autograd gradients through `-model.pointwise_loglik_torch(params, train).sum()`.
  S = 1.
- `jax_mle_screened` (optional `jax` extra; for `sequential_step`): think-aloud's optimizer.
  Every combination of `int` parameters is enumerated; per combination, `min(max_starts,
  starts_per_dim × floats)` uniform starts in normalized coordinates (log-spaced per
  `SEARCH_SPACING`, or for positive bounds spanning 10× or more) take `screen_iters` L-BFGS-B
  iterations on a screen of whole groups (`screen_share`, drawn by the seed from the sorted
  group ids), and the `polished` best run to convergence on all visible data, minimizing the
  negative mean log-likelihood per step. Every start in one corner fails the model, and so does an
  integer grid of more than `MAX_INT_COMBINATIONS` (64) level combinations (refused when the
  model loads). The same seed gives the same fit. Defaults 8, 32, 15, 0.15, 3. S = 1.
- `numpyro_nuts` (optional `jax` extra): NUTS with `Uniform` priors over `all_param_bounds`.
  Convergence gate: R-hat ≤ 1.05, rank-normalized bulk ESS ≥ 100, divergences ≤ 0.1%, with one
  refit at `target_accept_prob = 0.95` on a near miss (R-hat ≤ 1.2, ESS ≥ 20, divergences ≤
  2%; derived seed). Its draws are `predictive_draws` posterior samples thinned evenly across
  chains (default 200, or `num_samples × num_chains` if fewer; more is an error); `params` are
  posterior means.
- The harness, not the fitter, turns per-draw predictions (or reconstructed distributions) into
  scores (`FitResult`, which keeps the draws). A fit is trusted (`assess`) only if it converged
  and every log-likelihood is finite—and ≤ 0 when `is_discrete=True` (continuous log-densities
  may be positive); an untrusted fit is rejected and never scored.
- Fit seeds derive from the run seed and the entry id. `run.json` records S
  (`predictive_draws`).
- **Lockbox.** The lockbox job passes the draws stored in the entry's `fit.json` (the ones its
  hidden score used); the worker skips fitting and predicts once per draw. So hidden and
  lockbox are scored with the same draws and the same formula, for every fitter.

## AgentBackend

`backend.run(AgentCall(call_id, prompt, workspace, model_filename, model, timeout_s))` returns an
`AgentOutcome(status, limit, usage, detail)`; the engine has saved the prompt first. The call id
(`round_002/slot_1`, `round_002/slot_1/repair`, `round_002/critic`, `round_002/critic/repair`) is also
the call's directory.

- `completed` or `timeout`: the engine gates what the agent wrote. `limit` (an account limit, with
  `waitable` and `resets_at`) or `error`: `InfrastructureError`.
- `stub` copies a file keyed by `call_id` into the workspace as `model_filename`, or a
  directory's files under their own names (a stub critic's statistics), or nothing. The CLI backends
  (`claude_code`, `codex`, `agy`, `opencode`; `runtime/cli_agents.py`) run in their own process
  group inside the sandbox, stream to `agent.jsonl`, kill the group on timeout, and read limits
  and usage from structured JSON fields only (`runtime/limits.py`), never from prose.
- `agy` runs as `agy --output-format stream-json --dangerously-skip-permissions
  --disable-slash-commands [--model M] [extra_args] -p <prompt>`: `-p` takes the prompt as its
  value, so it comes last, and the prompt is never sent on stdin (agy reads stdin only with
  `--input-format stream-json`).
- **Agents' network on macOS.** Seatbelt cannot cut the network of an agent's shell commands
  while its CLI reaches the API, so a run with a real (non-stub) agent on macOS is refused when
  it opens unless the config sets `allow_agent_network_on_macos: true`; with it, the run warns.
  Either way `run.json["agent_network"]` records the platform, the opt-in and whether the
  network was unenforceable (`agent_network_policy`).
- **Subscription logins by default.** CLI agents run on their subscription logins (claude.ai,
  ChatGPT, Google account) and get no API key, whatever the host holds; a host API key of the
  backend's gets a one-line notice at run open, and `codex` runs with
  `-c forced_login_method="chatgpt"` after the run has refused, at open, an API-key login in
  its `auth.json` and `extra_args` that set its login or provider. `agent.allow_api_billing: true` passes the backend's API
  keys (`BACKEND_API_ENV`) instead, so calls bill the API. `opencode` cannot be limited to its
  subscription logins and is refused at run open without the opt-in (`api_billing_policy`;
  `docs/sandbox.md`). `claude_code` on its stored login (no `CLAUDE_CODE_OAUTH_TOKEN`) also gets
  a one-line notice: that login's access token lasts about 8 h and cannot be refreshed from
  inside the sandbox, so long runs should use a `claude setup-token` token.

## RunConfig

```yaml
schema_version: 1
label: exploratory          # or confirmatory
run_dir: runs/toy           # relative paths resolve against the config file's directory
task: task.py               # a Python file that defines TASK, or {path: task.py, ...options} calling make_task(**options)
contract: predictive        # or {name: predictive, ...options}, e.g.
                            # {name: torch_distribution, is_discrete: false, min_scale: 0.05}
                            # torch_distribution also takes max_dist_elements (default 4194304 = 2^22):
                            # the broadcast elements one reply may span, 8 bytes each (see the contract)
fitter: {name: mle, n_starts: 4}   # other keys are the fitter's options (validated eagerly)
agent: {backend: stub, model: null, timeout_s: 1800, options: {proposals: {...}}}
# agent.allow_api_billing: false (default) = subscription logins only; true passes the CLI's API keys
rounds: 2
slots: 3
split: {visible: 0.6, hidden: 0.2, lockbox: 0.2, seed: 1, lockbox_seed: 0}
# or strategy: hash with optional stratify_by: <col>
# or {strategy: column, column: <col>}
# or {strategy: values, by: <col>, hidden_values: [...], lockbox_values: [...], visible_values: [...]}
duplicate_tolerance: 0.001  # nats (>= 0): mean absolute pointwise held-out difference
model_timeout_s: 600        # (> 0) per candidate worker job, both phases; seeds have none
budget_usd: null            # optional ceiling across agent calls (API-equivalent USD unless allow_api_billing)
max_call_usd: null          # most one agent call may cost; required with budget_usd and a real agent
sandbox: true               # model workers and CLI agents in the OS sandbox
allow_agent_network_on_macos: false  # let real agents run on macOS (their shell has network)
prices:                     # USD per 1M tokens for models not in MODEL_PRICES (or to override)
  gemini-4-neon: {input_per_m: 2.0, output_per_m: 12.0, cache_read_per_m: 0.5, cache_write_per_m: 2.0}
selection_rule: best        # one_se: within parsimony_k SEs, fewest n_params then ast_nodes; penalized: highest penalized_score
parsimony_k: 1.0            # (> 0) the one_se rule's width, in clustered SEs of the gap
complexity_penalty:         # optional; non-negative finite weights for RankRow.penalized_score
  halstead_weight: 0.0
  line_weight: 0.0
  ast_weight: 0.0
  param_weight: 0.0
acceptance:                 # optional post-fit candidate acceptance gate (default: all_valid)
  policy: all_valid         # or within_se | beats_incumbent_or_simpler | pareto_frontier
  max_gap_se: 2.0
  min_improvement_se: 1.0
# roles: [explore, simplify, {name: custom, prompt: "...", target: best}]  # optional; defaults slots = len(roles)
no_hand_set_numbers: false  # reject agents' models with hand-set float literals outside PARAMS (complexity.py)
fit_cache: true             # reuse a trusted fit of the same bytes, data, split, options, seed and task code (fit_cache/)
parallel_slots: true        # a round's slots run concurrently on a start-of-round snapshot; admission stays in slot order
critic:                     # optional; absent means off, so existing configs keep their config_hash
  enabled: false            # the critic stage before each round's slots (predictive and torch_distribution contracts)
  n_replicates: 200         # datasets simulated from the incumbent (2 / (n + 1) must be < 0.05)
  n_bootstrap: 200          # (>= 2) whole-group bootstrap resamples of the visible data
  top_misfits: 5            # (>= 1) how many misfits go into the proposer prompts
  per_stat_timeout_s: 2.0   # (> 0) seconds each statistic gets for all its tables; raise it for large
                            # responses (768-D embeddings: stacking one table's column takes ~0.2 s)
```

`config_hash` hashes the parsed YAML before paths resolve. **Slot roles (`roles.py`):** when
`roles` is omitted, one slot explores; two explore and `refine_best`; three or more are
`explore × (N−2)`, `refine_best`, `refine_other`. With `roles`, each entry is a built-in role
(`explore`, `refine_best`, `refine_other`, `simplify`) or `{name, prompt, target}` with
`target` in `{none, best, other, lens}` (and `slots` may be omitted, defaulting to `len(roles)`).
Slots with `lens` take the task's lenses in rotation; `other` targets entries after the best in
rotation by round.

## Run directory and records

```
<run_dir>/
  run.json                  label, resolved config, config_hash, data_hash, code_commit,
                            split sizes, predictive_draws, harness version, spend,
                            agent_network, task_options, task_code (copied file -> sha256)
  config.yaml               snapshot of the raw config file (when loaded from disk)
  task.md                   snapshot of the task's description() at open
  run.log                   human-readable append-only UTC ISO-8601 progress log
  split.json                group -> visible | hidden | lockbox
  token_usage.jsonl         one record per agent call
  ledger.jsonl              one line per seed or candidate attempt
  zoo/<entry_id>/           model.py, fit.json (params, draws, pointwise scores), origin.json
  seeding/                  <seed>.evaluating.json while a seed is evaluated
  seeding_complete.json
  rounds/round_002/
    critic/                 with critic.enabled: prompt.md, agent.json, replicates.json or
                            replicates.npz (harness only), workspace/ (stat_*.py, load_table.py,
                            data/visible.jsonl, data/replicates/, data/schema.json,
                            previous_results.json),
                            critiques.md, critic.json (ok | failed | unfinished; the report
                            once scored, also when failed because no statistic was computed;
                            before_repair after a repair), repair/ (prompt.md, agent.json),
                            and replicating.json / evaluating.json / repair/evaluating.json /
                            before_repair.json while code runs
    slot_1/prompt.md        the full prompt
    slot_1/agent.json       AgentOutcome (boundary: the agent is not rerun)
    slot_1/evaluating.json  written before the gates, with the attempt count
    slot_1/evaluation.json  gate outcome
    slot_1/workspace/       model.py, data/visible.jsonl, data/visible_model_data.pkl,
                            task_code/, zoo/<entry_id>.py, TASK.md, workspace.json
    slot_1/repair/...       the same for the repair call
    round_complete.json     admitted, rejected, ranking (the round is immutable from here)
  final/selection.json      the model chosen on the hidden split, written before the lockbox
  final/lockbox/            one record per entry as it is scored; a marker while its job runs
  final/lockbox.json        every entry's lockbox score; written once
  fit_cache/<sha256>.json   trusted hidden-split fits, keyed by content (with fit_cache: true)
```

- Every JSON record carries `schema_version: 1`; readers refuse other versions. Writes are
  atomic (temporary file, then rename); zoo entries are renamed into place whole; a torn final
  JSONL line is dropped with a warning.
- Workspaces hold nothing held out and name no path outside themselves.
- **Resume.** A round with `round_complete.json` is never touched. An unfinished round's zoo
  entries and ledger lines are dropped and the round redone; a call whose `agent.json` exists
  is not made again. Resuming refuses a changed `config_hash`, `data_hash`, `code_commit` or task code (the
  hashes of the copied task files in `run.json["task_code"]`).
- **The attempt rule.** Every job that runs model code (seed, candidate, lockbox) is marked with
  an attempt count while it runs. A marker without a result means the run stopped there (Ctrl-C,
  preemption, or a model that killed the harness): the first such attempt is re-run; after
  `MAX_ATTEMPTS` (2) a candidate is rejected as unfinished without running again, a lockbox
  entry is recorded as unscored, and a seed raises `InfrastructureError`. Where there is no PID
  namespace (macOS), a model can still stop the harness with `SIGSTOP` or leave an orphan; see
  `docs/sandbox.md`.
- **Parallel slots and interruption.** A crash of the harness marks every evaluation in flight
  at that moment, not just the one that caused it, so two crashes during parallel evaluations
  can reject innocent slots as unfinished. Ctrl-C (or any exception in a slot) waits for the
  agent calls already in flight to finish before the run stops.
- **Lockbox.** Scored only when `final/lockbox.json` is absent, after selection, which never
  reads lockbox scores. The lockbox data never reach disk.
- **Spend and budget.** Each agent call appends to `token_usage.jsonl` and updates
  `run.json["spend"]`. A call's cost is the one the CLI reports, else an estimate from the
  config's `prices`, then `MODEL_PRICES` (`runtime/spend.py`; Claude Code's aliases such as
  `sonnet` and `opus` are priced as the models they resolve to); an unknown price is marked
  (`price_unknown`, `cost_usd: null`), never logged as $0. Budgets fail closed: a run with
  `budget_usd` and a real agent is refused when it opens (`require_priced_model`) if its model
  has no price (or none is named, the CLI's default) or `max_call_usd` is unset. Before each
  call `check_budget` stops the run (`InfrastructureError`) if the spend so far plus an
  estimate of the next call would exceed the budget. The estimate is the larger of
  `max_call_usd` and the costliest call so far; a call of unknown cost (no usage
  reported, as after a timeout) is charged `max_call_usd`. With parallel slots, each call in
  flight reserves that estimate, and a call launches only if spent plus reserved plus its own
  estimate fits; while no cost is known (the estimate is 0), at most one call is in flight.
  Calls already running are not stopped, so the budget can still be overshot by every call in
  flight (up to `slots` of them) that costs more than its estimate.
  On subscription logins (the default) nothing is charged: costs are API-equivalent usage,
  what the calls would cost on the API (claude reports one, agy and opencode may; codex reports tokens only,
  priced from `prices` or `MODEL_PRICES`), and a budget caps that usage. With
  `agent.allow_api_billing: true` costs are real charges, and the same fail-closed checks apply.

## Command line

`auto-psych-harness <command>` (tyro, `cli.py`):

- `init --target D` scaffolds a new task directory (`task.py` using `TabularTask` or `BaseTask`,
  `description.md`, `seeds/<contract>/baseline.py`, `config.yaml`, `data/`, `.gitignore`), copies
  `--data` into `data/` when given (refusing a non-empty `target` unless `--force`), and with
  `--agent` runs an onboarding agent (`prompts/init.md`) inside an isolated staging workspace
  under the subscription-only billing, macOS network (`--allow-agent-network-on-macos`), and
  sandbox policies to refine the adapter and verify the task and seeds in Python before copying
  into `target`.
- `check --config C`, before a run: probes the OS sandbox (`check_sandbox`; skipped with
  `sandbox: false`), then opens the run and seeds the zoo exactly as `run` would, but in a
  temporary run directory with a stub agent. It never creates `run_dir` and calls no agent. Each
  check prints `[PASS]` or `[FAIL]`; it exits 1 if any fails, including a single rejected seed
  (which `run` tolerates).
- `run --config C [--yes]` runs or resumes the loop and prints the selection, ranking and lockbox
  scores. When both stdin and stdout are TTYs and `--yes` is not passed, it prints a concise
  resolved config summary and asks `Proceed? [y/N]` before opening the run.
- `check-model` runs inside an agent workspace (Contract).
- `status` and `report` take `--run-dir D` or `--config C` and only read the run directory.
  `status` prints the label, rounds complete, zoo size, the leader under the run's selection
  rule, spend against the budget, and whether the lockbox is scored. `report` prints Markdown:
  provenance (label, contract, family, fitter, code commit, config hash, split sizes), the ranked
  zoo with `n_params`, `ast_nodes`, hand-set numbers (and `penalized_score` when configured),
  lockbox scores once scored, every rejection with its reason, and spend.

## Gates and failure attribution

A candidate passes a composable `Gate` pipeline (`gates.py`) and is admitted only if, in order:
the agent wrote `model_filename` (a regular file, not a link, at most 1 MiB, read once with
`O_NOFOLLOW | O_NONBLOCK`; the same bytes go to the worker, the zoo and a repair workspace);
`HandSetNumbersGate` (with `no_hand_set_numbers`, skipped for seeds: no float literal outside
`PARAMS` other than `0.0`, `±1.0` and epsilons ≤ `1e-6`); `validate` and worker fit pass;
`FitTrustGate` (`fit.trusted`); `DuplicateGate` (mean absolute pointwise held-out difference from
every zoo entry above `duplicate_tolerance`); and `AcceptanceGate` (skipped for seeds; configured
by `acceptance.policy`: `all_valid`, `within_se`, `beats_incumbent_or_simpler`, or
`pareto_frontier`). With `parallel_slots`, `DuplicateGate` and `AcceptanceGate` re-check against
the live zoo during sequential slot-order admission. A rejected candidate gets one repair call
with the reason. Candidates rejected post-fit still record their `heldout_score` and `complexity`
in `ledger.jsonl`. The hand-set-numbers gate is a heuristic: `1 / 2`, `float("0.3")` or `math.pi`
evade it. With the gate on, the proposer and repair prompts state it. Each admitted model's
active-code complexity is recorded; for code too deeply nested to measure (a sum of hundreds of
terms) it is unknown, shown as `-`, and never rejects the model. A rejection's `reason` reaches
agents and never describes held-out rows; its `detail` stays in harness-only records.

| | Examples | Result |
|---|---|---|
| Model failure | anything after the handshake: an exception, the worker dying, the time limit, a reply over the cap or of the wrong shape, a forged `error`, any phase-2 failure; an unreadable model file; invalid held-out predictions; an untrusted fit; a duplicate; no file; an unfinished evaluation | the candidate is rejected |
| Infrastructure failure | a worker that fails before `ready` (task code that cannot load included); every seed failing with the same exception type; an agent `limit` or `error` | `InfrastructureError`; the round is not recorded and reruns on resume |
| Task error | responses invalid for their family and context; data-dependent split errors (missing/varying column, unassigned or unmatched values, empty split); a `torch_distribution` run whose smallest reply exceeds `max_dist_elements` | `TaskError` when the run opens |

Seeds pass the same gates as candidates (model file, contract, trusted fit, duplicate) except
the hand-set-numbers gate, which applies only to agents' candidates and repairs: seeds are
human-written reference models. Seeds are trusted: if every seed fails alike, the task is
blamed. That rule is also the backstop for a harness bug after the handshake, which would
reject every model alike.

**Limits.** Candidates get `model_timeout_s` after the handshake, both phases; seeds are not
limited. On timeout, and whenever the harness finishes with a worker, it kills the worker's
process group.

## Sandbox

Model workers and CLI agents run in the OS sandbox when `sandbox: true`; the full account, per
platform and channel, with the open channels, is [`docs/sandbox.md`](sandbox.md). In short:

- **Reads are allow-listed** on both platforms: bubblewrap mounts only what may be read; the
  macOS Seatbelt profile denies reads by default and allows the system, the Python runtime,
  venv and harness package, and the paths below. Blocked paths are denied even inside those.
- **Workers:** readable: the run's copy of the task code and the import roots of custom
  `module:attr` plug-ins outside blocked paths. Blocked: the task directory and the run
  directory. Writable: only the worker's temp dir, where it starts. No network, no POSIX or
  System V IPC (an IPC namespace on Linux; denied on macOS, where a System V key's existence
  and semaphore count still leak), no keychain on macOS.
- **Agents:** readable: the CLI's install (and a script CLI's interpreter), its login files
  only (read-only, in a private `$HOME`), the workspace (which holds `task_code/` and
  the visible data, so `auto-psych-harness check-model` works there). Blocked: the task
  directory and the run directory, except the agent's own workspace. Network: see
  AgentBackend.
- **Environments** are allow-lists: workers get no keys; an agent gets the shared names plus
  its backend's own variables by exact name (`BACKEND_ENV`), and its API keys
  (`BACKEND_API_ENV`) only with `agent.allow_api_billing: true`.
- **macOS is weaker:** no PID namespace (a model can signal the harness or leave an orphan,
  and sandboxed code can read the arguments and environments, secrets included, of the user's
  other processes), agents' network (TCP and UDP; Unix sockets only to the resolver), the
  keychain from agents, and metadata of allowed paths' ancestors. **macOS runs are for
  development and stub agents; real-agent runs belong on Linux.**

## Critic

With `critic.enabled`, each round starts with a critic stage (`Run.critic_stage`), in
`rounds/round_RRR/critic/`, before the slots. It runs on the start-of-round incumbent (rank 1
by hidden log-likelihood) and **uses the visible data only**:

1. **Replicates.** A model worker gets the visible `ModelData` as its training data and the
   visible trials' reveal steps as the split to predict, with the incumbent's stored draws (its
   fit to the visible data), so it fits nothing and never sees a held-out context. From its
   predictions the harness simulates `n_replicates` responses (`critic/ppc.py`): for `predictive`,
   replicate j samples every trial from draw j mod S with the family's `sample`; for
   `torch_distribution`, `replicate_responses_torch` lazily imports `torch` and samples
   `dist.sample()` from the reconstructed distributions under a forked CPU RNG (`fork_rng(devices=[])`).
   Scalar replicates (`ndim == 2`) are saved in `replicates.json`; vector or tensor replicates
   (`ndim > 2`) are written atomically to `replicates.npz` (`np.savez_compressed`, `allow_pickle=False`).
   Each trial is sampled at its observed context, so for a task whose contexts hold earlier
   responses the replicates condition on the human history.
2. **The critic agent** runs through the run's `AgentBackend`, with its sandbox, timeout and
   budget, as call `round_RRR/critic`. Its workspace (`prepare_critic_workspace`) holds the
   visible rows and one table per replicate (both without the task's
   `response_derived_columns`, which a replicate cannot keep consistent), the statistics and
   report of the latest earlier round whose critique was scored, and nothing else; its prompt
   (`prompts/critic.md`) gives the task, the incumbent's id, hypothesis and visible-fit
   parameters, says that finding no misfit is a valid result and to write a statistic early,
   states the time limit per table (`per_stat_timeout_s / (n_bootstrap + n_replicates + 1)`), and
   gives a command that times a statistic, copied as the harness copies it, on the visible table
   `n_bootstrap + 1` times and one replicate `n_replicates` times (reading every replicate file of
   a 768-D task took a real critic many minutes). It tells the agent to load every table with the
   workspace's `load_table.py` (a standalone copy of `critic/load_table.py`), which reads the JSON
   and restores what `data/schema.json` records of the harness's tables: column dtypes and NumPy
   array values (per table kind, visible or replicate). Plain JSON reading differs: pandas turned
   RefBank's `game_id` "1000" into an integer, a real critic's `game_id % 10` then failed in every
   statistic when scored, and its timings stacked lists (~25x slower than the arrays the harness
   passes). It writes `stat_*.py`. The stub backend maps the call id to a directory of
   statistics.
3. **Scoring.** `evaluate_statistics` (below) scores each statistic on the visible rows, the
   replicates and `n_bootstrap` whole-group bootstraps of the visible rows (BH at 0.05). Workers
   cannot read the task or run directory.
4. **Repair.** If no statistic could be computed (none written, or every one errored), the
   critic gets one repair call, as a rejected proposer does: call `round_RRR/critic/repair`
   (`critic/repair/prompt.md`, `agent.json`), in the same workspace so its files stay, under the
   budget and `max_call_usd` like any call and charged in `token_usage.jsonl`. Its prompt
   (`prompts/critic_repair.md`) lists each statistic's name and error (the errors `critiques.md`
   already records, all from visible data), states the rule (one finite float per table, for all
   `n_bootstrap + n_replicates + 1` tables within `per_stat_timeout_s`), then repeats the original
   prompt. The statistics are then scored again. `run.log` records `critic repair
   agent_status=... reason=<the first scoring's reason>`; `critic.json` keeps the first scoring's
   outcome as `before_repair` (`status`, `reason`, `attempts`, `report`), and its own `attempts`
   counts the final scoring. Other failures (too many statistics, an unreadable file, a removed
   workspace) and partial failures (some statistics computed) get no repair.
5. **Prompts.** The `top_misfits` statistics by `|gap_human_sds|`, with name, description,
   direction, human value, model mean ± SD, gap and q (`prompts.misfit_summary`), follow the
   hypotheses tried in every proposer and repair prompt of the round.

`critic.json` ends the stage: `ok` with the report (at least one statistic computed), `failed`
(the incumbent failed or predicted invalid values on the visible trials, the critic wrote more
than `MAX_STATS` statistics, a statistic file is unreadable, the agent removed its workspace, or
it was scored but no statistic could be computed: none written, or every one errored, which keeps
the report and names the first error; after the repair, the repaired statistics' outcome), or
`unfinished`. A failed or unfinished critique adds
nothing to the prompts (proposers are never told "no misfits" by a critic whose statistics all
failed) and the round goes on. `run.log` records `critic ok stats=N computed=C failed=F
significant=S` or `critic failed reason=...`; `status` counts the stages by outcome and names the
rounds that were not ok, and `report` gives each round's outcome. The next critic's
`previous_results.json` is the latest scored report, including a failed one, so it sees the
errors; errored statistics are never carried over. **Resume:** a call whose `agent.json` exists
is not made again (its cost is charged once). The replicate job and each scoring run model or
critic code under an attempt marker (`replicating.json`, `evaluating.json`,
`repair/evaluating.json`); the first scoring's outcome is kept in `before_repair.json` once a
repair is due, so a resumed repair never scores the first statistics again (the workspace may
hold the repaired ones). Interrupted once, the step
runs again; after `MAX_ATTEMPTS` (2) the critic is given up for that round and recorded as
`unfinished`. An `InfrastructureError` (a worker that fails before `ready`, an agent `limit` or
`error`) removes the marker and stops the run, as elsewhere. The critic supports the
`predictive` and `torch_distribution` contracts (refused when the config loads otherwise).

The standalone critic package (`critic/scoring.py`, `critic/evaluator.py`, `prompts/critic.md`)
evaluates agent-written posterior predictive statistics against visible human data and simulated
incumbent replicates without ever importing statistic code in the harness process:

- **Statistic contract.** At most `MAX_STATS` (12) regular `stat_*.py` files per round, read once
  with `modelfile.read_model_bytes` (no symlinks, FIFOs, or > 1 MiB files). An unreadable file
  or a statistics directory that is not a directory is the critic's `ContractViolation`; more
  than `MAX_STATS` files, bad parameters or bad data raise `ValueError`. Each defines
  `DESCRIPTION: str`, optional `DIRECTION: str`, and `test_statistic(df: pd.DataFrame) -> float`.
- **Sandboxed per-statistic workers.** `evaluate_statistics` spawns one fresh subprocess per
  `stat_*.py` wrapped with `runtime/sandbox.py`'s `wrap_worker_command` (when `sandbox=True`). Each
  worker starts its own process group, unpickles the visible data, replicates and bootstrap index
  arrays, and sends `ready` before importing the statistic file. Failures before `ready` raise
  `InfrastructureError`; after `ready`, each statistic has a fresh `per_stat_timeout_s` deadline
  (`critic.per_stat_timeout_s`, default 2.0 s) and strict byte-capped JSON reply (never unpickled). Timeouts (killed by process
  group), crashes, exceptions, and sandbox denials are isolated in `StatisticResult.error` without
  affecting other statistics.
- **Statistical scoring.** The harness owns all scoring: `validate_critic_params` refuses any
  `n_replicates` whose minimum two-sided rank p-value `2 / (n_replicates + 1)` is `>= alpha`.
  `score_statistic` computes `model_mean`, `model_sd` (`ddof=1`), `human_boot_sd` (`ddof=1`) from
  whole-group bootstrap resamples (`group_bootstrap_indices`, clustered by `group_column`, never
  individual trials), `gap_human_sds = (human_value - model_mean) / human_boot_sd` (with zero
  bootstrap SD yielding `0.0` on equality or signed `inf`, encoded as `"+inf"`/`"-inf"` in strict
  JSON records so `NaN`/`Infinity` never appear on disk), and the two-sided rank p-value
  `min(1, 2 * min(n_le + 1, n_ge + 1) / (n_rep + 1))`. `benjamini_hochberg` computes exact step-up
  q-values across computed (non-failed) statistics.
- **Source binding, rendering, and carry-over.** `CriticReport` carries `schema_version: 1` and
  `source_hashes` (SHA-256 of each `stat_*.py` via `hash_statistics`); `verify_report_freshness`
  raises `ValueError` if any statistic file was added, removed, or modified. `render_critiques_md`
  ranks computed findings by `|gap_human_sds|` descending (not p-value) and lists failed statistics
  separately. `prepare_critic_workspace` stages `data/visible.jsonl`, `data/replicates/rep_*.jsonl`,
  `data/schema.json` and `load_table.py` (above),
  valid non-errored `stat_*.py` files carried over from the prior round, and versioned atomic
  `previous_results.json`.

## Planned

- Replicates that simulate sequential tasks forward instead of conditioning on the human history
  (for `sequential_step` and sequential tasks).
- The `pymc_full` contract (above).

## RefBank

`examples/refbank/` (its README is written for outside users). `task/refbank_data.py` reads a
local export of the Redivis tables and never downloads anything; the token and the CC-BY-NC
licence stay with the user. The export's names (written by `refbank-import`, read by
`refbankr`) are `selections`, `round_num`, `image_options`, `target_image` and
`selected_image`. The codebook's names, `choices`, `rep_num`, `option_set`, `target` and
`choice_id`, are accepted too. The loader's table uses the codebook's names. One Task per
modeled response, with `game_id` groups and trial order within a game. Each context holds the
game's earlier trials in every room: a trial is unique by (game_id, room_num, trial_num), and
parallel rooms share trial numbers. `refbank_listener` predicts the index of `choice_id` in
`option_set` (`categorical_varying`, one row per listener choice; `choice_id` and `correct` are
response-derived). `timed_out` and `unk` choices and excluded trials are dropped in
`load_data`; their trials stay in later history, with the choice unknown. By default the current
trial shows all its messages in `message_num` order and no time stamp is read, so chat after
the selection, which can reveal the outcome, is included. With `filter_by_time_stamp=True` it
shows only the messages time-stamped before its first selection, and a missing time stamp fails
closed (no fallback). `refbank_message_length` predicts the describer's word count per trial
(`negative_binomial`) without the current trial's messages or choices.
`refbank_speaker` (`task/refbank_speaker_task.py`, `task/refbank_speaker_data.py`) is the main
modelling task: it predicts the embedding of the describer's utterance (all their messages of the
trial, joined) per speaker trial (`torch_distribution`), from the current trial's target, options,
repetition and describer and the game's earlier trials (all messages, choices, correctness and
utterance embeddings, the embeddings taken only from the revealed `history`). Embeddings are
computed once by `data_gen/embed_speaker.py` (sentence-transformers, default all-mpnet-base-v2;
the `refbank-embeddings` extra) and cached as npz in the data folder; the task never runs a model.
By default (`reference_fraction=0.0`), all games stay in the modeled splits and
`SpeakerTask.prepare_visible` computes per-image population statistics from the visible split only:
exact Leave-One-Game-Out (LOGO) means and counts on visible trials and full visible means and
counts on held-out trials (falling back to the LOGO visible global mean), plus per-image visible
`reference_means` for CLIP. Scalar `PARAMS` cannot learn a 768-D mean, and held-out contexts never
show other games, so deriving them from the visible split gives every game's data without leaking
any hidden or lockbox response. Setting `reference_fraction` in `(0, 1)` (e.g. `0.2`) toggles
back to holding out a hashed fraction of games outside every split. The utterance includes describer
messages marked irrelevant and those sent after the choice, pending Ben's decision. The CLIP option
adds image embeddings (default `openai/clip-vit-base-patch32`) keyed by image id. A `datasets`
subset keeps replies under the element and byte caps: all of RefBank at 768 dimensions exceeds the
worker's 512 MiB reply cap, so the real-data task files model `hawkins2020_characterizing` (README,
"Speaker task: size").
`tests/tasks/refbank_mini` is an older synthetic stand-in. `tests/tasks/refbank_embeddings` is
a Hawkins-2020-style utterance-embedding stand-in for the `torch_distribution` contract.
