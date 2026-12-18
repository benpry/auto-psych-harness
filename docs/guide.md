# User guide

This guide explains how the harness works and how to use it on your own data. Start with the
quickstart in the [README](../README.md) if you have not run the toy example yet. For the full
design and every interface, see [design.md](design.md); for the sandbox, see
[sandbox.md](sandbox.md).

Contents:

1. [Key ideas](#1-key-ideas)
2. [What happens in a run](#2-what-happens-in-a-run)
3. [The commands](#3-the-commands)
4. [Setting up your own task](#4-setting-up-your-own-task)
5. [Writing a seed model](#5-writing-a-seed-model)
6. [Using real agents](#6-using-real-agents)
7. [Config reference](#7-config-reference)
8. [Reading the outputs](#8-reading-the-outputs)
9. [Resuming and starting over](#9-resuming-and-starting-over)
10. [Troubleshooting](#10-troubleshooting)
11. [The examples](#11-the-examples)
12. [What is built](#12-what-is-built)

## 1. Key ideas

**Task.** A task is one dataset plus one response to predict. It is a Python file, usually
`task.py`, that defines an object called `TASK`. The task says how to load the data (one row per
trial), which column holds the response, which column groups the trials, and what a model may
read about each trial (its **context**). The task also points to a description of the
experiment and to the seed models.

**Group.** The group column is the unit the data are split by, such as a participant, a stimulus
or a game. All trials of one group always land in the same split. Standard errors are also
clustered by group.

**Splits.** The harness splits the groups three ways before anything else happens:

- **visible**: the data agents can read and models are fitted on (60% of groups by default);
- **hidden**: the data every candidate is scored on (20%). Agents never see these trials. They
  see only each model's score;
- **lockbox**: data scored once, at the very end (20%). Nothing during the run uses them, so
  they give an honest test of the chosen model.

**Response family.** The family says what kind of response the task has and so what a model
must predict. For example, `bernoulli` responses are 0 or 1 and a model predicts P(response = 1)
for each trial; `poisson` responses are counts and a model predicts a rate. The family owns the
likelihood, so a model cannot cheat on its own score.

**Contract.** The contract is the format a model file must follow. The main one, `predictive`,
asks for a `PARAMS` dict of parameter bounds and a `predict(params, context)` function. Two
others exist for special cases: `torch_distribution` (the model returns a PyTorch distribution,
for continuous or vector responses such as embeddings) and `sequential_step` (models that
choose one action per step of a longer sequence, such as a search through a puzzle; ported from
think-aloud, a project that models people's step-by-step problem solving).

**Fitter.** The fitter estimates a model's parameters on the visible data. `mle` (maximum
likelihood, the default) works with `predictive` models only. Others are `jax_mle`, `numpyro_nuts`
(Bayesian), `torch_mle` and `jax_mle_screened`.

**Seed model.** A model you write by hand, often one from the literature. Seeds go into the
zoo before the first round, so agents have something to beat.

**Zoo.** The set of admitted models, ranked by their score on the hidden data.

**Round and slot.** A run has a fixed number of rounds. Each round has a fixed number of slots,
and each slot is one agent call that proposes one model. Each slot has a **role**: `explore`
(propose something new, guided by a "lens", a short hint from the task), `refine_best` (improve
the best model), `refine_other` (improve another model) or `simplify`.

**Gates.** The checks a candidate must pass to enter the zoo: the agent wrote a model file, it
follows the contract, its fit converged, it is not a duplicate of a zoo model, and (optionally)
it passes an acceptance rule. A candidate that fails gets one **repair** call, in which the
agent sees the reason and may fix the file.

**Critic.** An optional agent that runs at the start of each round. It writes test statistics
that look for ways the best model misfits the visible data. The harness scores them, and the
largest misfits go into that round's proposer prompts.

**Score.** A model's score on a split is the log-likelihood of that split's trials, summed over
trials. Higher (closer to 0) is better. A model never sees a held-out response before it
predicts it.

## 2. What happens in a run

`run` goes through these steps.

1. **Open.** The harness reads the config, loads the task's data and splits the groups. It
   checks that every response is valid for the family (for example, that a `bernoulli` response
   is 0 or 1). It writes `run.json` (the full config, data hash and code version) and
   `split.json` (which group went where).
2. **Seed.** Each seed model is fitted on the visible data and scored on the hidden data. Seeds
   go through the same gates as agent models.
3. **Rounds.** For each round:
   - If the critic is on, it runs first.
   - Each slot gets a fresh workspace with the visible data, a copy of the task code and every
     zoo model. The agent reads the prompt (saved as `prompt.md`), studies the data and writes
     `model.py`. It can test the file with `check-model` before it finishes.
   - The harness fits each candidate on the visible data in a separate sandboxed process, then
     gives it the hidden trials' contexts one step at a time and scores its predictions.
   - Candidates pass through the gates. A rejected one gets one repair call.
   - Slots run in parallel, but admission happens in slot order.
4. **Finish.** The harness picks the winner on the hidden data (by the `selection_rule`) and
   writes `final/selection.json`. Only then does it score every zoo model on the lockbox, once,
   into `final/lockbox.json`. The lockbox scores never affect the choice.

**What agents see.** An agent's workspace holds only the visible trials, a copy of the task's
code, the zoo's model files and the task description. Agents and model code run inside an OS
sandbox (bubblewrap on Linux, Seatbelt on macOS) that blocks the task directory and the run
directory. So agents cannot read the hidden or lockbox data, even by trying.

## 3. The commands

Run every command from the harness folder with `uv run auto-psych-harness <command>`. Add
`--help` to any command to see its options.

| Command | What it does |
|---|---|
| `init --target DIR` | Creates a new task folder with a starter `task.py`, description, seed model and config. |
| `check --config FILE` | Tests a config before a run: the sandbox, the task, the split and every seed. Writes nothing. |
| `run --config FILE` | Runs the loop, or resumes it if the run directory exists. Asks for confirmation in a terminal; `--yes` skips it. |
| `status --config FILE` | Prints a short summary of a run. |
| `report --config FILE` | Prints a Markdown report of a run: ranking, lockbox, rejections and spend. |
| `check-model --workspace DIR` | Checks a model file inside an agent workspace and fits it on the visible data. Agents use it on their own work. |

`status` and `report` also accept `--run-dir DIR` instead of `--config`. Both only read the run
directory, so you can use them while a run is going.

`check` exits with an error if any seed is rejected, even though `run` would carry on without
it. Treat a failing seed as a bug in the seed or the task.

## 4. Setting up your own task

### Start with `init`

Put your data in one CSV, Parquet or JSONL file, one row per trial. Then:

```sh
uv run auto-psych-harness init --target ../my_task --data ../my_data.csv \
    --group-column subject_id --response-column response --family bernoulli
```

This creates:

```
my_task/
  task.py                      the task adapter
  description.md               the task as participants saw it (agents read this)
  seeds/predictive/baseline.py a starting model that predicts a constant rate
  config.yaml                  a run config with stub agents
  data/my_data.csv             a copy of your data
  .gitignore                   ignores runs/ and data/
```

The options and their defaults: `--group-column subject_id`, `--response-column response`,
`--family bernoulli`, `--contract predictive`, and `--fitter` chosen to suit the contract (`mle`
for `predictive`). `--name` sets the task name (default: the folder name). `--no-tabular` writes
a bare `BaseTask` skeleton instead of the table adapter. `init` refuses a folder that is not
empty unless you pass `--force`.

For help from an agent, add `--agent claude_code` (or another backend; `--model` picks its
model). The agent works on a staging copy of the scaffold, in the sandbox, to adapt `task.py` to
your data and check the task and seeds, and the result is then copied into the target folder.
The same rules on logins, billing and macOS apply as in a run (section 6). You can also copy
`examples/toy_binary/` and edit it instead of using `init`.

The families are `bernoulli`, `categorical_varying`, `poisson`, `negative_binomial`,
`sequential_action`, `sequential_step` and `torch_distribution`. The table in
[design.md](design.md#responsefamily) says what each expects.

Then check it:

```sh
uv run auto-psych-harness check --config ../my_task/config.yaml
```

### What each file is for

**`task.py`** defines `TASK`. The generated one uses `TabularTask`:

```python
class MyTaskTask(TabularTask):
    name = 'my_task'
    group_column = 'subject_id'
    response_column = 'response'
    family = 'bernoulli'
    data_path = HERE / "data" / 'my_data.csv'
    description_path = HERE / "description.md"
    seeds_dir = HERE / "seeds"


TASK = MyTaskTask()
```

`TabularTask` gives models a context that is a dict from column name to array, one entry per
trial. By default it holds every column except the group column, the response, the order column
and any response-derived columns (below). Set
`feature_columns` to choose the columns yourself, `drop_na` to drop rows with missing values,
and `filter_fn` to drop trials you do not want to model. Other optional attributes:

- `order_column`: the order of trials within a group, if earlier trials matter (as in a game).
  Held-out trials are then revealed one step at a time, and a trial's context may use the
  earlier trials of its group.
- `response_derived_columns`: columns computed from the response (such as `correct`). They are
  hidden along with the response.
- `lenses_path`: a Markdown file of `- ` bullets, one hint per bullet, which `explore` slots
  get in turn.

If the context needs real code (for example, features computed from a game's history),
subclass `BaseTask` and write `load_data()` and `context(rows, history)` yourself. A context can
be any object that can be pickled, including instances of classes your task defines. Helper
modules that sit beside `task.py` can be imported by name. The `--no-tabular` scaffold shows
the shape of a `BaseTask` subclass. A task does not have to subclass anything: any object with
the right attributes and methods works, as `examples/toy_binary/task.py` (a plain class) shows.
`src/auto_psych_harness/task.py` documents the full `Task` protocol.

**`description.md`** is what agents read about the experiment. Write it as you would for a
colleague: what participants saw, what they did, and what each column means. Do not describe
results or the models you expect.

**`seeds/<contract>/*.py`** are your seed models, one per file. The file name (without `.py`)
becomes the zoo entry `seed__<name>`. See the next section.

**`config.yaml`** describes one run. The generated one uses stub agents, which propose nothing,
so a run only fits the seeds and scores the lockbox. Each slot where a stub had nothing to
propose is still logged as a rejection, "the agent wrote no model.py" (and again for its repair
call); that is expected. Section 6 shows how to switch to real
agents, and section 7 lists every option.

### Rules about what agents can see

The harness copies your task's code into every agent workspace, so agents can read it. That
copy contains `task.py`, the family's module if it sits beside `task.py`, and the modules beside
it that these import. It never contains data or other folders. This leads to a few rules:

- **Task code must not give away the answer.** Do not put the data, a true model or fitted
  parameters in `task.py` or in modules it imports. Keep data generators and other scripts in a
  subfolder, as the toy does with `data_gen/`.
- **Do not read data when `task.py` is imported.** Read it inside `load_data()`.
- **Do not put `task.py` in a folder that holds the Python environment** (`.venv`) or the
  harness. The sandbox blocks the task folder, so the interpreter would become unreadable.
- **Every response must be valid for the family.** Drop trials you do not model (timed-out
  choices, say) in `load_data()` or with `filter_fn`. Otherwise the run stops when it opens.

## 5. Writing a seed model

A `predictive` model file has three parts: a docstring that states the hypothesis in plain
words, `PARAMS` (a dict literal of parameter names and their bounds), and
`predict(params, context)`, which returns one prediction per trial. This is the toy's
`seeds/predictive/logistic_x.py`:

```python
"""People say yes more often the larger the stimulus's x, through a logistic function."""

import numpy as np

PARAMS = {"beta": (-10.0, 10.0)}


def predict(params, context):
    return 1.0 / (1.0 + np.exp(-params["beta"] * context["x"]))
```

Some rules:

- Bounds must be finite. The fitter searches within them.
- `predict` must handle any subset of trials: all visible trials at once, but held-out trials a
  few at a time. Compute each trial's prediction from its own entry in the context only.
- The prediction's form depends on the family: a probability for `bernoulli`, a probability
  vector over each trial's options for `categorical_varying`, a rate for `poisson`, and so on.
- The harness computes the likelihood. Do not read the responses or any file.

Seeds are trusted, so they skip the two optional gates that agent models face (the ban on
hand-set numbers and the acceptance rule). Otherwise they pass the same checks. To test your seeds, run `check`: it prints each
seed's hidden log-likelihood, or the reason it failed, such as:

```
[FAIL] seed__broken: KeyError raised in broken.py, line 9 (...context["width"]...): 'width'
```

The other contracts have their own file formats; see `src/auto_psych_harness/contracts/` (the
`.md` files there are the instructions agents get) and the seeds in `examples/refbank/` and
`examples/game_of_24/`.

## 6. Using real agents

Replace the config's stub agent with a real backend:

```yaml
agent:
  backend: claude_code
  model: claude-sonnet-5-5
  timeout_s: 1800
rounds: 10
slots: 3
budget_usd: 50
max_call_usd: 5
```

**Backends.** `claude_code`, `codex`, `agy` (Antigravity) and `opencode`. The backend's command
line tool must be installed and logged in on the machine that runs the harness. `stub` is for
tests and examples.

**Run real agents on Linux.** The Linux sandbox (bubblewrap) is the one to trust. On macOS, the
sandbox cannot cut off the network of an agent's shell commands, and sandboxed code may read
secrets from your other processes. So the harness refuses a real agent on macOS unless the
config sets `allow_agent_network_on_macos: true`. Use macOS for development with stub agents.
Run `check` on the Linux machine first: its first line tests the sandbox.

**Subscription logins, not API billing.** By default, agents use the tool's subscription login
(claude.ai, ChatGPT or Google account) and get no API key, even if your shell has one. To bill
an API instead, set `allow_api_billing: true` under `agent`. `opencode` cannot be limited to
subscription logins, so it needs this setting. For `claude_code`, make sure `claude auth status`
shows a claude.ai login: a Claude Console login bills the API.

**Budgets.** Every agent call's token use and cost are logged in `token_usage.jsonl`. On a
subscription, the cost is what the calls would have cost on the API ("API-equivalent"); nothing
is charged. `budget_usd` caps that total. If you set a budget, you must also set `max_call_usd`
(the most one call may cost) and use a model with a known price. The harness stops before a call
that could go over the budget. Prices for current Claude models (and Claude Code's aliases,
such as `sonnet`) are built in (`MODEL_PRICES` in `runtime/spend.py`); add others under `prices`
in the config.

**Long runs with Claude Code.** The stored Claude Code login expires after about 8 hours and
cannot be refreshed from inside the sandbox (details in [sandbox.md](sandbox.md#long-runs-with-claude_code)).
For runs that may take longer, create a long-lived subscription token once and export it before
you start the run:

```sh
claude setup-token                       # prints a token for your subscription
export CLAUDE_CODE_OAUTH_TOKEN=<token>
```

**Account limits.** If an agent hits a usage limit, the run stops with an error and the round
is not recorded. Run the same command later to resume. To wait for the limit to reset instead,
set `agent.options.max_limit_wait_s` (seconds).

**Other agent options** go under `agent.options`: `extra_args` (extra command-line arguments for
the tool), `binary` (the tool's path, if not on `PATH`), and `network: false` (on x86-64 Linux,
block the network for the agent's shell commands; see [sandbox.md](sandbox.md)).

## 7. Config reference

Paths in a config are relative to the config file's folder. Required keys: `schema_version`
(always `1`), `label`, `run_dir`, `task`, `contract`, `agent`, `rounds`, and `slots` (unless
`roles` is given). Unknown keys are errors.

| Key | Default | What it does |
|---|---|---|
| `label` | (required) | `exploratory` or `confirmatory`. Recorded with the run and shown by `status` and `report`. |
| `run_dir` | (required) | Where the run's output goes. |
| `task` | (required) | The task file, or `{path: task.py, ...}`; the other keys are passed to the file's `make_task(**options)`. |
| `contract` | (required) | `predictive`, `torch_distribution` or `sequential_step`, or `{name: ..., ...options}`. |
| `fitter` | `{name: mle}` | The fitter; other keys are its options, e.g. `{name: mle, n_starts: 4, maxiter: 500}` (those are `mle`'s defaults). The default `mle` works only for `predictive`; set `torch_mle` for `torch_distribution` and `jax_mle_screened` for `sequential_step` (`init` picks these for you). |
| `agent.backend` | (required) | `stub`, `claude_code`, `codex`, `agy` or `opencode`. |
| `agent.model` | `null` | The model name; `null` uses the tool's default. |
| `agent.timeout_s` | `1800` | Time limit per agent call, in seconds. |
| `agent.allow_api_billing` | `false` | Pass API keys to the agent (bills the API). |
| `agent.options` | `{}` | Backend options (section 6); for `stub`, `proposals`. |
| `rounds` | (required) | Number of rounds. |
| `slots` | (required) | Agent calls per round. |
| `roles` | see below | One role per slot, e.g. `[explore, explore, refine_best]`. |
| `split` | `{visible: 0.6, hidden: 0.2, lockbox: 0.2, seed: 1, lockbox_seed: 0}` | How groups are split (below). |
| `model_timeout_s` | `600` | Time limit for fitting and scoring one candidate, in seconds. Seeds have none. |
| `duplicate_tolerance` | `0.001` | A candidate whose held-out log-probabilities differ from a zoo model's by less than this (nats per trial, on average) is a duplicate. |
| `budget_usd` | `null` | Spending cap across agent calls (section 6). |
| `max_call_usd` | `null` | The most one call may cost; required with a budget and a real agent. |
| `prices` | `{}` | Prices for models not built in, in USD per million tokens: `{model: {input_per_m: ..., output_per_m: ...}}`, plus optional `cache_read_per_m` and `cache_write_per_m`. |
| `sandbox` | `true` | Run model code and agents in the OS sandbox. |
| `allow_agent_network_on_macos` | `false` | Allow real agents on macOS. |
| `selection_rule` | `best` | How the winner is picked: `best` (highest hidden score), `one_se` (the simplest model within `parsimony_k` standard errors of the best) or `penalized` (highest score after `complexity_penalty`). |
| `parsimony_k` | `1.0` | Width of the `one_se` rule, in standard errors. |
| `complexity_penalty` | all weights `0` | `halstead_weight`, `line_weight`, `ast_weight`, `param_weight` for the `penalized` rule. |
| `acceptance.policy` | `all_valid` | Extra admission rule: `all_valid` (none), `within_se`, `beats_incumbent_or_simpler` or `pareto_frontier`. |
| `acceptance.max_gap_se` | `2.0` | For `within_se` and `beats_incumbent_or_simpler`: how far below the best a candidate may score, in standard errors. |
| `acceptance.min_improvement_se` | `1.0` | For `beats_incumbent_or_simpler`: how much better than the best a candidate must score, in standard errors. |
| `no_hand_set_numbers` | `false` | Reject agent models that hard-code decimal numbers outside `PARAMS` (a heuristic). |
| `fit_cache` | `true` | Reuse the fit of an identical model file instead of fitting it again. |
| `parallel_slots` | `true` | Run a round's slots at the same time. |
| `critic.enabled` | `false` | Turn on the critic (`predictive` and `torch_distribution` only). |
| `critic.n_replicates` | `200` | Datasets simulated from the best model. |
| `critic.n_bootstrap` | `200` | Bootstrap resamples (by group) of the visible data. |
| `critic.top_misfits` | `5` | How many misfits go into the proposer prompts. |
| `critic.per_stat_timeout_s` | `2.0` | Seconds each statistic gets in total. Raise it for large responses such as embeddings. |

**Roles.** Without `roles`, one slot explores; two slots are `explore` and `refine_best`; three
or more are all `explore` except the last two, `refine_best` and `refine_other`. A custom role
is a mapping: `{name: contrast, prompt: "Propose a model that ...", target: best}`, where
`target` is `none`, `best`, `other` or `lens`.

**Splits.** The default `hash` strategy assigns each group by a hash of its id, so the fractions
hold on average, not exactly (the toy gets 24/6/10 of 40 stimuli). Adding groups later never
moves an existing one. `stratify_by: <column>` checks that the column is constant within every
group, but does not change any group's split; to guarantee each stratum appears in every split,
use one of the two other strategies, which let you choose:

```yaml
split: {strategy: column, column: split}   # a column holding visible, hidden or lockbox
split: {strategy: values, by: session, hidden_values: [3], lockbox_values: [4]}   # the rest is visible
```

With `values`, you can also list `visible_values`; then every value of the column must be listed
somewhere, and an unlisted one is an error. Every listed value must occur in the data (values
are compared as text, so `1` does not match `1.0`). Any column a split reads must be constant
within each group.

**Seeds and the lockbox.** `split.seed` changes the visible/hidden split. `lockbox_seed`
changes the lockbox. Runs that differ only in `seed` share one lockbox.

## 8. Reading the outputs

The run directory holds everything. The most useful files:

| Path | What it holds |
|---|---|
| `run.log` | A timestamped, human-readable log: each seed, call, admission, rejection and round. |
| `run.json` | The resolved config, data hash, code version, split sizes and spend. |
| `config.yaml`, `task.md` | Copies of the config and the task description as the run began. |
| `split.json` | Which group went to which split. |
| `ledger.jsonl` | One line per seed or candidate attempt: outcome, reason, hypothesis, hidden score and complexity. |
| `zoo/<entry>/` | An admitted model: `model.py`, `fit.json` (parameters and per-trial scores) and `origin.json` (which round, slot and role made it). |
| `rounds/round_RRR/slot_N/` | One agent call: `prompt.md`, `agent.json` (its outcome), `evaluation.json` (the gate result), `workspace/` (what the agent saw and wrote) and `repair/` if there was one. Real agents also leave `agent.jsonl`, the tool's full output. |
| `rounds/round_RRR/critic/` | The critic's prompt, statistics and `critiques.md` (a table of misfits). |
| `rounds/round_RRR/round_complete.json` | The round's admissions, rejections and ranking. |
| `token_usage.jsonl` | One line per agent call: tokens and cost. |
| `final/selection.json` | The winner and the final ranking on the hidden data. |
| `final/lockbox.json` | Every zoo model's lockbox score. |

Entry ids tell you where a model came from: `seed__logistic_x` is a seed, and
`round_001__slot_0` came from round 1, slot 0.

In the ranking (in `report` and `selection.json`), `score` is the hidden log-likelihood, `gap`
is how far each model falls below the best, and `gap SE` is the standard error of that gap,
clustered by group. A gap smaller than about two standard errors is not a clear difference.
`n_params` and `ast_nodes` (the size of the model's code) measure complexity.

## 9. Resuming and starting over

Run the same `run` command again to resume a run that stopped (Ctrl-C, a crash, an account
limit, a cluster time limit). Finished rounds are kept. An unfinished round is redone, but an
agent call that had already finished is not made again. A finished run prints its result again
without re-scoring the lockbox.

A run refuses to resume if anything that could change its results has changed: the config
(comments and formatting do not count), the data, the task code, or the harness code (including
uncommitted edits and new files in the harness checkout).
The error ends with "use a new run_dir". To start over, delete the run directory or point
`run_dir` somewhere new.

You can also start a run from Python:

```python
from auto_psych_harness.config import load_config
from auto_psych_harness.loop import run

result = run(load_config("examples/toy_binary/config.yaml"))
```

Model code runs in separate processes started fresh, so the script needs no
`if __name__ == "__main__":` guard (keep one if your script starts processes of its own).

## 10. Troubleshooting

**`[FAIL] task and splits: ... group column 'participant' not found in data`.** The task's
`group_column` (or `response_column`) does not match a column in your data. Fix `task.py`.

**`my_task: 1 of 600 trials have a response that the bernoulli family cannot score for their
context (for example np.int64(2) in subject_id s00) ...`.** Some responses are invalid for the
family (here, a 2 in a 0/1 column). The count covers all three splits, and the message names your
response column (here `response`). Drop or fix those trials in
`load_data()`, or pick another family.

**`[FAIL] seed__...: KeyError raised in ...`.** The seed reads a context key that does not
exist, or raises some other error. The message gives the file and line. To see what a context
holds, build one for the first few trials:

```sh
uv run python -c "
from auto_psych_harness.task import load_task
task = load_task('../my_task/task.py')
data = task.load_data()
print(task.context(data.head(3), data.head(0)))"
```

**`[FAIL] task and splits: 3 groups at fractions (0.6, 0.2, 0.2) leave ['hidden', 'lockbox']
empty`.** There are too few groups for every split to get one. Use more groups (a finer
`group_column`, if that makes sense for your design), change the fractions under `split`, or
choose each group's split yourself with the `column` or `values` strategy (section 7).

**`was started under a different config; use a new run_dir`** (or "different code commit").
You changed the config or the code after the run started. Use a new `run_dir`, or undo the
change. Even an edit to these docs in the harness checkout counts as a code change.

**`agent backend 'claude_code' on macOS: the sandbox cannot block network ...`.** Real agents
belong on Linux. For a deliberate test on macOS, set `allow_agent_network_on_macos: true`.

**`budget_usd is set but max_call_usd is not`.** Set `max_call_usd` too (section 6).

**`init FAILED: target directory ... is not empty`.** Pick a new folder or pass `--force`.

**`[FAIL] sandbox`.** On Linux, install bubblewrap (`bwrap`) and check that user namespaces are
allowed. `sandbox: false` turns the sandbox off; only do this for local tests with stub agents.

**A candidate is rejected as a duplicate.** Its held-out predictions match a zoo model's to
within `duplicate_tolerance`. This is the gate working: the model adds nothing new.

**Many candidates are rejected.** Read the reasons with `report`, then open the slot's
`prompt.md` and `workspace/` to see what the agent was given and what it wrote.

## 11. The examples

- `examples/toy_binary/`: synthetic yes/no choices from a known model, with stub agents. The
  quickstart. `config_critic.yaml` runs it with a stub critic.
- `examples/refbank/`: RefBank reference games. Three tasks: the listener's choice, the
  message's length, and the speaker's message (as a sentence embedding). Synthetic fixtures run
  without the real data; its [README](../examples/refbank/README.md) is written for new users.
- `examples/number_game/`: the number game (people see example numbers, such as 16 and 8, and
  judge which other numbers fit the same concept), ported from the auto-psych project. Its
  three literature seeds were checked against the original PyMC models; it is fitted with
  `numpyro_nuts`. The real data are not included; a synthetic dataset is.
- `examples/game_of_24/`: the Game of 24 (combine four numbers to make 24), from think-aloud
  recordings of people solving it, one trial per search step, under the `sequential_step`
  contract. `config_synthetic.yaml` runs it on synthetic data. Its
  [README](../examples/game_of_24/README.md) says where the real data come from and how to check
  that the port matches the original think-aloud code.

## 12. What is built

- Contracts: `predictive`; `torch_distribution` (allowlisted PyTorch distributions, sent between
  processes as JSON plus a binary buffer, never pickled); `sequential_step` (step-by-step
  action models; the harness adds a small chance of a random action and tracks any hidden state
  the model assumes, and predicts held-out steps one at a time).
  A `pymc_full` contract is designed but not built.
- Families: `bernoulli`, `categorical_varying`, `poisson`, `negative_binomial`,
  `sequential_action`, `sequential_step`, `torch_distribution`, or a task's own (named
  `module:attribute`).
- Fitters: `mle`, `jax_mle`, `numpyro_nuts` (for `predictive`), `torch_mle`
  (for `torch_distribution`), `jax_mle_screened` (many short starts on a subset of the data,
  then the best ones run to the end; for `sequential_step`).
- Task adapters `BaseTask` and `TabularTask` (CSV, Parquet, JSONL), and task options passed to
  `make_task`.
- Model workers that fit on visible data and predict held-out trials step by step, in the OS
  sandbox (`bwrap` on Linux, Seatbelt on macOS).
- Agent backends `claude_code`, `codex`, `agy` and `opencode`, sandboxed, with usage limits,
  token spend and an optional budget; subscription logins by default.
- Resume, a run manifest with the code commit, `run.log`, provenance copies of the config and
  task description, and a lockbox scored once.
- Selection rules `best`, `one_se` and `penalized`; acceptance policies; code complexity
  measures; an optional ban on hand-set numbers; a fit cache; parallel slots; slot roles.
- An optional critic stage before each round.
- The commands `init` (a scaffold, with optional agent help: `--agent claude_code`), `check`,
  `run`, `check-model`, `status` and `report`.
