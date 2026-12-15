# auto-psych-harness

A harness for agent-driven cognitive modeling on a fixed dataset. Coding agents propose candidate
models as Python files. The harness fits each one, scores it on held-out groups, admits or rejects
it through gates, and ranks the zoo, for a set number of rounds. At the end it scores a lockbox
once.

The task, the model contract, the fitter and the agent backend are plug-ins chosen in each run's
config. See `docs/design.md` for the interfaces.

**Status: steps 1 to 5 of the build plan are built.**
What exists:

- the `predictive` contract; the families `bernoulli`, `categorical_varying`, `poisson`,
  `negative_binomial` and `sequential_action` (or a task's own, named `module:attribute`); the
  fitters `mle`, `jax_mle` and `numpyro_nuts`;
- the `torch_distribution` contract (allowlisted PyTorch distributions across a pickle-free JSON
  schema + float64 binary wire protocol), its family `torch_distribution`, and its fitter
  `torch_mle`;
- the `sequential_step` contract (think-aloud's `step_prob`, with the harness's lapse, latent
  filter and step-by-step held-out prediction), its family `sequential_step` and its fitter
  `jax_mle_screened` (think-aloud's screened multistart);
- `BaseTask` and `TabularTask` adapters in `task.py` (lazy CSV/Parquet/JSONL loading, `description_path`,
  `seeds_dir`, `lenses_path`), plus optional `task: {path, ...options}` config mappings (`make_task`);
- model workers that fit on visible data and predict held-out trials step by step, in the OS
  sandbox (`bwrap` on Linux, Seatbelt on macOS); see `docs/sandbox.md`;
- the agent backends `claude_code`, `codex`, `agy` and `opencode`, sandboxed, with usage limits,
  token spend and an optional budget, and the `stub` backend for tests. Agents use subscription
  logins only, never API billing, unless the config sets `agent: {allow_api_billing: true}`
  (`opencode` needs it); on subscriptions, spend and budgets count API-equivalent usage, not
  charges (`docs/sandbox.md`);
- resume, a run manifest with the code commit, `run.log` (human-readable UTC progress log),
  `config.yaml`/`task.md` provenance snapshots in `run_dir/`, and a lockbox scored once;
- the selection rules `best` and `one_se`, active-code complexity, an optional no-hand-set-numbers
  gate, a fit cache and parallel slots;
- an optional critic stage before each round (`critic: {enabled: true}`): a critic agent writes
  test statistics, the harness scores them against replicates of the best model on the visible
  data, and the largest misfits go into the proposer prompts;
- the commands `init` (deterministic scaffold + optional agent onboarding), `check`, `run` (with
  interactive TTY confirmation and `--yes`), `check-model`, `status` and `report`.

The `pymc_full` contract is a design only (`docs/design.md`).

## Try it

```sh
uv sync
uv run auto-psych-harness check --config examples/toy_binary/config.yaml    # sandbox, task, splits, seeds; writes nothing
uv run auto-psych-harness run --config examples/toy_binary/config.yaml      # writes examples/toy_binary/runs/toy
uv run auto-psych-harness status --config examples/toy_binary/config.yaml   # or report, for a Markdown summary
uv run pytest -m "not slow"   # the fast suite: 742 tests in about 20 s
uv run pytest                 # everything: 311 more tests, about 40 min (model workers, the sandbox, the CLI, the loop and MCMC)
```

The toy task (`examples/toy_binary/`) has synthetic binary choices generated from a known model,
two seed models, and stub proposals: the true model (admitted), a duplicate of a seed and a broken
model (both rejected). `config_critic.yaml` runs it with the critic on and a stub critic
(`critic_stats/`) whose statistics show that the seeds ignore the feature `z`.

**Reference ports.** `examples/number_game/` ports auto-psych's number game: three literature
seeds checked against the PyMC originals (pointwise likelihood and held-out score), fitted with
`numpyro_nuts`. Its participant data are not in the repository; its README says where to get them
and how to run it on its synthetic fixture.

`examples/game_of_24/` ports think-aloud's Game-of-24 task (people's think-aloud search traces,
one trial per action) and its seven seed models under the `sequential_step` contract.
`config_synthetic.yaml` runs it on a synthetic fixture with stub agents; the real traces are not
in the repository (its README says where they come from and how to check parity with
think-aloud).

**Real agents.** Replace a config's `agent: {backend: stub}` with a real backend and model, for
example `agent: {backend: claude_code, model: claude-sonnet-5-5, timeout_s: 1800}`, and set
`budget_usd` and `max_call_usd` (`MODEL_PRICES` in `runtime/spend.py` prices current Claude
models and Claude Code's aliases such as `sonnet`). Run real agents on Linux (`docs/sandbox.md`).
For `claude_code` runs that may last hours, set `CLAUDE_CODE_OAUTH_TOKEN` from
`claude setup-token` (a subscription token): the stored login's access token lasts about 8 h and
cannot be refreshed from inside the sandbox (`docs/sandbox.md`, "Long runs with `claude_code`").

**Calling `run()` from a script.** Model workers are fresh interpreters started as
`python -m auto_psych_harness.worker`, not `multiprocessing` children, so they never re-import
your script: it works without an `if __name__ == "__main__":` guard. Keep the guard anyway if
your script starts processes of its own, or if it may be imported.

## A new task

Run `uv run auto-psych-harness init --target my_task --data data.csv` to scaffold `task.py`
(subclassing `TabularTask` or `BaseTask`), `description.md`, `seeds/<contract>/baseline.py`, and
`config.yaml` (pass `--agent <backend>` for agent-assisted setup), or copy `examples/toy_binary/`
to start. See `src/auto_psych_harness/task.py` for the full `Task` protocol.
`examples/refbank/` is a real-data example: a loader of a local RefBank export, listener-choice,
message-length and speaker (utterance-embedding) tasks, and synthetic fixtures (see its README).

- Modules beside `task.py` (a family named `module:attribute`, helpers) import by name. Model
  workers and agents never see the task directory; they get a copy of the task code: `task.py`,
  the family's module if it sits beside it, and the modules beside it that these import with an
  `import` statement. **Anything copied as task code is visible to agents**, so task code must not
  encode the data or the true model; keep scripts such as a data generator out of the task
  directory's top level (the toy keeps its generator in `data_gen/`), and do not read data when
  `task.py` is imported.
- Do not put `task.py` in a directory that holds the venv (or the harness): the task directory is
  blocked in the sandbox, so the interpreter would become unreadable.
- Contexts may hold instances of classes the task defines.
- Every response must be valid for the task's family (a choice within its trial's option set, a
  count ≥ 0); the run stops with a `TaskError` otherwise. Drop trials you do not model (timed-out
  choices, say) in `load_data()`.
