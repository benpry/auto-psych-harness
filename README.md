# auto-psych-harness

A harness for agent-driven cognitive modeling on a fixed dataset. Coding agents propose candidate
models as Python files. The harness fits each one, scores it on held-out groups, admits or rejects
it through gates, and ranks the zoo, for a set number of rounds. At the end it scores a lockbox
once.

The task, the model contract, the fitter and the agent backend are plug-ins chosen in each run's
config. See `docs/design.md` for the interfaces.

**Status: step 1.** Only the `predictive` contract, the `bernoulli` family, an MLE fitter and a
stub agent backend exist. There are no real agent CLIs and no sandbox yet.

## Try it

```sh
uv sync
uv run auto-psych-harness run --config examples/toy_binary/config.yaml   # writes examples/toy_binary/runs/toy
uv run pytest                                                            # ~4 min (each model job spawns a fresh interpreter)
```

The toy task (`examples/toy_binary/`) has synthetic binary choices generated from a known model,
two seed models, and stub proposals: the true model (admitted), a duplicate of a seed and a broken
model (both rejected).

## A new task

Write a `task.py` that defines `TASK` (see `src/auto_psych_harness/task.py`), a `description.md`,
seed models under `seeds/<contract>/`, and a `config.yaml`. Copy `examples/toy_binary/` to start.
