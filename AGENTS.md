# auto-psych-harness: notes for coding agents

A reusable harness for the agent-driven cognitive-modeling inner loop (Ben Prystawski, Princeton).
It unifies loops that exist as separate copies in auto-psych and think-aloud. Its first outside users
are the RefBank developers. Read `docs/design.md` before changing an interface.

## Conventions

- **Test-driven development, strictly red-green.** Write a failing test, run it and see it fail, then
  write the minimum code to pass, then refactor with the tests green. No implementation without a
  failing test first.
- **Simplicity first.** No speculative features, configurability or abstractions for one use. Design
  for what is planned (`docs/design.md`); implement only what the current step needs.
- **Docstrings follow behavior.** Any change to what code does updates its docstrings (and
  `docs/design.md` if an interface changes) in the same change.
- Plots use plotnine. CLIs use tyro. Paths in scripts and tests are relative to the project root via
  pyprojroot (`here(...)`); paths inside a run config resolve against the config file.
- Python 3.12, managed with uv: `uv sync`, `uv run pytest`.
- Every on-disk record carries `schema_version`; writes are atomic (`records.py`).
- A model's failure rejects the candidate; anything else raises `InfrastructureError` and the round
  is not recorded. Never catch a broad exception without attributing it (`attribution.py`).
- Agents must never see hidden or lockbox data. Hide it through the filesystem, never through
  instructions.
- Label every analysis run `exploratory` or `confirmatory` (the run config's `label`).

## Workflow

- Work in a git worktree on a new branch, at `~/worktrees/auto-psych-harness-<branch>`. Never create
  clones or worktrees inside `~/Documents`.
- Append lessons you learn to `LOG.md` (dated, short, abstract).

## Layout

- `src/auto_psych_harness/`: `task.py`, `contracts/`, `families.py`, `fitting.py`, `agents.py`,
  `config.py`, `loop.py` (the engine), `split.py`, `ranking.py`, `zoo.py`, `ledger.py`, `records.py`,
  `attribution.py`, `prompts/`, `cli.py`.
- `examples/toy_binary/`: the toy task, also the end-to-end test fixture.
- `tests/`: the whole suite runs in seconds; keep it that way or mark slow tests.
