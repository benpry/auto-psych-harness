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
- Python 3.12, managed with uv: `uv sync`. Run the fast suite, `uv run pytest -m "not slow"` (742
  tests, about 20 s), after every change, and the whole suite, `uv run pytest` (311 more tests, about
  40 min), before committing a change to the worker, loop, sandbox, CLI or fitters, and before a
  merge. Mark any new test that spawns a process (a model worker, the sandbox, a CLI, git), runs the
  loop or runs MCMC `@pytest.mark.slow`.
- Don't edit the worktree while the slow suite runs: `code_commit` hashes a dirty tree, so resume
  tests that start before an edit refuse to resume after it.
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
  `config.py`, `loop.py` (the engine), `worker.py` (the model worker), `split.py`, `ranking.py`,
  `zoo.py`, `ledger.py`, `records.py`, `attribution.py`, `prompts/`, `cli.py`, and `runtime/`
  (sandbox, CLI agents, limits, spend, provenance).
- `examples/toy_binary/`: the toy task, also the end-to-end test fixture.
- `examples/refbank/`: RefBank listener choice, message length and the speaker task (utterance
  embeddings, optional CLIP image embeddings; embeddings cached by `data_gen/embed_speaker.py`)
  from a local Redivis export, with synthetic fixtures in the real schema; its README is for
  outside users.
- `examples/number_game/`: a reference port of auto-psych's number game (seeds checked against the
  PyMC originals); its real data are git-ignored, and a synthetic fixture runs in tests.
- `examples/game_of_24/`: think-aloud's Game of 24 (`sequential_step`); real data stay out of git (its README).
- `tests/`: `tests/tasks/` holds test tasks (`local_code` keeps code beside `task.py` and a
  dataclass context; `refbank_mini` is RefBank-shaped), `tests/models/` adversarial models.
- `docs/design.md` is the current design; `docs/sandbox.md` the sandbox; `docs/guide.md` the user
  guide (README.md holds the quickstart); `LOG.md` the history.
