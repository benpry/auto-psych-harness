# auto-psych-harness

The harness lets coding agents search for cognitive models of a fixed behavioral dataset.

You give it a dataset and a few starting models. In each round, agents (Claude Code, Codex and
others) read the data they are allowed to see and write new candidate models as Python files.
The harness fits each candidate and scores it on data the agents never see. It admits or rejects
the candidate through a series of checks ("gates") and ranks every admitted model. After the
last round it picks a winner and scores every model, once, on a final held-back set of data
(the "lockbox").

The harness, not the agents, controls the data split, the fitting and the scoring. Agents are
only given the data they may see, and agents and model code run in an OS sandbox that blocks
the rest.

## Install

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). Clone this repository, then, from
its top folder:

```sh
uv sync
```

This installs the harness and everything the examples need (JAX, NumPyro and PyTorch included).
Run every command below from the same folder.

## Quickstart

The toy example (`examples/toy_binary/`) is a synthetic yes/no task: 25 people each judge 40
stimuli, which differ on two features, `x` and `z`. It comes with two starting models and
scripted "stub" agents, so it runs in under a minute with no AI account and no cost.

**1. Check the setup.** `check` tests the sandbox, loads the task, splits the data and fits the
starting models. It writes nothing.

```sh
uv run auto-psych-harness check --config examples/toy_binary/config.yaml
```

```
[PASS] sandbox (sandbox-exec on darwin): ok
[PASS] task and splits: toy_binary, 600 visible trials, every response valid for bernoulli
[PASS] seed__bias: hidden log-likelihood -101.80
[PASS] seed__logistic_x: hidden log-likelihood -130.89
PASS
```

**2. Run it.** In a terminal, `run` shows a summary of the config and asks `Proceed? [y/N]`
(add `--yes` to skip the question).

```sh
uv run auto-psych-harness run --config examples/toy_binary/config.yaml
```

The stub agents propose three models in round 1: the model that generated the data, a copy of
a starting model, and a broken file. Only the first is admitted. In round 2 they write nothing,
so those slots are logged as rejections ("the agent wrote no model.py"). Each rejected slot also
gets one repair call, so the report lists 10 rejections; that is expected.
At the end, `run` prints the winner, the ranking and the lockbox scores as JSON.

**3. Look at the result.** `status` gives a five-line summary, and `report` a Markdown report.

```sh
uv run auto-psych-harness status --config examples/toy_binary/config.yaml
uv run auto-psych-harness report --config examples/toy_binary/config.yaml
```

```
run: .../examples/toy_binary/runs/toy (exploratory; task toy_binary)
rounds complete: 2/2
zoo: 3 entries; leader: round_001__slot_0 (best rule)
spend: $0.0000 over 11 calls (budget: None)
lockbox scored: yes
```

`exploratory` is the run's `label` from its config: `exploratory` or `confirmatory`.

**4. Read the output.** Everything is in the run directory, `examples/toy_binary/runs/toy/`:

- `run.log`: a readable, timestamped log of what happened.
- `zoo/`: every admitted model (`model.py`) with its fitted parameters and scores (`fit.json`).
- `ledger.jsonl`: one line per attempt, admitted or rejected, with the reason.
- `rounds/round_001/slot_0/`: what one agent call got (`prompt.md`, `workspace/`) and did.
- `final/selection.json` and `final/lockbox.json`: the winner and the lockbox scores.

Scores are log-likelihoods summed over trials, so higher (closer to 0) is better. Here the
true model, `round_001__slot_0`, wins on the hidden data (-91.32) and on the lockbox (-94.89).
Compare models within one split only: the hidden and lockbox splits hold different numbers of
trials.

Running the same command again resumes the run; a finished run just prints its result again.
To start over, delete the run directory or set a new `run_dir` in the config.

## Next steps

- [docs/guide.md](docs/guide.md): the user guide. Key ideas, setting up your own task, writing
  starting models, running real agents, all the config options and troubleshooting.
- [examples/refbank/README.md](examples/refbank/README.md): RefBank reference games, a
  real-data example with its own walkthrough.
- [docs/design.md](docs/design.md): the full design and every interface.
- [docs/sandbox.md](docs/sandbox.md): what the sandbox isolates on Linux and macOS.

## For developers

Read `AGENTS.md` first. Run the fast tests after every change and the whole suite (about 40
minutes) before a merge:

```sh
uv run pytest -m "not slow"
uv run pytest
```
