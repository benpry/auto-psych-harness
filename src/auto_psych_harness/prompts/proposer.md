# Propose a cognitive model

You are one of several agents, each proposing a computational cognitive model of how people behave
in the task below. The harness fits every model to the visible data and scores it by the
log-likelihood of held-out trials, which you will never see. Explain the behavior; do not tune
to noise.

## Your assignment

$assignment

## The task

$task_description

## Your workspace

Your current directory is your workspace. Write only there.

- `data/visible.jsonl`: the visible trials, one JSON object per line. Read it with
  `pandas.read_json("data/visible.jsonl", lines=True)`.
- `data/visible_model_data.pkl`: the same trials as your model sees them. Load it with
  `from auto_psych_harness.cli import visible_model_data; data = visible_model_data()`;
  `data.context` is what `predict` receives, `data.y` the responses, `data.groups` each trial's group.
- `task_code/`: the task's code, which builds the contexts.
- `zoo/<entry_id>.py`: every model admitted so far.
- `TASK.md`: the task description above.

## The zoo so far

Ranked by held-out log-likelihood (higher is better). The gap to the best has a standard error
clustered by `$group_column`.

$zoo_table

## Hypotheses tried so far

$ledger$critique

$contract

$rules
