# Initialize a task for auto-psych-harness

You are setting up a new cognitive-modeling task in `$target` for `auto-psych-harness`.
A deterministic scaffold is already in place; inspect the data and refine the task adapter,
description, baseline seed model(s), and run config so `auto-psych-harness check` passes cleanly.

## Target configuration

- Task name: `$task_name`
- Task type: `$task_mode`
- Group column: `$group_column`
- Response column: `$response_column`
- Response family: `$family`
- Model contract: `$contract`
- Fitter: `$fitter`
- Data: `$data_info`

## Files in your workspace

- `data/`: raw data file(s) for this task.
- `task.py`: task adapter defining `TASK` (subclassing `TabularTask` or `BaseTask`). Never read data
  when `task.py` is imported — only inside `load_data()`.
- `description.md`: clear Markdown description of the task as participants experienced it,
  including column meanings and response definition.
- `seeds/$contract/`: baseline seed model(s) implementing the `$contract` contract for `$family`.
- `config.yaml`: run configuration pointing to `task.py` and `seeds/$contract/`.

## Steps

1. Inspect the data file(s) in `data/` to verify column names, data types, missing values,
   excluded/timed-out trials, grouping structure (`group_column`), and trial ordering
   (`order_column`).
2. Update `task.py` (`load_data()`, `context(rows, history)`, `drop_na`, `filter_fn`,
   `feature_columns`, `response_derived_columns`, `order_column`, and optional `lenses_path`)
   so it cleanly models the dataset without reading data at import time.
3. Update `description.md` so cognitive-modeling agents understand the experimental design and
   every field in `context`.
4. Ensure at least one valid baseline seed model exists in `seeds/$contract/` and fits cleanly.
5. Verify everything passes by running:

    auto-psych-harness check --config config.yaml

$contract_fragment
