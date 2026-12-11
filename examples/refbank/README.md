# RefBank: listener choices in iterated reference games

This example runs the harness on [RefBank](https://refbank.github.io/). The task predicts which
image a matcher selects, given the describer's free-text messages, the repetition number and
the game's earlier trials. The task is a probability vector over each trial's options
(`categorical_varying`). Games are the grouping unit: the harness splits whole games into
visible, hidden and lockbox, so no game spans two splits. A second task predicts the
describer's message length, a word count (`negative_binomial`).

No RefBank data ship with this repository. You download the tables yourself, with your own
Redivis access. A synthetic fixture with the same schema (`task/fixture/`) lets you try
everything first.

## Layout

```
examples/refbank/
  config.yaml            listener choice on your data (task/data/), seeds only, stub agent
  config_fixture.yaml    listener choice on the synthetic fixture, with two stub proposals
  config_length.yaml, config_length_fixture.yaml   the same for message length (seeds only)
  data_gen/make_fixture.py   makes task/fixture/ (outside the task directory, never shown to agents)
  proposals/             the stub proposals used by config_fixture.yaml
  task/                  the task directory (blocked from agents and model workers)
    refbank_data.py      the loader of a local export (task code: agents can read it)
    refbank_task.py      the listener and message-length tasks (task code)
    task.py, task_fixture.py                 listener TASK on task/data/ or task/fixture/
    task_length.py, task_length_fixture.py   message-length TASK on task/data/ or task/fixture/
    description_<kind>.md, lenses_<kind>.md, seeds/<kind>/predictive/   (kind: listener, length)
    fixture/             synthetic trials.csv, selections.csv, messages.csv
    data/                your export goes here (gitignored)
```

## 1. Get the data from Redivis

RefBank lives in the Redivis organization `datapages`, in the dataset `refbank`. You need a
Redivis account with access to it. The loader reads three tables: `trials`, `selections` and
`messages` (the message-length task needs only `trials` and `messages`). Never commit them.

**Licence.** The RefBank data are released under CC BY-NC: attribution required,
non-commercial use only. Check the terms on the Redivis dataset page and cite the datasets you
use (the `datasets` table has `full_cite` for each).

**Python**, with the [Redivis client](https://docs.redivis.com/api/client-libraries/redivis-python/getting-started)
(`pip install redivis`). The client asks you to authorize it in a browser the first time. On a
server, generate an API token in your Redivis settings and `export REDIVIS_API_TOKEN=...`
instead (treat it like a password):

Run these from the repository's root. `refbank:2zy7` is the dataset reference `refbankr` uses.

```python
from pathlib import Path
import redivis

out = Path("examples/refbank/task/data")
out.mkdir(parents=True, exist_ok=True)
dataset = redivis.organization("datapages").dataset("refbank:2zy7")
for name in ("trials", "selections", "messages"):
    dataset.table(name).to_pandas_dataframe().to_csv(out / f"{name}.csv", index=False)
```

**R**, with [`refbankr`](https://github.com/refbank/refbankr) or the `redivis` package directly:

```r
out <- "examples/refbank/task/data"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
ds <- redivis::redivis$organization("datapages")$dataset("refbank:2zy7")
for (name in c("trials", "selections", "messages")) {
  readr::write_csv(ds$table(name)$to_tibble(), file.path(out, paste0(name, ".csv")))
}
```

Exporting the same three tables as CSV or Parquet from the Redivis web interface also works.

## 2. Put it in `task/data/`

```
examples/refbank/task/data/trials.csv       (or .parquet)
examples/refbank/task/data/selections.csv   (or choices.csv / .parquet)
examples/refbank/task/data/messages.csv     (or .parquet)
```

Parquet needs `pyarrow`: `uv sync --extra parquet`. Keep the data inside `task/`. The sandbox
blocks the task directory, so agents and model workers cannot read it.

**Names the loader accepts.** The export (written by `refbank-import`, read by `refbankr`) and
the [codebook](https://docs.google.com/spreadsheets/d/18HW1tlVA9USzpaNXZzu2bdfaRNwWdwuOGvgbqSEUbk0)
disagree on some names. Either name works, but a table that holds both is an error:

| table | export name (preferred) | codebook name |
|---|---|---|
| choices table | `selections` | `choices` |
| trials | `round_num` | `rep_num` |
| trials | `image_options` (ids joined by `;`) | `option_set` |
| trials | `target_image` | `target` |
| selections | `selected_image` | `choice_id` |
| messages | `message_num` | `message_number` |

The loader needs these columns:
- `trials`: `trial_id`, `game_id`, `room_num`, `trial_num`, `round_num`, `image_options`,
  `target_image`, `describer`, and optionally `exclude`;
- `selections`: `trial_id`, `player_id`, `selected_image`, `time_stamp`;
- `messages`: `trial_id`, `role`, `text`, `message_num`, `time_stamp`, and optionally
  `message_irrelevant`.

It ignores other columns. It stops with an error that names the file for any of these: a
missing table or column; a repeated `trial_id`; two trials at one (`game_id`, `room_num`,
`trial_num`); or a target or choice outside its trial's options. It never downloads
anything and needs no token.

**What the loader keeps.** For the listener task it returns one row per listener choice. It
drops choices of excluded trials (`exclude` true) and choices recorded as `timed_out` or `unk`
(an unrecorded wrong choice). For the message-length task it returns one row per trial: the
number of whitespace-separated words in the describer's messages, leaving out those marked
`message_irrelevant`. It drops excluded trials and trials with no such message. Its tables use
the codebook's names: `rep_num`, `option_set`, `target`, `choice_id`. Each task's context is
described in `task/description_<kind>.md`.

**Only messages sent before the choice.** A listener trial's context holds only the messages
whose `time_stamp` is earlier than every selection of that trial. Chat after a choice, such as
"no, the other one" or a co-matcher's "got it", can reveal the outcome. Those messages appear
only in later trials' history.

**This refuses the full real export as it stands.** `validate.R` requires the `time_stamp`
columns but allows missing values, and several datasets lack them:
- `hawkins2023_frompartners`: every time stamp is missing;
- `hawkins2021_respect`: selection times are missing, except for timed-out choices;
- `bangerter2000_reuse`: time stamps are missing;
- `dale2011_tangram`: message times are missing.

There are two options today:
- **The default, `untimed_messages="error"`.** The loader stops and names the trials. You then
  drop those datasets from your export, and lose their data.
- **`ListenerTask(..., untimed_messages="omit")` in `task/task.py`.** The context shows no
  message whose timing is unknown. Those datasets stay, but their listeners get no current-trial
  messages at all. Their history still has all messages.

Whether a fallback such as `message_num` order should be trusted is an open question (below).

**History is per game, across rooms.** Some designs run several rooms of one game in parallel.
They share trial numbers, and players can change rooms between stages. A trial's history
therefore holds every earlier trial of its game, from every room, each with its `room_num` and
`describer`. Trials of other rooms at the same trial number count as simultaneous and stay
out. The split unit is still the game.

## 3. Check, then run

```sh
uv sync
# the synthetic fixture: no data or token needed
uv run auto-psych-harness check --config examples/refbank/config_fixture.yaml
uv run auto-psych-harness run --config examples/refbank/config_fixture.yaml      # stub agents; writes runs/fixture
uv run auto-psych-harness report --config examples/refbank/config_fixture.yaml
# your data
uv run auto-psych-harness check --config examples/refbank/config.yaml
uv run auto-psych-harness run --config examples/refbank/config.yaml              # seeds only; writes runs/listener
# message length: config_length_fixture.yaml and config_length.yaml, the same way
```

`check` loads the data, checks the splits and fits every seed in the sandbox. It writes
nothing. Without data in `task/data/`, it fails with a pointer back to this file.

**A real search** replaces `agent: {backend: stub}` in `config.yaml` with a real backend, a
model and a budget (commented in the file). See the main README for the backends. Run real
agents on Linux: on macOS the sandbox cannot cut an agent's network, so the harness refuses
unless you opt in (`allow_agent_network_on_macos`).

## Seeds

The seeds cite their sources in their docstrings. Listener choice (`task/seeds/listener/predictive/`):

- `chance`: uniform over the options. No parameters.
- `accuracy_by_rep`: the target's log-odds grow linearly in `log(rep_num)`, and the remaining
  probability is spread evenly over the other options. A descriptive convention-formation
  baseline (Clark & Wilkes-Gibbs 1986; Hawkins, Frank & Goodman 2020).
- `lexical_entrainment`: options whose earlier descriptions in the game share content words with
  the current description get more weight. It does not read the target. Based on conceptual
  pacts (Brennan & Clark 1996).

Message length (`task/seeds/length/predictive/`):

- `constant_length`: one expected word count for every trial.
- `rep_decay`: the expected count is a power law of `rep_num`, so descriptions shorten across
  repetitions (Krauss & Weinheimer 1964; Clark & Wilkes-Gibbs 1986; Hawkins, Frank & Goodman 2020).

## Known limits

- **Dropping `unk` biases accuracy upward.** In the schema, `unk` marks a choice that was wrong
  but whose image went unrecorded, so every `unk` is an error. Dropping them removes only
  errors. In a dataset that never recorded which wrong image was chosen, every kept choice is
  correct. Check the share of `unk` per dataset before trusting accuracy there.
- **Dropped choices are predicted by nobody.** Timed-out, `unk` and excluded choices are not
  rows. Their trials stay in later trials' history, with all their messages and
  `choice_id: None` (outcome unknown).
- **An open design choice: the target is in the context.** Models may condition on the image
  the describer was describing. With the target known, the task is mostly predicting whether
  the choice is correct, and which wrong image is chosen when it is not. A model of a listener
  who never learns the target should ignore it. Whether to keep it is Ben's decision.
- **An open design choice: datasets without time stamps.** See "Only messages sent before the
  choice" above. As it stands, those datasets are either dropped or shown without current-trial
  messages. Whether to fall back on another order (such as `message_num`), and how much leakage
  risk to accept, is Ben's decision.
- **Not modelled yet.** The `conditions` table is not joined, so feedback, modality, group size
  and population are not in the context. `order_match` datasets ("order" tasks) are not told
  apart from "match" tasks. `simulate` is not implemented (the harness does not use it yet).
- **Image ids carry no image content.** Without image features, first-repetition descriptions
  cannot be matched to images except through the target.
- **Speed.** On a 33,000-choice synthetic export, loading takes about 1 s, building the context
  about 1 s, and fitting a seed with `mle` 4 to 7 s. The seeds are plain Python loops.
- **Embeddings (`torch_distribution` contract).** Continuous models of message embeddings are
  possible (`tests/tasks/refbank_embeddings` is a synthetic stand-in). Two caps apply, per
  `docs/design.md`:
  - **Element cap.** `max_dist_elements` caps the elements one reply's distributions may span.
    The default is 2^22, about 5,400 trials of 768-dimensional embeddings. The run refuses to
    open, naming the value to set, if the data need more. For example, 20,000 trials at 768
    dimensions need `max_dist_elements: 15360000`, about 0.6 GB at peak.
  - **Byte cap.** The worker also caps a reply's buffer, whatever the element cap
    (`dist_binary_cap`: the larger of 64 MiB and 4,096 floats per trial and draw, at most
    512 MiB). A 768-dimensional `Normal` with full `loc` and `scale` tops out near 43,000
    trials per reply for an MLE fit, or about 218 at 200 posterior draws. The run-open check
    does not cover this byte cap.
  - **Repeats.** Exact message repeats are an open problem: a model that predicts a repeat can
    pin its scale at `min_scale` and dominate the ranking.
- **Platforms.** On macOS, use the sandbox for development and stub agents only (`docs/sandbox.md`).
