# RefBank: listener choices in iterated reference games

This example runs the harness on [RefBank](https://refbank.github.io/). The task predicts which
image a matcher selects, given the describer's free-text messages, the repetition number and
the game's earlier trials. The task is a probability vector over each trial's options
(`categorical_varying`). Games are the grouping unit: the harness splits whole games into
visible, hidden and lockbox, so no game spans two splits. A second task predicts the
describer's message length, a word count (`negative_binomial`). The main modelling task, the
**speaker task**, predicts what the describer says: the sentence embedding of their utterance,
given the game so far and the target image (`torch_distribution`; see "Speaker task" below).

No RefBank data ship with this repository. You download the tables yourself, with your own
Redivis access. A synthetic fixture with the same schema (`task/fixture/`) lets you try
everything first.

## Layout

```
examples/refbank/
  config.yaml            listener choice on your data (task/data/), seeds only, stub agent
  config_fixture.yaml    listener choice on the synthetic fixture, with two stub proposals
  config_length.yaml, config_length_fixture.yaml   the same for message length (seeds only)
  config_speaker[_clip][_fixture].yaml   the speaker task, with or without CLIP, on your data or the fixture
  data_gen/make_fixture.py   makes task/fixture/ (outside the task directory, never shown to agents)
  data_gen/make_speaker_fixture.py   makes task/fixture_speaker/ (tables and synthetic embeddings)
  data_gen/embed_speaker.py  computes and caches the speaker task's embeddings (run once)
  proposals/             the stub proposals used by config_fixture.yaml
  task/                  the task directory (blocked from agents and model workers)
    refbank_data.py      the loader of a local export (task code: agents can read it)
    refbank_task.py      the listener and message-length tasks (task code)
    task.py, task_fixture.py                 listener TASK on task/data/ or task/fixture/
    task_length.py, task_length_fixture.py   message-length TASK on task/data/ or task/fixture/
    refbank_speaker_data.py, refbank_speaker_task.py   the speaker task's loader and task (task code)
    task_speaker[_clip][_fixture].py   speaker TASK on task/data/ or task/fixture_speaker/
    description_<kind>.md, lenses_<kind>.md, seeds/<kind>/<contract>/   (kind: listener, length, speaker)
    fixture/             synthetic trials.csv, selections.csv, messages.csv
    fixture_speaker/     the same tables with some descriptions repeated, plus embeddings/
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

## Speaker task: what the describer says

The main modelling task. On each trial, predict the describer's utterance: all the describer's
messages of the trial, joined in order and embedded as one text by a sentence encoder
(`sentence-transformers/all-mpnet-base-v2`, 768 dimensions, unit length, by default). Matcher
messages are not part of it; they are in the history. A speaker trial is a trial not marked
`exclude` with at least one describer message. Messages marked `message_irrelevant`, and those
sent after the choice, are part of the utterance (no time stamp is read).

**What a model reads** (`task/description_speaker.md`): the current trial's `target`,
`option_set`, `rep_num`, `trial_num`, `room_num` and `describer`, nothing from its messages or
outcome; and every earlier trial of the game (any room, excluded ones too) with its target,
options, all messages with roles, each matcher's choice and whether it was correct, and its
utterance embedding. Models return a `torch.distributions` distribution over the embedding.

**Reference games.** A model in the `torch_distribution` contract fits scalar parameters only,
and a held-out game's context never shows another game's utterances, so a model could not learn
what people usually say about an image. The task therefore sets aside a fifth of the games
(`reference_fraction=0.2`, picked by a hash of `game_id`). They are never predicted, are in no
split, and give each image's mean utterance embedding: `population_mean` per trial, and with the
CLIP option `reference_means` for every reference image. A different fraction is a task option.

**The CLIP option** (`task_speaker_clip.py`, off by default) adds `image_embeddings`: image id ->
CLIP image embedding, for the images in the trials' option sets and the reference images. The
default model is `openai/clip-vit-base-patch32` (ViT-B/32, 512 dimensions). It is what the
RefBank team's own pipelines use (`refbank-computational-model` encodes images with it, and the
KiloGram-fine-tuned encoder in `refbank-import` starts from it), so embeddings compare with
theirs; it runs quickly on a CPU, and 512 dimensions keep contexts small. ViT-L/14
(`openai/clip-vit-large-patch14`) is the stronger choice if image detail matters: pass
`--clip-model` to the CLI and `image_model=` to the task. To an off-the-shelf CLIP the
tangrams look alike (cosine similarities 0.86 to 0.97 among the 12 tangrams of Hawkins et al.,
2020).

### 1. Compute the embeddings (once)

The task never runs a model. `data_gen/embed_speaker.py` embeds every speaker trial's utterance
(and, with `--clip`, every image that has a file) and caches them in
`task/data/embeddings/<kind>__<model>.npz`. It downloads public model weights on first use and
needs the `refbank-embeddings` extra:

```sh
uv run --extra refbank-embeddings python examples/refbank/data_gen/embed_speaker.py
uv run --extra refbank-embeddings python examples/refbank/data_gen/embed_speaker.py --datasets hawkins2020_characterizing
```

It prints the number of speaker trials per dataset and the exact-repeat rate (below). The task
checks that each cached text still equals the trial's utterance and stops if the export changed.

**Images.** The Redivis tables hold image ids, not image files. RefBank's image files are in the
public GitHub repository [`refbank/refbank-import`](https://github.com/refbank/refbank-import),
in `image_data/images/` (808 files: KiloGram tangram SVGs and some PNG and JPEG photographs and
drawings), with `image_data/image_metadata.csv` mapping image ids to files. The metadata lists
8,485 image ids, of which about 816 have a file (by `image_path` or by file name): the
12 tangrams of `hawkins2020_characterizing` (ids `A` to `L`, files `page-A.svg` to `page-L.svg`)
all do, and most ids of other datasets do not. Get the images without the rest of the repository
(they are stimuli, not participant data):

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/refbank/refbank-import /tmp/refbank-import
git -C /tmp/refbank-import sparse-checkout set --no-cone /image_data/image_metadata.csv /image_data/images/
uv run --extra refbank-embeddings python examples/refbank/data_gen/embed_speaker.py --clip \
    --image-dir /tmp/refbank-import/image_data/images \
    --image-metadata /tmp/refbank-import/image_data/image_metadata.csv
```

Any folder of your own works too: an image is found through `--image-metadata` (a CSV with
`image_id` and `image_path` relative to the folder) or as a file named after its id (`.svg`,
`.png`, `.jpg`, `.jpeg`). The CLI lists the images it found no file for; they get no embedding
and are absent from `image_embeddings`. `refbank-import` has no licence file; the tangrams come
from KiloGram (Ji et al., 2022), so check their terms before redistributing the images.

SVGs are rasterized with `cairosvg`, which needs the cairo C library. On macOS, `brew install
cairo` and run the CLI with `DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib`.

### 2. Check, then run

```sh
uv run auto-psych-harness check --config examples/refbank/config_speaker_fixture.yaml        # no data needed
uv run auto-psych-harness check --config examples/refbank/config_speaker_clip_fixture.yaml   # fixture, CLIP option
uv run auto-psych-harness run --config examples/refbank/config_speaker.yaml                  # your data, seeds only
uv run auto-psych-harness run --config examples/refbank/config_speaker_clip.yaml
```

The fixture (`task/fixture_speaker/`, made by `data_gen/make_speaker_fixture.py`) is the listener
fixture with some descriptions repeated word for word, plus synthetic caches: 16-D utterance
vectors (a hashed bag of words plus a direction set by the target image) and 8-D image vectors
(none for `img_12`, as if its file were missing). Every speaker config uses `torch_mle` and
`min_scale: 0.01`.

### Seeds

Speaker seeds (`task/seeds/speaker/torch_distribution/`, and `seeds/speaker_clip/` with CLIP):

- `population_mean`: a Gaussian around the target's population mean with one shared scale.
- `repeat_or_population`: a mixture of a tight Gaussian around the last utterance about this
  target in this game and a broader one around the population mean (conceptual pacts, Brennan &
  Clark, 1996). First mentions get the population component.
- `clip_kernel` (CLIP only): the population mean shrunk toward a kernel regression from CLIP
  image space to utterance space over the other reference images, more so for targets with few
  reference descriptions.

Held-out (hidden) log densities on the fixture, in nats over the split: `population_mean` 35.0,
`clip_kernel` 65.6, `repeat_or_population` 651.6.

### Speaker task: size

At 768 dimensions the whole of RefBank does not fit one model reply. RefBank has 149,654
trials in 2,774 games (the RefBank dataset paper, Table 2). With a fifth of the games set aside
for reference and 60% of the rest visible, that is about 72,000 visible trials. Two caps apply to a reply (`docs/design.md`):

- **Elements** (`max_dist_elements`, default 2^22): a 768-D `Normal` spans 768 elements per
  trial, so the default fits about 5,400 trials. The run refuses to open, naming the value
  needed, when the data need more. Each element costs about 40 bytes at peak.
- **Bytes** (the worker's reply buffer: 4,096 floats per trial, at most 512 MiB). The buffer
  holds every parameter at its full broadcast shape: 1,536 floats per trial for a 768-D
  `Normal`, 3,074 for a two-component mixture. A three-component 768-D mixture (4,611) is
  refused at any size. Above 16,384 trials the cap is fixed at 512 MiB, so a `Normal` fits at
  most 43,690 visible trials and a two-component mixture 21,845, whatever `max_dist_elements`
  says. The run-open check does not cover this cap.

So the speaker task takes a dataset subset (`datasets=`), and the real-data task files model
`hawkins2020_characterizing` only: 12,376 trials, about 5,900 visible. The configs set
`max_dist_elements: 12000000`, enough for a two-component mixture (9.1 million elements, about
0.5 GB at peak). To model more, add datasets to `datasets` in `task/task_speaker*.py`, keep the
visible trials under about 21,000 (about 45,000 speaker trials in all), and raise
`max_dist_elements` to at least 1,538 times the visible trials. Lower-dimensional embeddings
would also fit more.

### Speaker task: exact repeats

Describers often repeat an earlier description word for word, and a repeat has exactly the
earlier embedding. A model that copies it can shrink its scale to `min_scale` and gain up to
768 x (log(1 / 0.01) - 0.92), about 2,800 nats, per repeat. The configs keep `min_scale` as a
fixed floor (0.01, about a quarter of the spread of one dimension of a 768-D unit vector), so
such gains are bounded but still large. The exact-repeat rate is the share of speaker trials
whose utterance equals an earlier one for the same target in the same game: 0.31 on the
fixture. `embed_speaker.py` prints it for your data (`refbank_speaker_data.exact_repeat_rate`).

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
  cannot be matched to images except through the target. The speaker task's CLIP option adds
  image embeddings where image files exist.
- **Speed.** On a 33,000-choice synthetic export, loading takes about 1 s, building the context
  about 1 s, and fitting a seed with `mle` 4 to 7 s. The seeds are plain Python loops.
- **Embeddings (`torch_distribution` contract).** The speaker task models message embeddings
  (above; `tests/tasks/refbank_embeddings` is an older synthetic stand-in). Two caps apply, per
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
    pin its scale at `min_scale` and dominate the ranking ("Speaker task: exact repeats").
- **Platforms.** On macOS, use the sandbox for development and stub agents only (`docs/sandbox.md`).
