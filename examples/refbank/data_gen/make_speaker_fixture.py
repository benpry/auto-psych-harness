"""Generate the RefBank speaker task's synthetic fixture: no real data, no encoder.

Writes ``task/fixture_speaker/``:

- ``trials.csv``, ``selections.csv``, ``messages.csv``: the listener
  fixture's tables (``make_fixture.make_tables``, same games and seed), except
  that a describer now and then (``repeat_prob``, from the second repetition
  on) repeats their previous description of the same target in the same room
  word for word: the trial's describer messages are replaced by copies of
  that earlier trial's. The listener fixture's describers always shorten
  their description, so it has no exact repeat; real describers often do.
- ``embeddings/utterances__synthetic-bow16.npz``: a 16-D unit vector per
  speaker trial, standing in for a sentence encoder: a hashed bag of the
  utterance's words plus a direction set by the target image (a fixed linear
  map of the image's vector below), so per-image means and image embeddings
  carry signal. The same text for the same target gives the same vector.
- ``embeddings/images__synthetic-image8.npz``: an 8-D unit vector per image,
  standing in for CLIP, for every image except ``img_12`` (as if its file
  were missing).

This script lives outside the task directory so it is never copied as task
code for agents. Run: ``uv run python examples/refbank/data_gen/make_speaker_fixture.py``.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tyro
from pyprojroot import here

from make_fixture import IMAGES, make_tables

sys.path.append(str(here("examples/refbank/task")))
from refbank_speaker_data import cache_path, speaker_trials, write_cache  # noqa: E402

UTTERANCE_MODEL, UTTERANCE_DIM = "synthetic-bow16", 16
IMAGE_MODEL, IMAGE_DIM = "synthetic-image8", 8
NO_FILE = ("img_12",)


@dataclass
class Args:
    out: Path = here("examples/refbank/task/fixture_speaker")
    n_games: int = 32
    seed: int = 0
    repeat_prob: float = 0.4


def add_repeats(trials: pd.DataFrame, messages: pd.DataFrame, rng: np.random.Generator,
                prob: float) -> pd.DataFrame:
    """``messages`` with some trials' describer messages replaced by copies
    of the previous trial's of the same game, room and target (from the
    second repetition on, with probability ``prob``); a trial's own matcher
    messages follow the copies. Message ids and numbers are renumbered."""
    by_trial = {t: g for t, g in messages.groupby("trial_id", sort=False)}
    order = trials.sort_values(["game_id", "room_num", "target_image", "trial_num"], kind="stable")
    previous: dict[tuple, int] = {}
    for t in order.itertuples():
        key = (t.game_id, t.room_num, t.target_image)
        if key in previous and rng.random() < prob:
            own = by_trial[t.trial_id]
            source = by_trial[previous[key]]
            copied = source[source["role"] == "describer"].assign(trial_id=t.trial_id, player_id=t.describer)
            by_trial[t.trial_id] = pd.concat([copied, own[own["role"] != "describer"]])
        previous[key] = t.trial_id
    out = pd.concat([by_trial[t] for t in messages["trial_id"].drop_duplicates()], ignore_index=True)
    out["message_num"] = out.groupby("trial_id").cumcount() + 1
    out["message_id"] = np.arange(1, len(out) + 1)
    return out


def _vector(token: str, dim: int) -> np.ndarray:
    return np.random.default_rng(int(hashlib.sha256(token.encode()).hexdigest()[:8], 16)).normal(size=dim)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def image_vectors() -> dict[str, np.ndarray]:
    """Every image's 8-D unit vector (``img_12`` too: it shapes utterances
    even though its "file" is missing)."""
    return {img: _unit(_vector(f"image:{img}", IMAGE_DIM)) for img in IMAGES}


def utterance_vectors(texts: pd.Series, targets: pd.Series) -> np.ndarray:
    images = image_vectors()
    projection = np.random.default_rng(7).normal(size=(UTTERANCE_DIM, IMAGE_DIM))
    out = []
    for text, target in zip(texts, targets):
        words = text.split()
        bag = np.sum([_vector(f"word:{w}", UTTERANCE_DIM) for w in words], axis=0) / np.sqrt(len(words))
        out.append(_unit(bag + projection @ images[target]))
    return np.asarray(out)


def main(args: Args) -> None:
    trials, selections, messages = make_tables(args.n_games, args.seed)
    messages = add_repeats(trials, messages, np.random.default_rng(args.seed + 1), args.repeat_prob)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("trials", trials), ("selections", selections), ("messages", messages)):
        table.to_csv(args.out / f"{name}.csv", index=False)
    speaker = speaker_trials(args.out)
    write_cache(cache_path(args.out, "utterances", UTTERANCE_MODEL), keys=speaker["trial_id"].tolist(),
                embeddings=utterance_vectors(speaker["utterance_text"], speaker["target"]), model=UTTERANCE_MODEL,
                texts=speaker["utterance_text"].tolist())
    images = {k: v for k, v in image_vectors().items() if k not in NO_FILE}
    write_cache(cache_path(args.out, "images", IMAGE_MODEL), keys=list(images), embeddings=np.stack(list(images.values())),
                model=IMAGE_MODEL)


if __name__ == "__main__":
    main(tyro.cli(Args))
