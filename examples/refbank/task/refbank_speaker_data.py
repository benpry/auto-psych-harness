"""Read a local RefBank export and cached embeddings for the speaker task.

The speaker task predicts the embedding of what the describer says on a
trial. This module defines that response and reads everything the task
needs; it never runs an encoder. ``examples/refbank/data_gen/embed_speaker.py``
computes the embeddings once and caches them in the data folder.

**Speaker trials** (:func:`speaker_trials`): every trial not marked
``exclude`` that has at least one describer message. Its utterance
(``utterance_text``) is all the describer's messages of the trial, in
``message_num`` order, joined with single spaces. Matcher messages are not
part of it (they appear in the history). Messages marked
``message_irrelevant`` and messages sent after the matcher's choice are
included: no time stamp is read.

**Caches** (:func:`cache_path`, :func:`write_cache`, :func:`read_cache`):
``<data_dir>/embeddings/<kind>__<model>.npz``, with ``/`` in the model name
written as ``--``; a cache of a dataset subset adds ``__<datasets>`` (sorted,
joined by ``+``), so it never overwrites the full cache. A subset reads its own
cache if there is one, else the full cache. ``kind`` is ``utterances`` (keys are ``trial_id``, with the
text that was embedded) or ``images`` (keys are image ids). The arrays are
plain (``keys``, ``embeddings``, ``model``, optional ``texts``), so they load
without pickle.

**Reference games** (:func:`is_reference_game`): a fixed fraction of games,
chosen by a hash of ``game_id``, is left out of the modeled rows. Their
utterances give each image's population mean (``reference_means``). The
``torch_distribution`` contract fits only scalar parameters, and a held-out
game's context never holds another game's utterances, so a model has no
other way to know what people usually say about an image. Reference games
are in no split, so the means hold no hidden or lockbox response.

See :func:`load_speaker_data` for what it returns.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from refbank_data import DROPPED_CHOICES, RefBankDataError, _export_dir, _messages, _trials, read_table

DEFAULT_UTTERANCE_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_REFERENCE_FRACTION = 0.2
CLI = "examples/refbank/data_gen/embed_speaker.py"


def speaker_trials(data_dir: Path, datasets: Sequence[str] | None = None) -> pd.DataFrame:
    """One row per speaker trial, with its utterance text.

    Columns: ``game_id``, ``trial_id``, ``describer`` (strings);
    ``room_num``, ``trial_num``, ``rep_num`` (ints); ``option_set`` (list of
    image ids); ``target``; ``dataset_id`` (when the trials table has it);
    ``utterance_text``. Sorted by game, trial number and room.

    ``datasets`` keeps only trials whose ``dataset_id`` is one of them; it
    needs the ``dataset_id`` column, and a name with no trial is an error.
    """
    data_dir = _export_dir(data_dir)
    trials, messages = _trials(data_dir), _messages(data_dir)
    if datasets is not None:
        if "dataset_id" not in trials.columns:
            raise RefBankDataError(f"a dataset subset needs the dataset_id column in the trials table of {data_dir}")
        present = set(trials["dataset_id"].astype(str))
        absent = [d for d in datasets if d not in present]
        if absent:
            raise RefBankDataError(f"no trial in {data_dir} has dataset_id {absent}; it has {sorted(present)}")
        trials = trials[trials["dataset_id"].astype(str).isin(datasets)]
    describer = messages[messages["role"].astype(str).eq("describer")]
    texts = describer.groupby("trial_id", sort=False)["text"].agg(lambda t: " ".join(map(str, t)))
    trials = trials[~trials["excluded"] & trials["trial_id"].isin(texts.index)]
    out = pd.DataFrame({
        "game_id": trials["game_id"],
        "trial_id": trials["trial_id"],
        "room_num": trials["room_num"],
        "trial_num": trials["trial_num"],
        "rep_num": trials["round_num"],
        "describer": trials["describer"],
        "option_set": list(trials["option_set"]),
        "target": trials["target_image"],
    })
    if "dataset_id" in trials.columns:
        out["dataset_id"] = trials["dataset_id"].astype(str)
    out["utterance_text"] = texts.loc[trials["trial_id"]].to_numpy(str)
    return out.sort_values(["game_id", "trial_num", "room_num"], kind="stable").reset_index(drop=True)


def cache_path(data_dir: Path, kind: str, model: str, datasets: Sequence[str] | None = None) -> Path:
    """Where the ``kind`` (``utterances`` or ``images``) cache of ``model`` lives,
    for all datasets or (``datasets``) for that subset."""
    subset = f"__{'+'.join(sorted(datasets))}" if datasets is not None else ""
    return Path(data_dir) / "embeddings" / f"{kind}__{model.replace('/', '--')}{subset}.npz"


def _find_cache(data_dir: Path, kind: str, model: str, datasets: Sequence[str] | None) -> Path:
    """The subset's own cache if it exists, else the full cache."""
    own = cache_path(data_dir, kind, model, datasets)
    return own if own.is_file() or datasets is None else cache_path(data_dir, kind, model)


def write_cache(path: Path, keys: Sequence[str], embeddings: np.ndarray, model: str,
                texts: Sequence[str] | None = None) -> None:
    """Write a compressed cache of one embedding per key (float32), atomically."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or len(embeddings) != len(keys):
        raise ValueError(f"expected one embedding row per key; got shape {embeddings.shape} for {len(keys)} keys")
    arrays: dict[str, Any] = {"keys": np.asarray(keys, dtype=str), "embeddings": embeddings,
                              "model": np.asarray(model, dtype=str)}
    if texts is not None:
        arrays["texts"] = np.asarray(texts, dtype=str)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def read_cache(path: Path) -> dict[str, Any]:
    """A cache's ``keys``, ``embeddings``, ``model`` (a str) and ``texts`` (or None)."""
    with np.load(path, allow_pickle=False) as z:
        return {"keys": z["keys"], "embeddings": z["embeddings"], "model": str(z["model"]),
                "texts": z["texts"] if "texts" in z.files else None}


def is_reference_game(game_id: str, fraction: float) -> bool:
    """Whether ``game_id`` is a reference game: its hash, as a number in
    [0, 1), is below ``fraction``. Stable across runs and machines, and a
    smaller fraction picks a subset of a larger one's games."""
    digest = hashlib.sha256(f"refbank-speaker-reference:{game_id}".encode()).hexdigest()
    return int(digest[:15], 16) / 16**15 < fraction


def _cached(path: Path, what: str, flag: str) -> dict[str, Any]:
    if not path.is_file():
        raise RefBankDataError(f"no cached {what} at {path} (or a dataset subset's cache): compute them first with "
                               f"`uv run --extra "
                               f"refbank-embeddings python {CLI} --data-dir {path.parent.parent}{flag}` "
                               f"(see examples/refbank/README.md)")
    return read_cache(path)


def _utterance_embeddings(data_dir: Path, model: str, trials: pd.DataFrame,
                          datasets: Sequence[str] | None) -> list[np.ndarray]:
    path = _find_cache(data_dir, "utterances", model, datasets)
    cache = _cached(path, f"utterance embeddings of {model}", f" --utterance-model {model}")
    index = {k: i for i, k in enumerate(cache["keys"].tolist())}
    missing = [t for t in trials["trial_id"] if t not in index]
    if missing:
        raise RefBankDataError(f"{len(missing)} speaker trial(s) have no embedding in {path}, e.g. trial_id "
                               f"{missing[:5]}; rerun {CLI}")
    rows = [index[t] for t in trials["trial_id"]]
    texts = cache["texts"]
    stale = [t for t, i, text in zip(trials["trial_id"], rows, trials["utterance_text"])
             if texts is None or texts[i] != text]
    if stale:
        raise RefBankDataError(f"the cache {path} is stale: the embedded text of {len(stale)} trial(s) differs from "
                               f"their utterance in the export, e.g. trial_id {stale[:5]}; rerun {CLI}")
    embeddings = np.asarray(cache["embeddings"], dtype=np.float64)
    return [embeddings[i] for i in rows]


def _image_embeddings(data_dir: Path, model: str, datasets: Sequence[str] | None) -> dict[str, np.ndarray]:
    cache = _cached(_find_cache(data_dir, "images", model, datasets), f"image embeddings of {model}",
                    f" --clip --clip-model {model} --image-dir <folder of image files>")
    embeddings = np.asarray(cache["embeddings"], dtype=np.float64)
    return {k: embeddings[i] for i, k in enumerate(cache["keys"].tolist())}


def _choices(data_dir: Path, targets: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """Each trial's selections by player: ``choice_id`` (None when timed out
    or ``unk``) and ``correct`` (False for ``unk``, an unrecorded wrong
    choice; None when timed out)."""
    sel = read_table(data_dir, "selections")
    out: dict[str, list[dict[str, Any]]] = {}
    for t, p, s in sorted(zip(sel["trial_id"].astype(str), sel["player_id"].astype(str),
                              sel["selected_image"].astype(str)), key=lambda x: (x[0], x[1])):
        if t not in targets:
            continue
        if s in DROPPED_CHOICES:
            choice, correct = None, (False if s == "unk" else None)
        else:
            choice, correct = s, s == targets[t]
        out.setdefault(t, []).append({"player_id": p, "choice_id": choice, "correct": correct})
    return out


@dataclass
class SpeakerData:
    """What :func:`load_speaker_data` returns.

    - ``rows``: :func:`speaker_trials` of the non-reference games, plus
      ``utterance_embedding`` (one float64 vector per row, from the cache);
    - ``records``: per non-reference game, every trial (excluded ones and
      ones without a describer message included) sorted by trial number and
      room, each ``{"trial_id", "trial_num", "room_num", "describer",
      "rep_num", "target", "option_set", "messages", "choices"}``:
      ``messages`` are all its messages ``[{"role", "text"}]`` in
      ``message_num`` order, ``choices`` its selections by player;
    - ``reference_means`` / ``reference_counts``: per image id, the mean
      utterance embedding over reference-game speaker trials with that
      target, and how many there were; ``reference_global_mean``: the mean
      over all of them (None without reference games);
    - ``image_embeddings``: image id -> cached image embedding, or None when
      no image model was asked for. Images without a file have no entry.
    """

    rows: pd.DataFrame
    records: dict[str, list[dict[str, Any]]]
    reference_means: dict[str, np.ndarray]
    reference_counts: dict[str, int]
    reference_global_mean: np.ndarray | None
    image_embeddings: dict[str, np.ndarray] | None


def load_speaker_data(data_dir: Path, utterance_model: str = DEFAULT_UTTERANCE_MODEL,
                      datasets: Sequence[str] | None = None,
                      reference_fraction: float = DEFAULT_REFERENCE_FRACTION,
                      image_model: str | None = None) -> SpeakerData:
    """The speaker task's rows, records, reference means and (with
    ``image_model``) image embeddings, from a local export and its caches.

    Every speaker trial (reference games included) must have a cached
    embedding whose text equals its utterance; otherwise
    :class:`RefBankDataError` says to rerun the preprocessing CLI."""
    data_dir = _export_dir(data_dir)
    trials = speaker_trials(data_dir, datasets)
    trials["utterance_embedding"] = _utterance_embeddings(data_dir, utterance_model, trials, datasets)
    reference = trials["game_id"].map(lambda g: is_reference_game(g, reference_fraction)).to_numpy(bool)
    ref, rows = trials[reference], trials[~reference].reset_index(drop=True)
    means = {str(img): np.mean(np.stack(g["utterance_embedding"]), axis=0) for img, g in ref.groupby("target")}
    counts = {str(img): int(n) for img, n in ref.groupby("target").size().items()}
    global_mean = np.mean(np.stack(ref["utterance_embedding"]), axis=0) if len(ref) else None

    all_trials, messages = _trials(data_dir), _messages(data_dir)
    games = set(rows["game_id"])
    all_trials = all_trials[all_trials["game_id"].isin(games)]
    by_trial = {t: [{"role": str(r), "text": str(x)} for r, x in zip(g["role"], g["text"])]
                for t, g in messages[messages["trial_id"].isin(set(all_trials["trial_id"]))].groupby("trial_id",
                                                                                                    sort=False)}
    choices = _choices(data_dir, dict(zip(all_trials["trial_id"], all_trials["target_image"])))
    records: dict[str, list[dict[str, Any]]] = {}
    for t in all_trials.sort_values(["game_id", "trial_num", "room_num"], kind="stable").itertuples():
        records.setdefault(t.game_id, []).append({
            "trial_id": t.trial_id, "trial_num": int(t.trial_num), "room_num": int(t.room_num),
            "describer": t.describer, "rep_num": int(t.round_num), "target": t.target_image,
            "option_set": list(t.option_set), "messages": by_trial.get(t.trial_id, []),
            "choices": choices.get(t.trial_id, []),
        })
    images = _image_embeddings(data_dir, image_model, datasets) if image_model is not None else None
    return SpeakerData(rows, records, means, counts, global_mean, images)


def exact_repeat_rate(rows: pd.DataFrame) -> float:
    """The share of rows whose ``utterance_text`` equals that of an earlier
    row (smaller ``trial_num``) of the same game with the same target: the
    exact repeats a model can predict by copying, whose density only the
    contract's ``min_scale`` bounds."""
    if len(rows) == 0:
        return 0.0
    first = rows.groupby(["game_id", "target", "utterance_text"])["trial_num"].transform("min")
    return float((rows["trial_num"] > first).mean())
