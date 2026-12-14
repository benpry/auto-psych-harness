"""The RefBank speaker task: predict the embedding of what the describer says.

``SpeakerTask(data_dir, utterance_model, image_model=None, datasets=None,
reference_fraction=0.0)`` reads a local RefBank export and its cached
embeddings with ``refbank_speaker_data.load_speaker_data``: one row per
speaker trial (a kept trial with a describer message) of the non-reference
games (all games when ``reference_fraction=0.0``), grouped (and split) by
``game_id`` and ordered by ``trial_num``. The response is
``utterance_embedding``, the cached embedding of all the describer's messages
of the trial joined in order (``torch_distribution``, continuous;
``utterance_text``, the joined text, is derived from it and hidden like it).
``datasets`` keeps only those ``dataset_id`` values.

The context (:meth:`SpeakerTask.context`) is a dict, one entry per trial:

- ``game_id``, ``room_num``, ``trial_num``, ``rep_num``, ``describer``,
  ``option_set``, ``target``: the current trial, before anything is said;
- ``population_mean`` (n, D): by default (``reference_fraction=0.0``), the
  target's Leave-One-Game-Out mean utterance embedding over the visible
  split's games (or the LOGO visible global mean when the target has no other
  visible game; when ``reference_fraction > 0``, the mean over held-out
  reference games instead), and ``population_count`` (n,): how many
  utterances that mean pools;
- ``history``: every earlier trial of the game (smaller ``trial_num``, any
  room, excluded ones too), oldest first, each ``{"trial_num", "room_num",
  "describer", "rep_num", "target", "option_set", "messages", "choices",
  "utterance_embedding"}``. ``messages`` are all its messages (both roles),
  ``choices`` its matchers' selections (``choice_id``, ``correct``), and
  ``utterance_embedding`` its response (None for a trial that is not a row,
  such as an excluded one). The embeddings come only from ``history``, the
  rows the harness revealed, so no context holds the current trial's or a
  later trial's utterance. Each earlier trial is one dict, shared by every
  later trial's history, so a context pickles in size linear in its trials.

With ``image_model`` (the CLIP option) the context also has
``image_embeddings``, image id -> image embedding for the images in the
trials' option sets and the reference images, those that have one; and
``reference_means``, image id -> reference mean for every reference image
that has an image embedding (the same for every trial), so a model can map
image embeddings to utterances.

This file and ``refbank_speaker_data.py`` are task code, copied for agents to
read; neither reads data on import.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from refbank_speaker_data import (
    DEFAULT_REFERENCE_FRACTION,
    DEFAULT_UTTERANCE_MODEL,
    SpeakerData,
    VisiblePopulationStats,
    compute_visible_population_stats,
    load_speaker_data,
    validate_reference_fraction,
)
from refbank_task import _prefixes, _RefBankTask

HERE = Path(__file__).resolve().parent


class SpeakerTask(_RefBankTask):
    name = "refbank_speaker"
    kind = "speaker"
    response_column = "utterance_embedding"
    response_derived_columns = ("utterance_text",)
    family = "torch_distribution"

    def __init__(self, data_dir: Path, utterance_model: str = DEFAULT_UTTERANCE_MODEL, image_model: str | None = None,
                 datasets: Sequence[str] | None = None,
                 reference_fraction: float = DEFAULT_REFERENCE_FRACTION) -> None:
        super().__init__(data_dir)
        self.utterance_model = utterance_model
        self.image_model = image_model
        self.datasets = tuple(datasets) if datasets is not None else None
        self.reference_fraction = validate_reference_fraction(reference_fraction)
        self._data: SpeakerData | None = None
        self._visible_stats: VisiblePopulationStats | None = None

    def load_data(self) -> pd.DataFrame:
        self._visible_stats = None
        self._data = load_speaker_data(self.data_dir, self.utterance_model, self.datasets, self.reference_fraction,
                                       self.image_model)
        return self._data.rows

    def prepare_visible(self, visible_rows: pd.DataFrame) -> None:
        if self.reference_fraction > 0.0:
            self._visible_stats = None
            return
        self._visible_stats = compute_visible_population_stats(visible_rows)

    def description(self) -> str:
        text = super().description()
        if self.image_model is not None:
            text += "\n" + (HERE / "description_speaker_clip.md").read_text(encoding="utf-8")
        return text

    def seed_models(self, contract: str) -> dict[str, Path]:
        """The speaker seeds, and with the CLIP option those in ``seeds/speaker_clip/``."""
        seeds = super().seed_models(contract)
        folder = HERE / "seeds" / "speaker_clip" / contract
        if self.image_model is not None and folder.is_dir():
            seeds |= {p.stem: p for p in sorted(folder.glob("*.py"))}
        return seeds

    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict[str, Any]:
        if self._data is None:
            raise RuntimeError("call load_data() before context(): the game history comes from the trial records")
        data = self._data
        said = {str(t): np.asarray(e, dtype=np.float64)
                for t, e in zip(history["trial_id"], history[self.response_column])}
        games = {}
        for game in set(rows["game_id"].astype(str)):
            records = data.records.get(game, [])
            games[game] = (np.asarray([r["trial_num"] for r in records]), [
                {"trial_num": r["trial_num"], "room_num": r["room_num"], "describer": r["describer"],
                 "rep_num": r["rep_num"], "target": r["target"], "option_set": r["option_set"],
                 "messages": r["messages"], "choices": r["choices"], "utterance_embedding": said.get(r["trial_id"])}
                for r in records])
        dim = len(data.rows[self.response_column].iloc[0]) if len(data.rows) else 0
        game_ids = rows["game_id"].astype(str).tolist()
        targets = rows["target"].astype(str).tolist()
        if self.reference_fraction == 0.0:
            stats = self._visible_stats
            if stats is None:
                raise RuntimeError("call prepare_visible(visible_rows) before context() when reference_fraction == 0")
            if len(rows) == 0 or stats.dim == 0:
                pop_mean = np.zeros((len(rows), dim), dtype=np.float64)
                pop_count = np.zeros(len(rows), dtype=int)
            else:
                pairs = [stats.mean_and_count(g, t) for g, t in zip(game_ids, targets)]
                pop_mean = np.stack([m for m, _ in pairs]).astype(np.float64)
                pop_count = np.asarray([c for _, c in pairs], dtype=int)
            ref_means = stats.means
        else:
            fallback = data.reference_global_mean if data.reference_global_mean is not None else np.zeros(dim)
            pop_mean = (np.stack([data.reference_means.get(t, fallback) for t in targets]).astype(np.float64)
                        if targets else np.zeros((0, dim), dtype=np.float64))
            pop_count = np.asarray([data.reference_counts.get(t, 0) for t in targets], dtype=int)
            ref_means = data.reference_means
        option_sets = [list(s) for s in rows["option_set"]]
        context = {
            "game_id": game_ids,
            "room_num": rows["room_num"].to_numpy(int),
            "trial_num": rows["trial_num"].to_numpy(int),
            "rep_num": rows["rep_num"].to_numpy(int),
            "describer": rows["describer"].astype(str).tolist(),
            "option_set": option_sets,
            "target": targets,
            "population_mean": pop_mean,
            "population_count": pop_count,
            "history": _prefixes(rows, games),
        }
        if data.image_embeddings is not None:
            shown = {i for s in option_sets for i in s} | set(targets) | set(ref_means)
            context["image_embeddings"] = {k: data.image_embeddings[k] for k in sorted(shown)
                                           if k in data.image_embeddings}
            context["reference_means"] = {k: v for k, v in ref_means.items() if k in data.image_embeddings}
        return context
