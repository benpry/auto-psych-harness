"""RefBank tasks: listener choice, and the describer's message length.

``ListenerTask(data_dir)`` reads a local RefBank export with
``refbank_data.load_listener_trials``: one row per listener choice, grouped
(and split) by ``game_id`` and ordered by ``trial_num``. Listeners of one
trial (group games) tie on ``trial_num`` and are revealed together. The
response is ``choice_index``, the 0-based index of the chosen image in the
trial's ``option_set`` (``categorical_varying``); ``choice_id`` and
``correct`` are derived from it.

The context (:meth:`ListenerTask.context`) is a dict of per-trial lists:
``game_id``, ``trial_num``, ``rep_num``, ``player_id`` (the listener),
``option_set``, ``target`` (the image the describer was describing),
``messages`` (``[{"role", "text"}, ...]`` in order) and ``history``: the
game's earlier trials, oldest first, each ``{"trial_num", "rep_num",
"target", "messages", "choices": [{"player_id", "choice_id"}, ...]}``.

``MessageLengthTask(data_dir)`` reads ``refbank_data.load_message_lengths``:
one row per trial, grouped by ``game_id`` and ordered by ``trial_num``. The
response is ``message_length``, the describer's word count
(``negative_binomial``). Its context holds no text: ``game_id``,
``trial_num``, ``rep_num``, ``n_options`` (the option set's size),
``target``, and ``history``, the game's earlier trials, each
``{"trial_num", "rep_num", "target", "message_length"}``.

This file and ``refbank_data.py`` are task code, copied for agents to read;
neither reads data on import. Each task's ``description_<kind>.md`` and
``lenses_<kind>.md`` are read when asked for, in the harness process only,
and its seeds sit in ``seeds/<kind>/<contract>/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from refbank_data import load_listener_trials, load_message_lengths

HERE = Path(__file__).resolve().parent


def _history_records(history: pd.DataFrame) -> dict[str, tuple[np.ndarray, list[dict[str, Any]]]]:
    """Per game: its trial numbers (sorted) and one record per trial."""
    games: dict[str, tuple[np.ndarray, list[dict[str, Any]]]] = {}
    if history.empty:
        return games
    for game, rows in history.sort_values(["game_id", "trial_num"], kind="stable").groupby("game_id", sort=False):
        nums, records = [], []
        for num, trial in rows.groupby("trial_num", sort=True):
            first = trial.iloc[0]
            nums.append(int(num))
            records.append({
                "trial_num": int(num),
                "rep_num": int(first["rep_num"]),
                "target": str(first["target"]),
                "messages": first["messages"],
                "choices": [{"player_id": str(p), "choice_id": str(c)}
                            for p, c in zip(trial["player_id"], trial["choice_id"])],
            })
        games[str(game)] = (np.asarray(nums), records)
    return games


def _lenses(path: Path) -> tuple[str, ...]:
    """One lens per top-level ``- `` bullet of a Markdown file (continuation lines joined)."""
    lenses: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("- "):
            lenses.append(line[2:].strip())
        elif lenses and line.startswith("  ") and line.strip():
            lenses[-1] += " " + line.strip()
    return tuple(lenses)


class _RefBankTask:
    """What the RefBank tasks share: a data folder, and files named by ``kind``."""

    group_column = "game_id"
    order_column = "trial_num"
    kind = ""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    @property
    def lenses(self) -> tuple[str, ...]:
        return _lenses(HERE / f"lenses_{self.kind}.md")

    def description(self) -> str:
        return (HERE / f"description_{self.kind}.md").read_text(encoding="utf-8")

    def seed_models(self, contract: str) -> dict[str, Path]:
        folder = HERE / "seeds" / self.kind / contract
        return {p.stem: p for p in sorted(folder.glob("*.py"))} if folder.is_dir() else {}

    def simulate(self, model: Any, params: Any, rng: np.random.Generator) -> pd.DataFrame:
        """Not yet: the harness does not call it (recovery studies are planned)."""
        raise NotImplementedError(f"simulate is not implemented for {self.name}")


class ListenerTask(_RefBankTask):
    name = "refbank_listener"
    kind = "listener"
    response_column = "choice_index"
    response_derived_columns = ("choice_id", "correct")
    family = "categorical_varying"

    def load_data(self) -> pd.DataFrame:
        return load_listener_trials(self.data_dir)

    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict[str, Any]:
        games = _history_records(history)
        earlier = []
        for game, num in zip(rows["game_id"].astype(str), rows["trial_num"]):
            nums, records = games.get(game, (np.zeros(0), []))
            earlier.append(records[:int(np.searchsorted(nums, num, side="left"))])
        return {
            "game_id": rows["game_id"].astype(str).tolist(),
            "trial_num": rows["trial_num"].to_numpy(int),
            "rep_num": rows["rep_num"].to_numpy(int),
            "player_id": rows["player_id"].astype(str).tolist(),
            "option_set": [list(s) for s in rows["option_set"]],
            "target": rows["target"].astype(str).tolist(),
            "messages": list(rows["messages"]),
            "history": earlier,
        }


class MessageLengthTask(_RefBankTask):
    name = "refbank_message_length"
    kind = "length"
    response_column = "message_length"
    response_derived_columns = ()
    family = "negative_binomial"

    def load_data(self) -> pd.DataFrame:
        return load_message_lengths(self.data_dir)

    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict[str, Any]:
        games: dict[str, tuple[np.ndarray, list[dict[str, Any]]]] = {}
        for game, past in history.sort_values(["game_id", "trial_num"], kind="stable").groupby("game_id", sort=False):
            games[str(game)] = (past["trial_num"].to_numpy(int), [
                {"trial_num": int(t), "rep_num": int(r), "target": str(g), "message_length": int(n)}
                for t, r, g, n in zip(past["trial_num"], past["rep_num"], past["target"], past["message_length"])])
        earlier = []
        for game, num in zip(rows["game_id"].astype(str), rows["trial_num"]):
            nums, records = games.get(game, (np.zeros(0), []))
            earlier.append(records[:int(np.searchsorted(nums, num, side="left"))])
        return {
            "game_id": rows["game_id"].astype(str).tolist(),
            "trial_num": rows["trial_num"].to_numpy(int),
            "rep_num": rows["rep_num"].to_numpy(int),
            "n_options": rows["option_set"].map(len).to_numpy(int),
            "target": rows["target"].astype(str).tolist(),
            "history": earlier,
        }
