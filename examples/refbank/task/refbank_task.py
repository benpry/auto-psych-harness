"""RefBank tasks: listener choice, and the describer's message length.

``ListenerTask(data_dir, filter_by_time_stamp=False)`` reads a local RefBank
export with ``refbank_data.load_listener_data``: one row per listener choice,
grouped (and split) by ``game_id`` and ordered by ``trial_num``. Listeners of
one trial (group games), and the trials of a game's parallel rooms, tie on
``trial_num`` and are revealed together. The response is ``choice_index``,
the 0-based index of the chosen image in the trial's ``option_set``
(``categorical_varying``); ``choice_id`` and ``correct`` are derived from it.

The context (:meth:`ListenerTask.context`) is a dict of per-trial lists:
``game_id``, ``room_num``, ``trial_num``, ``rep_num``, ``player_id`` (the
listener), ``option_set``, ``messages`` (``[{"role", "text"}, ...]``: by default all the
trial's messages in recorded order, time stamps unread, including those sent
after the choice; with ``filter_by_time_stamp=True`` only those time-stamped
before the trial's first choice, and a missing time stamp is an error) and
``history``. The current trial's ``target`` (the image the describer was
describing) is not in the context: the matcher does not know it, so models
must infer it from the messages and history. Earlier trials' targets are in
``history``.

**History is per game, across rooms.** ``validate.R`` makes a trial unique by
(game_id, room_num, trial_num): rooms are parallel interactions within one
game (codebook), and in network designs players change rooms between stages,
so a listener's own past lies in several rooms. A trial's ``history`` is
therefore every trial of its game with a smaller ``trial_num``, in any room,
oldest first (then by room), each ``{"trial_num", "room_num", "describer",
"rep_num", "target", "messages", "choices"}``: all its messages, including
those after its choices, and ``choices``, ``[{"player_id", "choice_id"}, ...]``
by player, where ``choice_id`` is ``None`` for a choice that was dropped
(timed out, ``unk``, or an excluded trial): outcome unknown. History is ordered by
``trial_num``, so across parallel rooms it is not strictly earlier in
wall-clock time; it cannot leak the listener's own outcome, because a player
is in one room per ``trial_num``. Trials whose
choices were all dropped stay in the history. The trial records come from
``load_data``, so call it before ``context``; the kept choices come only from
``history``.

``MessageLengthTask(data_dir)`` reads ``refbank_data.load_message_lengths``:
one row per trial, grouped by ``game_id`` and ordered by ``trial_num``. The
response is ``message_length``, the describer's word count
(``negative_binomial``). Its context holds no text: ``game_id``,
``room_num``, ``trial_num``, ``rep_num``, ``n_options`` (the option set's
size), ``target``, and ``history``, the game's earlier trials in every room
(by trial number, then room), each ``{"trial_num", "room_num", "rep_num",
"target", "message_length"}``.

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

from refbank_data import load_listener_data, load_message_lengths

HERE = Path(__file__).resolve().parent


def _prefixes(rows: pd.DataFrame, games: dict[str, tuple[np.ndarray, list]]) -> list[list]:
    """For each row, its game's records with a smaller ``trial_num`` (records sorted by trial number)."""
    out = []
    for game, num in zip(rows["game_id"].astype(str), rows["trial_num"]):
        nums, records = games.get(game, (np.zeros(0), []))
        out.append(records[:int(np.searchsorted(nums, num, side="left"))])
    return out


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

    def __init__(self, data_dir: Path, filter_by_time_stamp: bool = False) -> None:
        super().__init__(data_dir)
        self.filter_by_time_stamp = filter_by_time_stamp
        self._records: dict[str, list[dict[str, Any]]] | None = None

    def load_data(self) -> pd.DataFrame:
        rows, self._records = load_listener_data(self.data_dir, self.filter_by_time_stamp)
        return rows

    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict[str, Any]:
        if self._records is None:
            raise RuntimeError("call load_data() before context(): the game history comes from the trial records")
        kept: dict[str, list[dict[str, Any]]] = {}
        for t, p, c in zip(history["trial_id"], history["player_id"], history["choice_id"]):
            kept.setdefault(str(t), []).append({"player_id": str(p), "choice_id": str(c)})
        games = {}
        for game in set(rows["game_id"].astype(str)):
            records = self._records.get(game, [])
            games[game] = (np.asarray([r["trial_num"] for r in records]), [
                {"trial_num": r["trial_num"], "room_num": r["room_num"], "describer": r["describer"],
                 "rep_num": r["rep_num"], "target": r["target"], "messages": r["messages"],
                 "choices": sorted(kept.get(r["trial_id"], []) + [{"player_id": p, "choice_id": None}
                                                                   for p in r["dropped"]],
                                   key=lambda c: c["player_id"])}
                for r in records])
        return {
            "game_id": rows["game_id"].astype(str).tolist(),
            "room_num": rows["room_num"].to_numpy(int),
            "trial_num": rows["trial_num"].to_numpy(int),
            "rep_num": rows["rep_num"].to_numpy(int),
            "player_id": rows["player_id"].astype(str).tolist(),
            "option_set": [list(s) for s in rows["option_set"]],
            "messages": list(rows["messages"]),
            "history": _prefixes(rows, games),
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
        ordered = history.sort_values(["game_id", "trial_num", "room_num"], kind="stable")
        for game, past in ordered.groupby("game_id", sort=False):
            games[str(game)] = (past["trial_num"].to_numpy(int), [
                {"trial_num": int(t), "room_num": int(r), "rep_num": int(k), "target": str(g),
                 "message_length": int(n)}
                for t, r, k, g, n in zip(past["trial_num"], past["room_num"], past["rep_num"], past["target"],
                                         past["message_length"])])
        return {
            "game_id": rows["game_id"].astype(str).tolist(),
            "room_num": rows["room_num"].to_numpy(int),
            "trial_num": rows["trial_num"].to_numpy(int),
            "rep_num": rows["rep_num"].to_numpy(int),
            "n_options": rows["option_set"].map(len).to_numpy(int),
            "target": rows["target"].astype(str).tolist(),
            "history": _prefixes(rows, games),
        }
