"""Read a local export of the RefBank tables into the harness's trial format.

RefBank (https://refbank.github.io/) is served through Redivis, which needs a
personal API token, under a CC-BY-NC licence. This module never downloads
anything and needs no token: the user exports the tables themselves
(``examples/refbank/README.md``) and points it at the folder holding them.

**Tables and columns.** The names are those that ``refbank-import`` writes and
uploads to Redivis (``validate.R``, ``merge_and_export.Rmd``) and that the R
package ``refbankr`` reads. The codebook uses other names for some of them;
either is accepted (:data:`CODEBOOK_NAMES`), but a table holding both is an
error.

- the choices table is ``selections`` (export, ``refbankr``) or ``choices``
  (codebook): ``trial_id``, ``player_id``, ``selected_image`` (codebook
  ``choice_id``): an image id, ``timed_out`` or ``unk``;
- ``trials``: ``trial_id``, ``game_id``, ``room_num``, ``trial_num``,
  ``round_num`` (codebook ``rep_num``), ``image_options`` (codebook
  ``option_set``: image ids joined by ``;``, or a list), ``target_image``
  (codebook ``target``), ``describer``, and optionally ``exclude``. A trial
  is unique by (``game_id``, ``room_num``, ``trial_num``): parallel rooms of
  one game share trial numbers (``validate.R``);
- ``messages``: ``trial_id``, ``role`` (``describer`` or ``matcher``),
  ``text``, ``message_num`` (codebook ``message_number``), and optionally
  ``message_irrelevant``.

``time_stamp`` (seconds into the trial) in ``selections`` and ``messages`` is
read only by :func:`load_listener_data` with ``filter_by_time_stamp=True``,
which then requires it; ``validate.R`` lets its values be missing.

Each table is read from ``<name>.csv`` or ``<name>.parquet`` (Parquet needs
``pyarrow``: ``uv sync --extra parquet``). Other columns are ignored. Missing tables or columns, a
duplicated ``trial_id`` or (``game_id``, ``room_num``, ``trial_num``), a
selection of a ``trial_id`` missing from ``trials``, or a target or choice
outside its trial's option set raise
:class:`RefBankDataError` naming the file and what is wrong.

The trial table this module returns uses the codebook's vocabulary
(``rep_num``, ``option_set``, ``target``, ``choice_id``); see
:func:`load_listener_data` and :func:`load_message_lengths`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CHOICE_TABLE_NAMES = ("selections", "choices")   # the export's name first, then the codebook's
DROPPED_CHOICES = ("timed_out", "unk")           # no choice made; an unrecorded wrong choice

REQUIRED_COLUMNS = {
    "trials": ("trial_id", "game_id", "room_num", "trial_num", "round_num", "image_options", "target_image",
               "describer"),
    "selections": ("trial_id", "player_id", "selected_image"),
    "messages": ("trial_id", "role", "text", "message_num"),
}
CODEBOOK_NAMES = {   # codebook name -> export name, per table
    "trials": {"rep_num": "round_num", "option_set": "image_options", "target": "target_image"},
    "selections": {"choice_id": "selected_image"},
    "messages": {"message_number": "message_num"},
}


class RefBankDataError(ValueError):
    """The local RefBank export is missing, incomplete or inconsistent."""


def _files(data_dir: Path, name: str) -> list[Path]:
    return [data_dir / f"{name}.csv", data_dir / f"{name}.parquet"]


def _find_table(data_dir: Path, table: str) -> Path:
    names = CHOICE_TABLE_NAMES if table == "selections" else (table,)
    candidates = [path for name in names for path in _files(data_dir, name)]
    found = [path for path in candidates if path.is_file()]
    if len(found) > 1:
        raise RefBankDataError(f"{data_dir} holds more than one {table} table ({', '.join(map(str, found))}); "
                               f"keep one (the choices table may be named {' or '.join(CHOICE_TABLE_NAMES)})")
    if not found:
        raise RefBankDataError(f"{data_dir} has no {table} table: looked for "
                               f"{', '.join(p.name for p in candidates)}. Export it from Redivis "
                               f"(see examples/refbank/README.md)")
    return found[0]


def read_table(data_dir: Path, table: str, also_required: tuple[str, ...] = ()) -> pd.DataFrame:
    """One RefBank table (``trials``, ``selections`` or ``messages``) from
    ``data_dir``, with codebook column names renamed to the export's and the
    required columns, plus ``also_required``, checked. CSV values are read as
    strings."""
    path = _find_table(data_dir, table)
    if path.suffix == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    else:
        try:
            df = pd.read_parquet(path)
        except ImportError as exc:
            raise RefBankDataError(f"reading {path} needs pyarrow: run `uv sync --extra parquet`, "
                                   f"or export CSV instead") from exc
    for codebook, export in CODEBOOK_NAMES[table].items():
        if codebook in df.columns and export in df.columns:
            raise RefBankDataError(f"{path} has both {codebook!r} (codebook name) and {export!r} (export name); "
                                   f"keep one")
    df = df.rename(columns=CODEBOOK_NAMES[table])
    missing = [c for c in REQUIRED_COLUMNS[table] + also_required if c not in df.columns]
    if missing:
        aliases = {v: k for k, v in CODEBOOK_NAMES[table].items()}
        named = [f"{c} (or {aliases[c]})" if c in aliases else c for c in missing]
        raise RefBankDataError(f"{path} is missing column(s) {', '.join(named)}; it has {list(df.columns)}")
    return df


def _option_list(value) -> list[str]:
    if isinstance(value, str):
        return [s.strip() for s in value.split(";")]
    return [str(s) for s in value]


def _is_true(column: pd.Series) -> pd.Series:
    return column.astype(str).str.strip().str.lower().isin(["true", "t", "1"])


def _export_dir(data_dir: Path) -> Path:
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise RefBankDataError(f"no RefBank export at {data_dir}: download the tables from Redivis with your "
                               f"own token and put them there (see examples/refbank/README.md)")
    return data_dir


def _trials(data_dir: Path) -> pd.DataFrame:
    """The whole trials table (excluded trials too), checked: ``trial_id``,
    ``game_id``, ``describer`` as strings, ``room_num``, ``trial_num``,
    ``round_num`` as ints, ``option_set`` as lists, an ``excluded`` flag."""
    trials = read_table(data_dir, "trials")
    for column in ("trial_id", "game_id", "describer", "target_image"):
        trials[column] = trials[column].astype(str)
    for column in ("room_num", "trial_num", "round_num"):
        trials[column] = trials[column].astype(float).astype(int)
    duplicated = trials["trial_id"][trials["trial_id"].duplicated()]
    if len(duplicated):
        raise RefBankDataError(f"the trials table repeats trial_id {sorted(set(duplicated))[:5]}")
    clash = trials.duplicated(["game_id", "room_num", "trial_num"], keep=False)
    if clash.any():
        raise RefBankDataError(f"trials must be unique by (game_id, room_num, trial_num); trial_id "
                               f"{sorted(trials.loc[clash, 'trial_id'])[:5]} share one")
    trials["option_set"] = [_option_list(v) for v in trials["image_options"]]
    outside = [(t, g) for t, g, opts in zip(trials["trial_id"], trials["target_image"], trials["option_set"])
               if g not in opts]
    if outside:
        raise RefBankDataError(f"{len(outside)} target(s) are not in their trial's option set, e.g. "
                               f"(trial_id, target) {outside[:3]}")
    trials["excluded"] = _is_true(trials["exclude"]) if "exclude" in trials.columns else False
    return trials


def _messages(data_dir: Path, timed: bool = False) -> pd.DataFrame:
    """The messages with text, in ``message_num`` order within each trial.
    With ``timed``, ``time_stamp`` is required and read as floats (NaN when
    missing or non-numeric); otherwise it is not read."""
    messages = read_table(data_dir, "messages", ("time_stamp",) if timed else ())
    messages["trial_id"] = messages["trial_id"].astype(str)
    messages = messages.dropna(subset=["text"]).assign(message_num=lambda m: m["message_num"].astype(float))
    if timed:
        messages["time_stamp"] = pd.to_numeric(messages["time_stamp"], errors="coerce")
    return messages.sort_values(["trial_id", "message_num"], kind="stable")


def load_listener_data(data_dir: Path, filter_by_time_stamp: bool = False
                       ) -> tuple[pd.DataFrame, dict[str, list[dict]]]:
    """The listener task's rows and its trial records.

    **Rows**, one per listener choice. Drops selections of excluded trials
    (``exclude`` true, when the column exists) and those recorded as
    ``timed_out`` or ``unk`` (no option to index). Columns: ``game_id``,
    ``trial_id``, ``player_id`` (strings); ``room_num``, ``trial_num``,
    ``rep_num`` (ints); ``option_set`` (list of image ids); ``target``;
    ``messages``; ``choice_id`` (the chosen image); ``choice_index`` (its
    0-based index in ``option_set``); ``correct``. Sorted by game, trial
    number, room and player.

    ``messages`` holds the trial's messages in ``message_num`` order, each
    ``{"role", "text"}``. By default it holds all of them and no time stamp is
    read, so it includes chat sent after the choice ("no, the other one"),
    which can carry feedback about the outcome. With
    ``filter_by_time_stamp=True`` it holds only the messages sent **before
    the trial's first choice** (strictly earlier ``time_stamp`` than every
    selection of the trial, ``timed_out`` and ``unk`` ones included); later
    chat then reaches only later trials, through the records. The filter
    needs the ``time_stamp`` columns, and a missing message or selection time
    stamp (missing or non-numeric) on a kept trial raises
    :class:`RefBankDataError`.

    **Records**: per game, every trial (all rooms; excluded ones and ones
    whose choices were all dropped included) sorted by trial number and room,
    each ``{"trial_id", "trial_num", "room_num", "describer", "rep_num",
    "target", "messages", "dropped"}``: all its messages, and the players
    whose choice was dropped (outcome unknown).
    """
    data_dir = _export_dir(data_dir)
    trials, messages = _trials(data_dir), _messages(data_dir, filter_by_time_stamp)
    selections = read_table(data_dir, "selections", ("time_stamp",) if filter_by_time_stamp else ())
    selections["trial_id"] = selections["trial_id"].astype(str)
    selections["player_id"] = selections["player_id"].astype(str)
    selections["selected_image"] = selections["selected_image"].astype(str)
    orphans = sorted(set(selections["trial_id"]) - set(trials["trial_id"]))
    if orphans:
        raise RefBankDataError(f"{int(selections['trial_id'].isin(orphans).sum())} selection(s) name a trial_id "
                               f"not in the trials table, e.g. {orphans[:5]}; export matching tables")

    excluded = set(trials.loc[trials["excluded"], "trial_id"])
    dropped = selections["selected_image"].isin(DROPPED_CHOICES) | selections["trial_id"].isin(excluded)
    kept = selections[~dropped].merge(
        trials[["trial_id", "game_id", "room_num", "trial_num", "round_num", "option_set", "target_image"]],
        on="trial_id", how="inner")

    shown = _before_first_choice(messages, selections, set(kept["trial_id"])) if filter_by_time_stamp else messages

    def by_trial(m: pd.DataFrame) -> dict[str, list[dict[str, str]]]:
        return {t: [{"role": str(r), "text": str(x)} for r, x in zip(g["role"], g["text"])]
                for t, g in m.groupby("trial_id", sort=False)}

    shown_by_trial, all_by_trial = by_trial(shown), by_trial(messages)
    choice_id = kept["selected_image"].tolist()
    outside = [(t, c) for t, c, opts in zip(kept["trial_id"], choice_id, kept["option_set"]) if c not in opts]
    if outside:
        raise RefBankDataError(f"{len(outside)} choice(s) are not in their trial's option set, e.g. "
                               f"(trial_id, choice) {outside[:3]}")
    rows = pd.DataFrame({
        "game_id": kept["game_id"],
        "trial_id": kept["trial_id"],
        "room_num": kept["room_num"],
        "trial_num": kept["trial_num"],
        "rep_num": kept["round_num"],
        "player_id": kept["player_id"],
        "option_set": list(kept["option_set"]),
        "target": kept["target_image"],
        "messages": [shown_by_trial.get(t, []) for t in kept["trial_id"]],
        "choice_id": choice_id,
        "choice_index": np.array([opts.index(c) for c, opts in zip(choice_id, kept["option_set"])], dtype=int),
    })
    rows["correct"] = rows["choice_id"] == rows["target"]
    rows = rows.sort_values(["game_id", "trial_num", "room_num", "player_id"], kind="stable").reset_index(drop=True)

    dropped_by_trial = selections[dropped].groupby("trial_id")["player_id"].agg(list).to_dict()
    records: dict[str, list[dict]] = {}
    for t in trials.sort_values(["game_id", "trial_num", "room_num"], kind="stable").itertuples():
        records.setdefault(t.game_id, []).append({
            "trial_id": t.trial_id, "trial_num": t.trial_num, "room_num": t.room_num, "describer": t.describer,
            "rep_num": t.round_num, "target": t.target_image, "messages": all_by_trial.get(t.trial_id, []),
            "dropped": dropped_by_trial.get(t.trial_id, []),
        })
    return rows, records


def _before_first_choice(messages: pd.DataFrame, selections: pd.DataFrame, kept: set[str]) -> pd.DataFrame:
    """The messages with a strictly earlier ``time_stamp`` than every selection
    of their trial; raises if a kept trial has a message or a selection
    without one (missing or non-numeric)."""
    first_choice = pd.to_numeric(selections["time_stamp"], errors="coerce").groupby(selections["trial_id"]).agg(
        lambda t: t.min() if t.notna().all() else np.nan)
    before = messages["trial_id"].map(first_choice)
    untimed = messages["time_stamp"].isna() | before.isna()
    untimed_trials = set(messages.loc[untimed, "trial_id"]) & kept
    if untimed_trials:
        raise RefBankDataError(
            f"{len(untimed_trials)} trial(s) have a message or choice without a numeric time_stamp, e.g. trial_id "
            f"{sorted(untimed_trials)[:5]}, so it is unknown which messages came before the choice. Drop those "
            f"trials, or build the task without filter_by_time_stamp to show all of each trial's messages")
    return messages[messages["time_stamp"] < before]


def load_listener_trials(data_dir: Path, filter_by_time_stamp: bool = False) -> pd.DataFrame:
    """The rows of :func:`load_listener_data`."""
    return load_listener_data(data_dir, filter_by_time_stamp)[0]


def load_message_lengths(data_dir: Path) -> pd.DataFrame:
    """One row per trial, for the message-length task; needs no choices table.

    ``message_length`` is the number of whitespace-separated words in the
    trial's describer messages, leaving out those marked
    ``message_irrelevant`` (when the column exists), as ``refbankr``'s
    word counts do. Drops excluded trials and trials with no such message
    (no transcript to count).

    Columns: ``game_id``, ``trial_id`` (strings); ``room_num``,
    ``trial_num``, ``rep_num`` (ints); ``option_set`` (list of image ids);
    ``target``; ``message_length``. Sorted by game, trial number and room.
    """
    data_dir = _export_dir(data_dir)
    trials, messages = _trials(data_dir), _messages(data_dir)
    describer = messages["role"].astype(str).eq("describer")
    if "message_irrelevant" in messages.columns:
        describer &= ~_is_true(messages["message_irrelevant"])
    words = messages[describer].groupby("trial_id")["text"].apply(lambda t: sum(len(str(x).split()) for x in t))
    trials = trials[~trials["excluded"] & trials["trial_id"].isin(words.index)]
    out = pd.DataFrame({
        "game_id": trials["game_id"],
        "trial_id": trials["trial_id"],
        "room_num": trials["room_num"],
        "trial_num": trials["trial_num"],
        "rep_num": trials["round_num"],
        "option_set": list(trials["option_set"]),
        "target": trials["target_image"],
        "message_length": words.loc[trials["trial_id"]].to_numpy(int),
    })
    return out.sort_values(["game_id", "trial_num", "room_num"], kind="stable").reset_index(drop=True)
