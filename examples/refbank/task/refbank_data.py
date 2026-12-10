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
- ``trials``: ``trial_id``, ``game_id``, ``trial_num``, ``round_num``
  (codebook ``rep_num``), ``image_options`` (codebook ``option_set``: image ids
  joined by ``;``, or a list), ``target_image`` (codebook ``target``), and
  optionally ``exclude``;
- ``messages``: ``trial_id``, ``role`` (``describer`` or ``matcher``),
  ``text``, ``message_num`` (codebook ``message_number``), and optionally
  ``message_irrelevant``.

Each table is read from ``<name>.csv`` or ``<name>.parquet`` (Parquet needs
``pyarrow``: ``uv sync --extra parquet``). Other columns are ignored. Missing tables or columns, a
duplicated ``trial_id``, or a choice outside its trial's option set raise
:class:`RefBankDataError` naming the file and what is wrong.

The trial table this module returns uses the codebook's vocabulary
(``rep_num``, ``option_set``, ``target``, ``choice_id``); see
:func:`load_listener_trials` and :func:`load_message_lengths`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CHOICE_TABLE_NAMES = ("selections", "choices")   # the export's name first, then the codebook's
DROPPED_CHOICES = ("timed_out", "unk")           # no choice made; an unrecorded wrong choice

REQUIRED_COLUMNS = {
    "trials": ("trial_id", "game_id", "trial_num", "round_num", "image_options", "target_image"),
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


def read_table(data_dir: Path, table: str) -> pd.DataFrame:
    """One RefBank table (``trials``, ``selections`` or ``messages``) from
    ``data_dir``, with codebook column names renamed to the export's and the
    required columns checked. CSV values are read as strings."""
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
    missing = [c for c in REQUIRED_COLUMNS[table] if c not in df.columns]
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
    """The trials table without excluded trials, ``trial_id`` as strings, checked for repeats."""
    trials = read_table(data_dir, "trials")
    trials["trial_id"] = trials["trial_id"].astype(str)
    duplicated = trials["trial_id"][trials["trial_id"].duplicated()]
    if len(duplicated):
        raise RefBankDataError(f"the trials table repeats trial_id {sorted(set(duplicated))[:5]}")
    if "exclude" in trials.columns:
        trials = trials[~_is_true(trials["exclude"])]
    return trials


def _messages(data_dir: Path) -> pd.DataFrame:
    """The messages with text, in ``message_num`` order within each trial."""
    messages = read_table(data_dir, "messages")
    messages["trial_id"] = messages["trial_id"].astype(str)
    messages = messages.dropna(subset=["text"]).assign(message_num=lambda m: m["message_num"].astype(float))
    return messages.sort_values(["trial_id", "message_num"], kind="stable")


def load_listener_trials(data_dir: Path) -> pd.DataFrame:
    """One row per listener choice, for the listener task.

    Joins each selection to its trial and the trial's messages. Drops
    selections of excluded trials (``exclude`` true, when the column exists)
    and those recorded as ``timed_out`` or ``unk`` (no option to index), so
    such trials are also missing from later trials' game history.

    Columns: ``game_id``, ``trial_id``, ``player_id`` (strings);
    ``trial_num``, ``rep_num`` (ints); ``option_set`` (list of image ids);
    ``target``; ``messages`` (the trial's messages in ``message_num`` order,
    each ``{"role", "text"}``); ``choice_id`` (the chosen image);
    ``choice_index`` (its 0-based index in ``option_set``); ``correct``.
    Sorted by game, trial number and player.
    """
    data_dir = _export_dir(data_dir)
    trials, messages = _trials(data_dir), _messages(data_dir)
    selections = read_table(data_dir, "selections")
    selections["trial_id"] = selections["trial_id"].astype(str)
    by_trial = {t: [{"role": str(r), "text": str(x)} for r, x in zip(g["role"], g["text"])]
                for t, g in messages.groupby("trial_id", sort=False)}

    selections = selections[~selections["selected_image"].astype(str).isin(DROPPED_CHOICES)]
    df = selections[["trial_id", "player_id", "selected_image"]].merge(
        trials[["trial_id", "game_id", "trial_num", "round_num", "image_options", "target_image"]],
        on="trial_id", how="inner")
    option_set = [_option_list(v) for v in df["image_options"]]
    choice_id = df["selected_image"].astype(str).tolist()
    outside = [(t, c) for t, c, opts in zip(df["trial_id"], choice_id, option_set) if c not in opts]
    if outside:
        raise RefBankDataError(f"{len(outside)} choice(s) are not in their trial's option set, e.g. "
                               f"(trial_id, choice) {outside[:3]}")
    out = pd.DataFrame({
        "game_id": df["game_id"].astype(str),
        "trial_id": df["trial_id"],
        "trial_num": df["trial_num"].astype(float).astype(int),
        "rep_num": df["round_num"].astype(float).astype(int),
        "player_id": df["player_id"].astype(str),
        "option_set": option_set,
        "target": df["target_image"].astype(str),
        "messages": [by_trial.get(t, []) for t in df["trial_id"]],
        "choice_id": choice_id,
        "choice_index": np.array([opts.index(c) for c, opts in zip(choice_id, option_set)], dtype=int),
    })
    out["correct"] = out["choice_id"] == out["target"]
    return out.sort_values(["game_id", "trial_num", "player_id"], kind="stable").reset_index(drop=True)


def load_message_lengths(data_dir: Path) -> pd.DataFrame:
    """One row per trial, for the message-length task; needs no choices table.

    ``message_length`` is the number of whitespace-separated words in the
    trial's describer messages, leaving out those marked
    ``message_irrelevant`` (when the column exists), as ``refbankr``'s
    word counts do. Drops excluded trials and trials with no such message
    (no transcript to count).

    Columns: ``game_id``, ``trial_id`` (strings); ``trial_num``, ``rep_num``
    (ints); ``option_set`` (list of image ids); ``target``;
    ``message_length``. Sorted by game and trial number.
    """
    data_dir = _export_dir(data_dir)
    trials, messages = _trials(data_dir), _messages(data_dir)
    describer = messages["role"].astype(str).eq("describer")
    if "message_irrelevant" in messages.columns:
        describer &= ~_is_true(messages["message_irrelevant"])
    words = messages[describer].groupby("trial_id")["text"].apply(lambda t: sum(len(str(x).split()) for x in t))
    trials = trials[trials["trial_id"].isin(words.index)]
    out = pd.DataFrame({
        "game_id": trials["game_id"].astype(str),
        "trial_id": trials["trial_id"],
        "trial_num": trials["trial_num"].astype(float).astype(int),
        "rep_num": trials["round_num"].astype(float).astype(int),
        "option_set": [_option_list(v) for v in trials["image_options"]],
        "target": trials["target_image"].astype(str),
        "message_length": words.loc[trials["trial_id"]].to_numpy(int),
    })
    return out.sort_values(["game_id", "trial_num"], kind="stable").reset_index(drop=True)
