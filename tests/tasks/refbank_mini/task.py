"""RefBank-shaped mini task fixture: synthetic iterated reference games.

Each game pairs a speaker and listener over multiple repetitions (``rep_num``)
with a variable-length ``option_set`` of referents, free-text ``messages``,
listener ``choice_id`` (and 0-based ``choice_idx``), and overdispersed
``message_length`` counts that shorten across repetitions.

Provides two ``Task`` classes sharing one synthetic loader, mirroring
``docs/design.md``:

- ``RefBankListenerTask`` (``categorical_varying``): predicts ``choice_idx``
  from ``option_set``, free-text ``messages``, ``rep_num``, and causal game
  ``history``.
- ``RefBankMessageLengthTask`` (``negative_binomial`` or ``poisson``): predicts
  ``message_length`` counts from ``option_set``, ``rep_num``, and causal game
  ``history`` (excluding current-trial messages and choices).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

_COLORS = ("red", "blue", "green", "yellow", "purple")
_SHAPES = ("circle", "square", "triangle", "star")
_VOCAB = [f"{c}_{s}" for c in _COLORS for s in _SHAPES]


def _lexical_overlap(message: str, option: str) -> float:
    msg_tokens = set(message.lower().split())
    opt_tokens = set(option.lower().split("_"))
    return float(len(msg_tokens & opt_tokens))


def load_refbank_mini(n_games: int = 36, n_reps: int = 4, seed: int = 0) -> pd.DataFrame:
    """Deterministic synthetic RefBank-shaped trial table."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for g in range(n_games):
        game_id = f"game_{g:03d}"
        n_opts = int(rng.integers(3, 6))
        option_set = [str(x) for x in rng.choice(_VOCAB, size=n_opts, replace=False)]
        # Track conventions formed in earlier trials of this game: option -> set of tokens used
        conventions: dict[str, set[str]] = {opt: set() for opt in option_set}
        trial_num = 0
        for rep in range(1, n_reps + 1):
            order = rng.permutation(min(2, n_opts))
            for idx_in_rep in order:
                target_idx = int(idx_in_rep)
                target = option_set[target_idx]
                color, shape = target.split("_")
                if rep == 1:
                    message = f"the {color} {shape} shape"
                elif rep == 2:
                    message = f"{color} {shape}"
                else:
                    message = color if rng.random() < 0.7 else shape

                # True listener choice: lexical match + convention history
                msg_tokens = set(message.split())
                logits = np.array([
                    2.4 * _lexical_overlap(message, opt)
                    + 1.2 * float(bool(msg_tokens & conventions[opt]))
                    for opt in option_set
                ])
                logits -= np.max(logits)
                probs = np.exp(logits) / np.sum(np.exp(logits))
                choice_idx = int(rng.choice(n_opts, p=probs))
                choice_id = option_set[choice_idx]

                # Overdispersed message length shortening with rep_num (NB with r=2.0)
                mu_len = float(np.exp(2.3 - 0.35 * (rep - 1)))
                r_disp = 2.0
                rate = float(rng.gamma(shape=r_disp, scale=mu_len / r_disp))
                msg_len = int(rng.poisson(rate))

                rows.append({
                    "game_id": game_id,
                    "rep_num": rep,
                    "trial_num": trial_num,
                    "option_set": list(option_set),
                    "target": target,
                    "messages": message,
                    "choice_idx": choice_idx,
                    "choice_id": choice_id,
                    "correct": bool(choice_id == target),
                    "message_length": msg_len,
                })
                conventions[choice_id].update(msg_tokens)
                trial_num += 1
    return pd.DataFrame(rows)


class RefBankListenerTask:
    name = "refbank_mini_listener"
    group_column = "game_id"
    response_column = "choice_idx"
    response_derived_columns = ("choice_id", "correct")
    order_column = "trial_num"
    family = "categorical_varying"
    lenses = ("lexical specificity", "convention formation across repetitions")

    def load_data(self) -> pd.DataFrame:
        return load_refbank_mini()

    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict[str, Any]:
        earlier: list[list[dict[str, Any]]] = []
        for g, t in zip(rows["game_id"], rows["trial_num"]):
            if len(history) == 0:
                earlier.append([])
                continue
            past = history[(history["game_id"] == g) & (history["trial_num"] < t)].sort_values("trial_num")
            earlier.append([
                {
                    "trial_num": int(r["trial_num"]),
                    "rep_num": int(r["rep_num"]),
                    "target": str(r["target"]),
                    "messages": str(r["messages"]),
                    "choice_id": str(r["choice_id"]),
                }
                for _, r in past.iterrows()
            ])
        return {
            "game_id": rows["game_id"].to_numpy(object),
            "rep_num": rows["rep_num"].to_numpy(int),
            "trial_num": rows["trial_num"].to_numpy(int),
            "option_set": [list(s) for s in rows["option_set"]],
            "messages": [str(m) for m in rows["messages"]],
            "history": earlier,
        }

    def description(self) -> str:
        return (
            "Iterated reference games: on each trial a speaker sends a free-text message describing "
            "one target in a variable-length option_set. Predict the listener's choice index."
        )

    def seed_models(self, contract: str) -> dict[str, Path]:
        folder = HERE / "seeds" / contract
        return {p.stem: p for p in sorted(folder.glob("listener_*.py"))} if folder.is_dir() else {}

    def simulate(self, model: Any, params: Any, rng: np.random.Generator) -> pd.DataFrame:
        raise NotImplementedError


class RefBankMessageLengthTask:
    name = "refbank_mini_message_length"
    group_column = "game_id"
    response_column = "message_length"
    response_derived_columns = ("messages", "choice_idx", "choice_id", "correct")
    order_column = "trial_num"
    lenses = ("repetition shortening", "option-set size complexity")

    def __init__(self, family: str = "negative_binomial") -> None:
        self.family = family

    def load_data(self) -> pd.DataFrame:
        return load_refbank_mini()

    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict[str, Any]:
        earlier: list[list[dict[str, Any]]] = []
        for g, t in zip(rows["game_id"], rows["trial_num"]):
            if len(history) == 0:
                earlier.append([])
                continue
            past = history[(history["game_id"] == g) & (history["trial_num"] < t)].sort_values("trial_num")
            earlier.append([
                {
                    "trial_num": int(r["trial_num"]),
                    "rep_num": int(r["rep_num"]),
                    "message_length": int(r["message_length"]),
                }
                for _, r in past.iterrows()
            ])
        return {
            "game_id": rows["game_id"].to_numpy(object),
            "rep_num": rows["rep_num"].to_numpy(int),
            "trial_num": rows["trial_num"].to_numpy(int),
            "option_set": [list(s) for s in rows["option_set"]],
            "history": earlier,
        }

    def description(self) -> str:
        return (
            "Iterated reference games: predict the speaker's message length (word count) on each trial "
            "from the repetition number, option set, and earlier trials in the same game."
        )

    def seed_models(self, contract: str) -> dict[str, Path]:
        folder = HERE / "seeds" / contract
        return {p.stem: p for p in sorted(folder.glob("length_*.py"))} if folder.is_dir() else {}

    def simulate(self, model: Any, params: Any, rng: np.random.Generator) -> pd.DataFrame:
        raise NotImplementedError


LISTENER_TASK = RefBankListenerTask()
MESSAGE_LENGTH_TASK = RefBankMessageLengthTask()
TASK = LISTENER_TASK
