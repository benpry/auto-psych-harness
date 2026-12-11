"""Generate the RefBank example's synthetic fixture: no real RefBank data.

Writes ``trials.csv``, ``selections.csv`` and ``messages.csv`` with the
columns that ``refbank-import`` exports to Redivis (``validate.R``,
``merge_and_export.Rmd``). The games are made up:

- each game has 4 to 6 abstract images (``img_01`` ... ``img_12``), each
  described with nonsense words, and 4 repetitions (``round_num``) of every
  image in random order; image order in ``image_options`` is shuffled per trial;
- a quarter of the games have two matchers (both choose on every trial), and
  one game in eight has two rooms played in parallel (``room_num`` 1 and 2,
  sharing trial numbers), whose matchers swap rooms after two repetitions;
- the describer's description shortens across repetitions, keeping a subset
  of its earlier words (a convention), sometimes with a fresh word, and
  sometimes split over two messages; matchers sometimes reply;
- a matcher chooses the target with a log-odds that grows with ``log
  round_num``, plus a bonus for options whose earlier descriptions in the game
  share words with the current one;
- messages before the first choice are time-stamped before it; sometimes the
  describer or a matcher writes after a choice ("no, the other one"), which
  reveals the outcome; timed-out choices are stamped at the trial's end;
- some choices are ``timed_out`` or ``unk`` and some trials are excluded, so
  the loader's filters have something to drop.

This script lives outside the task directory so it is never copied as task
code for agents. Run: ``uv run python examples/refbank/data_gen/make_fixture.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tyro
from pyprojroot import here

IMAGES = [f"img_{i:02d}" for i in range(1, 13)]
WORDS = ("zib mork tavo pell quint drass nofu lurk spane bix olm teven grath wuzzo fipp "
         "kelm yarn dov sibble crum vosk alto meeb rhun").split()
FILLER = ("the one that looks like", "kind of a", "it's the", "")
DATASET = "synthetic2026_fixture"
TRUE = {"target_0": 0.3, "target_rep": 1.6, "entrain": 2.0}   # the listener's log-odds


@dataclass
class Args:
    out: Path = here("examples/refbank/task/fixture")
    n_games: int = 32
    seed: int = 0


def _overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def make_tables(n_games: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    trials, selections, messages = [], [], []
    trial_id = player_id = 0

    def message(trial, pid, role, text, ts, irrelevant=False):
        messages.append({"message_id": len(messages) + 1, "trial_id": trial, "player_id": pid, "role": role,
                         "text": text, "message_num": sum(m["trial_id"] == trial for m in messages[-8:]) + 1,
                         "message_irrelevant": "TRUE" if irrelevant else "FALSE", "time_stamp": round(ts, 2),
                         "dataset_id": DATASET})

    for game_id in range(1, n_games + 1):
        images = list(rng.choice(IMAGES, size=int(rng.integers(4, 7)), replace=False))
        n_rooms = 2 if rng.random() < 0.125 else 1
        n_matchers = 2 if n_rooms == 1 and rng.random() < 0.25 else 1
        rooms = []
        for _ in range(n_rooms):
            describer = player_id = player_id + 1
            matchers = list(range(player_id + 1, player_id + 1 + n_matchers))
            player_id = matchers[-1]
            rooms.append((describer, matchers))
        words = {(r, img): list(rng.choice(WORDS, size=4, replace=False)) for r in range(n_rooms) for img in images}
        said = {(r, img): set() for r in range(n_rooms) for img in images}   # words used per room and target
        trial_num = 0
        for round_num in range(1, 5):
            if n_rooms == 2 and round_num == 3:   # the matchers swap rooms
                rooms = [(rooms[0][0], rooms[1][1]), (rooms[1][0], rooms[0][1])]
            orders = [rng.permutation(images) for _ in range(n_rooms)]
            for position in range(len(images)):
                trial_num += 1
                for room in range(n_rooms):
                    describer, matchers = rooms[room]
                    target = str(orders[room][position])
                    trial_id += 1
                    key = (room, target)
                    words[key] = words[key][:max(1, 5 - round_num)]
                    if rng.random() < 0.15:   # a fresh word now and then
                        words[key][-1] = str(rng.choice(WORDS))
                    text = " ".join(words[key])
                    parts = [f"{rng.choice(FILLER)} {text}".strip()]
                    if round_num == 1 and rng.random() < 0.3:
                        head, tail = parts[0].rsplit(" ", 1)
                        parts = [head, tail]
                    ts = 0.0
                    for part in parts:
                        ts += 1.0 + 2.0 * rng.random()
                        message(trial_id, describer, "describer", part, ts)
                    if rng.random() < 0.2:
                        ts += 1.0 + rng.random()
                        message(trial_id, matchers[0], "matcher", str(rng.choice(["which one?", "ok"])), ts)
                    if rng.random() < 0.05:
                        ts += 0.5
                        message(trial_id, describer, "describer", "lol", ts, irrelevant=True)
                    options = list(rng.permutation(images))
                    tokens = set(text.split())
                    logits = np.array([
                        (TRUE["target_0"] + TRUE["target_rep"] * np.log(round_num)) * (o == target)
                        + TRUE["entrain"] * _overlap(tokens, said[(room, o)]) for o in options])
                    p = np.exp(logits - logits.max())
                    p /= p.sum()
                    chosen = []
                    for m in matchers:
                        choice = str(options[int(rng.choice(len(options), p=p))])
                        when = ts + 1.0 + 3.0 * rng.random()
                        if rng.random() < 0.03:
                            choice, when = "timed_out", 30.0
                        elif choice != target and rng.random() < 0.2:
                            choice = "unk"
                        chosen.append((when, m, choice))
                        selections.append({"selection_id": len(selections) + 1, "trial_id": trial_id,
                                           "selected_image": choice, "player_id": m, "time_stamp": round(when, 2),
                                           "dataset_id": DATASET})
                    first, who, what = min(chosen)
                    if rng.random() < 0.25:   # chat after the first choice, which can reveal the outcome
                        late = "yes, that's it" if what == target else "no, the other one"
                        message(trial_id, describer, "describer", late, first + 0.5 + rng.random())
                    if len(matchers) > 1 and rng.random() < 0.3:
                        message(trial_id, who, "matcher", "got it", first + 0.2)
                    said[key] |= tokens
                    excluded = rng.random() < 0.02
                    trials.append({
                        "trial_id": trial_id, "condition_id": 1, "game_id": game_id, "room_num": room + 1,
                        "image_options": ";".join(options), "target_image": target, "stage_num": 1,
                        "trial_num": trial_num, "round_num": round_num,
                        "exclude": "TRUE" if excluded else "FALSE",
                        "exclusion_reason": "synthetic exclusion" if excluded else None,
                        "describer": describer, "matchers": ";".join(map(str, matchers)), "order_match": "match",
                        "dataset_id": DATASET, "option_set_size": len(options),
                    })
    return pd.DataFrame(trials), pd.DataFrame(selections), pd.DataFrame(messages)


def main(args: Args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in zip(("trials", "selections", "messages"), make_tables(args.n_games, args.seed)):
        table.to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main(tyro.cli(Args))
