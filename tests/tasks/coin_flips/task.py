"""A sequential test task: games of fair coin flips, ten per game.

Each trial's context holds the responses of its game's earlier trials, as a
RefBank context holds a game's history. Responses are independent fair
flips, so no model can beat chance on held-out games without reading a
response it is predicting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


class CoinFlips:
    name = "coin_flips"
    group_column = "game"
    response_column = "y"
    order_column = "t"
    family = "bernoulli"
    lenses = ()

    def load_data(self) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        games, trials = 40, 10
        return pd.DataFrame({
            "game": [f"game_{g:02d}" for g in range(games) for _ in range(trials)],
            "t": [t for _ in range(games) for t in range(trials)],
            "y": rng.integers(0, 2, games * trials),
        })

    def context(self, rows: pd.DataFrame, history: pd.DataFrame | None = None) -> dict:
        """Each trial's game, position, and its game's earlier responses (from ``history``)."""
        history = rows if history is None else history
        earlier = [history[(history["game"] == g) & (history["t"] < t)].sort_values("t")["y"].tolist()
                   for g, t in zip(rows["game"], rows["t"])]
        return {"game": rows["game"].to_numpy(object), "t": rows["t"].to_numpy(int), "history": earlier}

    def description(self) -> str:
        return "Each game is a run of coin flips; predict whether each flip lands heads (1)."

    def seed_models(self, contract: str) -> dict[str, Path]:
        folder = HERE / "seeds" / contract
        return {p.stem: p for p in sorted(folder.glob("*.py"))} if folder.is_dir() else {}

    def simulate(self, model, params, rng):
        raise NotImplementedError


TASK = CoinFlips()
