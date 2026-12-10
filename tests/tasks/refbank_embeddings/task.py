"""Synthetic Hawkins-2020-style iterated reference-game utterance-embedding task.

Each game runs over repeated referential rounds (``rep_num``) within one of
two corpora (``tangrams``, ``chairs``), with alternating speakers describing
targets from a shared set. Utterances are represented by precomputed 8-D
embeddings (``utterance_embedding``), with frequent exact utterance repetitions
across rounds (``e_t == e_{t-1}``) mimicking lexical convention formation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

EMBEDDING_DIM = 8
_CORPORA = ("tangrams", "chairs")
_TARGETS = ("fig_a", "fig_b", "fig_c")
_PROTOTYPES: dict[str, np.ndarray] = {
    "fig_a": np.array([1.2, -0.4, 0.7, -0.2, 0.5, -0.8, 0.3, 0.6], dtype=np.float64),
    "fig_b": np.array([-0.9, 1.1, -0.3, 0.8, -0.6, 0.4, -0.7, 0.2], dtype=np.float64),
    "fig_c": np.array([0.2, -0.8, -1.0, 0.5, 0.9, 0.6, 0.8, -0.9], dtype=np.float64),
}


def load_refbank_embeddings(n_games_per_corpus: int = 12, n_reps: int = 4, seed: int = 0) -> pd.DataFrame:
    """Deterministic synthetic Hawkins-2020-style embedding trial table."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    game_idx = 0
    for corpus in _CORPORA:
        corpus_shift = np.full(EMBEDDING_DIM, 0.15 if corpus == "tangrams" else -0.15, dtype=np.float64)
        for _ in range(n_games_per_corpus):
            game_id = f"{corpus}_{game_idx:03d}"
            game_idx += 1
            last_emb: dict[str, np.ndarray] = {}
            last_text: dict[str, str] = {}
            trial_num = 0
            for rep in range(1, n_reps + 1):
                order = rng.permutation(len(_TARGETS))
                for idx in order:
                    target = _TARGETS[int(idx)]
                    speaker = f"spk_{(trial_num % 2)}"
                    proto = _PROTOTYPES[target] + corpus_shift
                    if rep == 1 or target not in last_emb:
                        emb = proto + rng.normal(0.0, 0.25, size=EMBEDDING_DIM)
                        text = f"the {corpus[:-1]} looking like {target}_{game_idx}"
                    else:
                        u = float(rng.random())
                        if u < 0.65:
                            # Exact repetition of previous utterance for this target
                            emb = last_emb[target].copy()
                            text = last_text[target]
                        elif u < 0.90:
                            emb = last_emb[target] + rng.normal(0.0, 0.08, size=EMBEDDING_DIM)
                            text = f"{last_text[target]} short"
                        else:
                            emb = proto + rng.normal(0.0, 0.25, size=EMBEDDING_DIM)
                            text = f"fresh {target} rep{rep}"
                    selection = target if rng.random() < 0.88 else _TARGETS[(int(idx) + 1) % len(_TARGETS)]
                    rows.append({
                        "game_id": game_id,
                        "corpus": corpus,
                        "rep_num": rep,
                        "trial_num": trial_num,
                        "speaker": speaker,
                        "target": target,
                        "utterance_text": text,
                        "selection": selection,
                        "utterance_embedding": [float(v) for v in emb],
                    })
                    last_emb[target] = emb
                    last_text[target] = text
                    trial_num += 1
    return pd.DataFrame(rows)


class RefBankEmbeddingsTask:
    name = "refbank_embeddings"
    group_column = "game_id"
    response_column = "utterance_embedding"
    response_derived_columns = ("utterance_text", "selection")
    order_column = "trial_num"
    family = "emb_family:EMBEDDINGS"
    lenses = ("convention repetition across rounds", "target prototype drift")

    def load_data(self) -> pd.DataFrame:
        return load_refbank_embeddings()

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
                    "speaker": str(r["speaker"]),
                    "target": str(r["target"]),
                    "utterance_text": str(r["utterance_text"]),
                    "utterance_embedding": [float(v) for v in r["utterance_embedding"]],
                    "selection": str(r["selection"]),
                }
                for _, r in past.iterrows()
            ])
        protos = np.stack([_PROTOTYPES[str(tgt)] for tgt in rows["target"]], axis=0) if len(rows) else np.zeros((0, EMBEDDING_DIM))
        return {
            "game_id": rows["game_id"].to_numpy(object),
            "corpus": rows["corpus"].to_numpy(object),
            "rep_num": rows["rep_num"].to_numpy(int),
            "trial_num": rows["trial_num"].to_numpy(int),
            "speaker": rows["speaker"].to_numpy(object),
            "target": rows["target"].to_numpy(object),
            "target_prototype": protos,
            "history": earlier,
        }

    def description(self) -> str:
        return (
            "Iterated reference games (Hawkins 2020 style): on each trial a speaker produces an utterance "
            "represented by an 8-D embedding describing one target across repeated rounds. Predict the "
            "distribution over the current trial's utterance embedding from the target prototype and earlier "
            "conversation history."
        )

    def seed_models(self, contract: str) -> dict[str, Path]:
        folder = HERE / "seeds" / contract
        return {p.stem: p for p in sorted(folder.glob("*.py"))} if folder.is_dir() else {}

    def simulate(self, model: Any, params: Any, rng: np.random.Generator) -> pd.DataFrame:
        raise NotImplementedError


TASK = RefBankEmbeddingsTask()
