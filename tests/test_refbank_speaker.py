"""The RefBank speaker task (``examples/refbank``): predict the embedding of the
describer's utterance on a trial from the game so far and the target image.
Its loader, cached embeddings, task context and seeds, on the synthetic
fixture (no real data, no encoder runs)."""

import hashlib
import importlib
import sys

import numpy as np
import pandas as pd
import pytest
from pyprojroot import here

REFBANK = here("examples/refbank")
TASK_DIR = REFBANK / "task"
FIXTURE = TASK_DIR / "fixture"
TABLE_FILES = ("trials.csv", "selections.csv", "messages.csv")


def speaker_data():
    """The speaker loader module (task code), importable from the task directory."""
    if str(TASK_DIR) not in sys.path:
        sys.path.append(str(TASK_DIR))
    return importlib.import_module("refbank_speaker_data")


def raw(name):
    return pd.read_csv(FIXTURE / name, dtype=str, keep_default_na=False, na_values=[""])


def copy_tables(dest, edit=None):
    dest.mkdir(parents=True, exist_ok=True)
    for name in TABLE_FILES:
        df = raw(name)
        if edit and name in edit:
            df = edit[name](df)
        df.to_csv(dest / name, index=False)
    return dest


def fake_embed(texts, dim=6):
    """A deterministic stand-in encoder: one vector per distinct text."""
    out = []
    for text in texts:
        rng = np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16))
        v = rng.normal(size=dim)
        out.append(v / np.linalg.norm(v))
    return np.asarray(out, dtype=np.float32)


def write_fake_utterance_cache(data_dir, model="fake-model", dim=6):
    sd = speaker_data()
    texts = sd.speaker_trials(data_dir)
    path = sd.cache_path(data_dir, "utterances", model)
    sd.write_cache(path, keys=texts["trial_id"].tolist(), embeddings=fake_embed(texts["utterance_text"], dim),
                   model=model, texts=texts["utterance_text"].tolist())
    return path


# --- speaker trials and their texts -------------------------------------------------------------


def test_a_speaker_trial_is_a_kept_trial_with_its_describer_messages_joined_in_order():
    sd = speaker_data()
    df = sd.speaker_trials(FIXTURE)
    trials, messages = raw("trials.csv"), raw("messages.csv")
    kept = trials[trials["exclude"] != "TRUE"]
    assert set(df["trial_id"]) == set(kept["trial_id"])   # every fixture trial has a describer message
    assert {"game_id", "trial_id", "room_num", "trial_num", "rep_num", "describer", "option_set", "target",
            "dataset_id", "utterance_text"} <= set(df.columns)
    for trial_id in ("3", "100", "500"):
        m = messages[(messages["trial_id"] == trial_id) & (messages["role"] == "describer")]
        m = m.assign(n=m["message_num"].astype(int)).sort_values("n")
        assert df.set_index("trial_id").loc[trial_id, "utterance_text"] == " ".join(m["text"])
    assert df.set_index("trial_id").loc["3", "utterance_text"] == "it's the spane meeb olm mork"
    assert df["rep_num"].dtype.kind == "i" and df["game_id"].map(type).eq(str).all()
    assert list(df.columns[:2]) == ["game_id", "trial_id"]
    assert df.equals(df.sort_values(["game_id", "trial_num", "room_num"], kind="stable"))


def test_matcher_messages_are_not_part_of_the_utterance(tmp_path):
    sd = speaker_data()
    data = copy_tables(tmp_path / "d", edit={"messages.csv": lambda m: m.assign(
        role=np.where(m["trial_id"] == "3", "matcher", m["role"]))})
    df = sd.speaker_trials(data)
    assert "3" not in set(df["trial_id"])   # no describer message left: not a speaker trial


def test_the_dataset_subset_keeps_only_the_named_datasets(tmp_path):
    sd = speaker_data()
    data = copy_tables(tmp_path / "d", edit={"trials.csv": lambda t: t.assign(
        dataset_id=np.where(t["game_id"].astype(int) <= 4, "other2020_dataset", t["dataset_id"]))})
    df = sd.speaker_trials(data, datasets=("other2020_dataset",))
    assert set(df["dataset_id"]) == {"other2020_dataset"}
    assert set(df["game_id"]) == {"1", "2", "3", "4"}
    with pytest.raises(sd.RefBankDataError, match="no_such_dataset"):
        sd.speaker_trials(data, datasets=("no_such_dataset",))


def test_a_dataset_subset_needs_the_dataset_id_column(tmp_path):
    sd = speaker_data()
    data = copy_tables(tmp_path / "d", edit={"trials.csv": lambda t: t.drop(columns="dataset_id")})
    assert len(sd.speaker_trials(data)) > 0
    with pytest.raises(sd.RefBankDataError, match="dataset_id"):
        sd.speaker_trials(data, datasets=("synthetic2026_fixture",))


# --- the embedding caches ---------------------------------------------------------------------------


def test_cache_paths_live_in_the_data_folder_and_name_the_model(tmp_path):
    sd = speaker_data()
    path = sd.cache_path(tmp_path, "utterances", "sentence-transformers/all-mpnet-base-v2")
    assert path.parent == tmp_path / "embeddings"
    assert path.name == "utterances__sentence-transformers--all-mpnet-base-v2.npz"
    assert sd.cache_path(tmp_path, "images", "openai/clip-vit-base-patch32").name == \
        "images__openai--clip-vit-base-patch32.npz"


def test_a_cache_round_trips_without_pickle(tmp_path):
    sd = speaker_data()
    path = tmp_path / "embeddings" / "x.npz"
    emb = np.arange(6, dtype=np.float32).reshape(2, 3)
    sd.write_cache(path, keys=["a", "b"], embeddings=emb, model="m", texts=["hi", "there"])
    cache = sd.read_cache(path)
    assert cache["model"] == "m" and cache["keys"].tolist() == ["a", "b"]
    assert cache["texts"].tolist() == ["hi", "there"]
    np.testing.assert_array_equal(cache["embeddings"], emb)
    with np.load(path, allow_pickle=False) as z:   # plain arrays only
        assert set(z.files) == {"keys", "embeddings", "model", "texts"}


def test_load_speaker_data_attaches_each_trials_cached_embedding(tmp_path):
    sd = speaker_data()
    data = copy_tables(tmp_path / "d")
    write_fake_utterance_cache(data)
    loaded = sd.load_speaker_data(data, utterance_model="fake-model", reference_fraction=0.0)
    rows = loaded.rows
    assert len(rows) == len(sd.speaker_trials(data))
    for text, emb in zip(rows["utterance_text"][:20], rows["utterance_embedding"][:20]):
        np.testing.assert_allclose(emb, fake_embed([text])[0], rtol=1e-6)
        assert emb.dtype == np.float64 and emb.shape == (6,)
    assert loaded.image_embeddings is None


def test_a_missing_cache_says_how_to_make_it(tmp_path):
    sd = speaker_data()
    data = copy_tables(tmp_path / "d")
    with pytest.raises(sd.RefBankDataError, match="embed_speaker.py"):
        sd.load_speaker_data(data, utterance_model="fake-model")


def test_a_stale_cache_is_an_error(tmp_path):
    """A cache whose text for a trial differs from the trial's current
    utterance (the export changed, or another join rule) fails closed."""
    sd = speaker_data()
    data = copy_tables(tmp_path / "d")
    write_fake_utterance_cache(data)
    copy_tables(data, edit={"messages.csv": lambda m: m.assign(
        text=np.where(m["trial_id"] == "3", "edited text", m["text"]))})
    with pytest.raises(sd.RefBankDataError, match="stale"):
        sd.load_speaker_data(data, utterance_model="fake-model")


def test_a_cache_missing_a_trial_is_an_error(tmp_path):
    sd = speaker_data()
    data = copy_tables(tmp_path / "d")
    texts = sd.speaker_trials(data).iloc[1:]
    sd.write_cache(sd.cache_path(data, "utterances", "fake-model"), keys=texts["trial_id"].tolist(),
                   embeddings=fake_embed(texts["utterance_text"]), model="fake-model",
                   texts=texts["utterance_text"].tolist())
    with pytest.raises(sd.RefBankDataError, match="1 speaker trial"):
        sd.load_speaker_data(data, utterance_model="fake-model")


# --- reference games ---------------------------------------------------------------------------------


def test_reference_games_are_a_stable_hashed_fraction_left_out_of_the_rows(tmp_path):
    sd = speaker_data()
    data = copy_tables(tmp_path / "d")
    write_fake_utterance_cache(data)
    games = sorted(set(raw("trials.csv")["game_id"]))
    reference = {g for g in games if sd.is_reference_game(g, 0.25)}
    assert 0 < len(reference) < len(games)
    assert reference == {g for g in games if sd.is_reference_game(g, 0.25)}   # deterministic
    assert {g for g in games if sd.is_reference_game(g, 0.1)} <= reference    # nested in the fraction
    loaded = sd.load_speaker_data(data, utterance_model="fake-model", reference_fraction=0.25)
    assert not set(loaded.rows["game_id"]) & reference
    assert set(loaded.records) == set(games) - reference


def test_reference_means_are_per_image_means_of_reference_utterances(tmp_path):
    sd = speaker_data()
    data = copy_tables(tmp_path / "d")
    write_fake_utterance_cache(data)
    loaded = sd.load_speaker_data(data, utterance_model="fake-model", reference_fraction=0.25)
    everything = sd.load_speaker_data(data, utterance_model="fake-model", reference_fraction=0.0).rows
    ref = everything[everything["game_id"].map(lambda g: sd.is_reference_game(g, 0.25))]
    for image, group in ref.groupby("target"):
        np.testing.assert_allclose(loaded.reference_means[image], np.mean(np.stack(group["utterance_embedding"]), 0))
        assert loaded.reference_counts[image] == len(group)
    np.testing.assert_allclose(loaded.reference_global_mean, np.mean(np.stack(ref["utterance_embedding"]), 0))
    empty = sd.load_speaker_data(data, utterance_model="fake-model", reference_fraction=0.0)
    assert empty.reference_means == {} and empty.reference_global_mean is None


# --- records (the game history) ---------------------------------------------------------------------


def test_records_hold_every_trial_of_a_game_with_messages_and_choices(tmp_path):
    sd = speaker_data()
    data = copy_tables(tmp_path / "d")
    write_fake_utterance_cache(data)
    loaded = sd.load_speaker_data(data, utterance_model="fake-model", reference_fraction=0.0)
    trials = raw("trials.csv")
    assert sum(len(r) for r in loaded.records.values()) == len(trials)   # excluded trials too
    sel = raw("selections.csv")
    by_id = {r["trial_id"]: r for recs in loaded.records.values() for r in recs}
    for trial_id in sel["trial_id"].unique()[:50]:
        record = by_id[trial_id]
        assert {"trial_id", "trial_num", "room_num", "describer", "rep_num", "target", "option_set", "messages",
                "choices"} <= set(record)
        got = {c["player_id"]: c for c in record["choices"]}
        for p, s in zip(sel.loc[sel["trial_id"] == trial_id, "player_id"],
                        sel.loc[sel["trial_id"] == trial_id, "selected_image"]):
            if s == "timed_out":
                assert got[p] == {"player_id": p, "choice_id": None, "correct": None}
            elif s == "unk":   # an unrecorded wrong choice
                assert got[p] == {"player_id": p, "choice_id": None, "correct": False}
            else:
                assert got[p] == {"player_id": p, "choice_id": s, "correct": s == record["target"]}
    for recs in loaded.records.values():
        assert [(r["trial_num"], r["room_num"]) for r in recs] == sorted((r["trial_num"], r["room_num"]) for r in recs)
    record = by_id["3"]
    assert record["messages"][:2] == [{"role": "describer", "text": "it's the spane meeb olm"},
                                      {"role": "describer", "text": "mork"}]


# --- exact repeats ----------------------------------------------------------------------------------


def test_the_exact_repeat_rate_counts_utterances_identical_to_an_earlier_one_for_the_same_target():
    sd = speaker_data()
    rows = pd.DataFrame({
        "game_id": ["g", "g", "g", "g", "h", "h"],
        "trial_num": [1, 2, 3, 4, 1, 2],
        "target": ["a", "b", "a", "b", "a", "a"],
        "utterance_text": ["x", "x", "x", "y", "x", "z"],
    })
    # g/3 repeats g/1 (same target); g/2 matches g/1's text but another target; h has no repeat
    assert sd.exact_repeat_rate(rows) == pytest.approx(1 / 6)
