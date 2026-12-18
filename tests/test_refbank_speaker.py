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


# --- the speaker task on the committed fixture ------------------------------------------------------

SPEAKER_FIXTURE = TASK_DIR / "fixture_speaker"
FIXTURE_UTTERANCE_MODEL = "synthetic-bow16"
FIXTURE_IMAGE_MODEL = "synthetic-image8"


def speaker_task(clip=False):
    from auto_psych_harness.task import load_task
    return load_task(TASK_DIR / ("task_speaker_clip_fixture.py" if clip else "task_speaker_fixture.py"))


def test_the_fixture_generator_reproduces_the_committed_embedding_caches(tmp_path):
    sys.path.insert(0, str(REFBANK / "data_gen"))
    try:
        make = importlib.import_module("make_speaker_fixture")
    finally:
        sys.path.remove(str(REFBANK / "data_gen"))
    out = tmp_path / "fixture_speaker"
    make.main(make.Args(out=out))
    for name in TABLE_FILES:
        assert (out / name).read_bytes() == (SPEAKER_FIXTURE / name).read_bytes(), name
    for kind, model in (("utterances", FIXTURE_UTTERANCE_MODEL), ("images", FIXTURE_IMAGE_MODEL)):
        sd = speaker_data()
        got, want = sd.read_cache(sd.cache_path(out, kind, model)), sd.read_cache(sd.cache_path(SPEAKER_FIXTURE, kind, model))
        assert got["model"] == want["model"] == model
        assert got["keys"].tolist() == want["keys"].tolist()
        np.testing.assert_array_equal(got["embeddings"], want["embeddings"])


def test_the_fixture_caches_are_small_and_leave_one_image_without_a_file():
    sd = speaker_data()
    utt = sd.read_cache(sd.cache_path(SPEAKER_FIXTURE, "utterances", FIXTURE_UTTERANCE_MODEL))
    img = sd.read_cache(sd.cache_path(SPEAKER_FIXTURE, "images", FIXTURE_IMAGE_MODEL))
    assert utt["embeddings"].shape == (len(sd.speaker_trials(SPEAKER_FIXTURE)), 16)
    np.testing.assert_allclose(np.linalg.norm(utt["embeddings"], axis=1), 1.0, rtol=1e-5)
    images = set(raw("trials.csv")["target_image"])
    assert set(img["keys"]) == images - {"img_12"}
    assert img["embeddings"].shape == (len(images) - 1, 8)


def test_the_speaker_fixture_is_the_listener_fixture_with_some_descriptions_repeated_exactly():
    """The listener fixture's describers always shorten their description,
    so it has no exact repeat; the speaker fixture copies a target's previous
    describer messages now and then, as real describers often do."""
    for name in ("trials.csv", "selections.csv"):
        assert (SPEAKER_FIXTURE / name).read_bytes() == (FIXTURE / name).read_bytes()
    sd = speaker_data()
    assert sd.exact_repeat_rate(sd.speaker_trials(FIXTURE)) == 0.0
    rate = sd.exact_repeat_rate(sd.speaker_trials(SPEAKER_FIXTURE))
    assert 0.0 < rate < 0.5


def test_the_speaker_task_predicts_the_utterance_embedding_grouped_and_ordered_by_game():
    task = speaker_task()
    assert task.name == "refbank_speaker"
    assert task.family == "torch_distribution"
    assert task.group_column == "game_id" and task.order_column == "trial_num"
    assert task.response_column == "utterance_embedding"
    assert tuple(task.response_derived_columns) == ("utterance_text",)
    assert task.description().strip() and "image_embeddings" not in task.description()
    assert "image_embeddings" in speaker_task(clip=True).description()
    assert len(task.lenses) >= 2
    df = task.load_data()
    assert len(df) > 400 and np.stack(df["utterance_embedding"]).shape == (len(df), 16)


def test_the_context_has_the_current_trial_without_its_utterance_and_the_population_means():
    from auto_psych_harness.task import model_data
    task = speaker_task()
    df = task.load_data()
    task.prepare_visible(df)
    ctx = model_data(task, df).context
    assert set(ctx) == {"game_id", "room_num", "trial_num", "rep_num", "describer", "option_set", "target",
                        "population_mean", "population_count", "history"}
    assert all(len(v) == len(df) for v in ctx.values())
    assert ctx["target"] == df["target"].tolist() and ctx["describer"] == df["describer"].tolist()
    for i, (game, target) in enumerate(zip(ctx["game_id"], ctx["target"])):
        other = df[(df["target"] == target) & (df["game_id"] != game)]
        if len(other):
            want_mean = np.mean(np.stack(other["utterance_embedding"]), axis=0)
            want_count = len(other)
        else:
            other_all = df[df["game_id"] != game]
            want_mean = np.mean(np.stack(other_all["utterance_embedding"]), axis=0)
            want_count = 0
        np.testing.assert_allclose(ctx["population_mean"][i], want_mean)
        assert ctx["population_count"][i] == want_count
    assert ctx["population_mean"].shape == (len(df), 16) and ctx["population_mean"].dtype == np.float64


def test_the_history_holds_every_earlier_trial_of_the_game_with_its_utterance_embedding():
    from auto_psych_harness.task import model_data
    task = speaker_task()
    df = task.load_data()
    task.prepare_visible(df)
    ctx = model_data(task, df).context
    emb = dict(zip(df["trial_id"], df["utterance_embedding"]))
    trials = raw("trials.csv")
    by_num = {(g, int(t), int(r)): i for g, t, r, i in zip(trials["game_id"], trials["trial_num"], trials["room_num"],
                                                         trials["trial_id"])}
    excluded = set(trials.loc[trials["exclude"] == "TRUE", "trial_id"])
    seen_excluded = 0
    for i, (g, t) in enumerate(zip(ctx["game_id"], ctx["trial_num"])):
        hist = ctx["history"][i]
        earlier = trials[(trials["game_id"] == g) & (trials["trial_num"].astype(int) < t)]
        assert len(hist) == len(earlier)
        for h in hist:
            assert h["trial_num"] < t
            trial_id = by_num[(g, h["trial_num"], h["room_num"])]
            assert {"trial_num", "room_num", "describer", "rep_num", "target", "option_set", "messages", "choices",
                    "utterance_embedding"} == set(h)
            if trial_id in excluded:
                assert h["utterance_embedding"] is None
                seen_excluded += 1
            else:
                np.testing.assert_array_equal(h["utterance_embedding"], emb[trial_id])
    assert seen_excluded   # excluded trials stay in the history, without an embedding


def test_history_entries_are_shared_objects_so_contexts_pickle_in_linear_size():
    """Each earlier trial's record (and its embedding) is one object that
    every later trial's history refers to, so pickling a context stores it
    once: 768-D embeddings would otherwise be copied once per later trial."""
    import pickle
    from auto_psych_harness.task import model_data
    task = speaker_task()
    df = task.load_data()
    task.prepare_visible(df)
    ctx = model_data(task, df).context
    i = max(range(len(df)), key=lambda k: len(ctx["history"][k]))
    j = next(k for k in range(len(df)) if ctx["game_id"][k] == ctx["game_id"][i] and len(ctx["history"][k]) > 3)
    assert ctx["history"][i][0] is ctx["history"][j][0]
    embeddings = sum(e.nbytes for e in df["utterance_embedding"])
    total_history = sum(len(h) for h in ctx["history"])
    assert total_history * 16 * 8 > 5 * embeddings          # copying would be big ...
    assert len(pickle.dumps(ctx, protocol=pickle.HIGHEST_PROTOCOL)) < 3 * embeddings + 300_000   # ... sharing is not


def test_held_out_trials_are_revealed_causally_without_their_utterances():
    from auto_psych_harness.task import reveal_steps
    task = speaker_task()
    df = task.load_data()
    task.prepare_visible(df)
    emb = dict(zip(zip(df["game_id"], df["trial_num"], df["room_num"]), df["utterance_embedding"]))
    for step in reveal_steps(task, df):
        assert "utterance_embedding" not in step.context and "utterance_text" not in step.context
        for g, t, hist in zip(step.context["game_id"], step.context["trial_num"], step.context["history"]):
            assert all(h["trial_num"] < t for h in hist)
            for h in hist:
                key = (g, h["trial_num"], h["room_num"])
                if key in emb:
                    np.testing.assert_array_equal(h["utterance_embedding"], emb[key])


def test_the_clip_option_adds_image_embeddings_and_reference_means_keyed_by_image_id():
    from auto_psych_harness.task import model_data
    task = speaker_task(clip=True)
    df = task.load_data()
    task.prepare_visible(df)
    ctx = model_data(task, df).context
    plain = speaker_task()
    plain_df = plain.load_data()
    plain.prepare_visible(plain_df)
    assert set(ctx) == set(model_data(plain, plain_df).context) | {"image_embeddings", "reference_means"}
    sd = speaker_data()
    img = sd.read_cache(sd.cache_path(SPEAKER_FIXTURE, "images", FIXTURE_IMAGE_MODEL))
    cached = dict(zip(img["keys"].tolist(), img["embeddings"].astype(np.float64)))
    shown = {i for s in ctx["option_set"] for i in s} | set(ctx["target"])
    stats = task._visible_stats
    # the images shown, and the reference images (so a model can compare the target with them)
    assert set(ctx["image_embeddings"]) == (shown | set(stats.means)) & set(cached)
    assert "img_12" in shown and "img_12" not in ctx["image_embeddings"]
    few = model_data(task, df[df["game_id"] == df["game_id"].iloc[0]]).context
    assert set(few["reference_means"]) <= set(few["image_embeddings"])
    for k, v in ctx["image_embeddings"].items():
        np.testing.assert_array_equal(v, cached[k])
    assert set(ctx["reference_means"]) == set(stats.means) & set(cached)
    for k, v in ctx["reference_means"].items():
        np.testing.assert_allclose(v, stats.means[k])


def test_the_tasks_for_real_data_read_task_data_with_the_default_models():
    from auto_psych_harness.task import load_task
    sd = speaker_data()
    plain, clip = load_task(TASK_DIR / "task_speaker.py"), load_task(TASK_DIR / "task_speaker_clip.py")
    for task in (plain, clip):
        assert task.data_dir == TASK_DIR / "data"
        assert task.utterance_model == sd.DEFAULT_UTTERANCE_MODEL
        assert task.datasets == ("hawkins2020_characterizing",)
    assert plain.image_model is None and clip.image_model == sd.DEFAULT_CLIP_MODEL
    if not plain.data_dir.exists():
        with pytest.raises(sd.RefBankDataError, match="README"):
            plain.load_data()


# --- the preprocessing CLI (fake encoders; the real ones are slow tests) -----------------------------


def embed_cli():
    sys.path.insert(0, str(REFBANK / "data_gen"))
    try:
        return importlib.import_module("embed_speaker")
    finally:
        sys.path.remove(str(REFBANK / "data_gen"))


class FakeTextEncoder:
    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return fake_embed(texts)


def test_the_cli_embeds_every_speaker_trials_utterance_and_reports_the_repeat_rate(tmp_path, capsys):
    cli = embed_cli()
    data = copy_tables(tmp_path / "d")
    encode = FakeTextEncoder()
    cli.main(cli.Args(data_dir=data, utterance_model="fake/model"), encode_texts=encode)
    sd = speaker_data()
    trials = sd.speaker_trials(data)
    assert encode.calls == [trials["utterance_text"].tolist()]
    cache = sd.read_cache(sd.cache_path(data, "utterances", "fake/model"))
    assert cache["model"] == "fake/model" and cache["keys"].tolist() == trials["trial_id"].tolist()
    loaded = sd.load_speaker_data(data, utterance_model="fake/model")
    assert len(loaded.rows) > 0
    out = capsys.readouterr().out
    assert f"{len(trials)} speaker trials" in out
    assert f"exact-repeat rate: {sd.exact_repeat_rate(trials):.3f}" in out
    assert "synthetic2026_fixture" in out   # trials per dataset


def test_the_cli_embeds_only_the_named_datasets(tmp_path):
    cli = embed_cli()
    data = copy_tables(tmp_path / "d", edit={"trials.csv": lambda t: t.assign(
        dataset_id=np.where(t["game_id"].astype(int) <= 4, "other2020_dataset", t["dataset_id"]))})
    encode = FakeTextEncoder()
    cli.main(cli.Args(data_dir=data, utterance_model="m", datasets=("other2020_dataset",)), encode_texts=encode)
    sd = speaker_data()
    assert encode.calls == [sd.speaker_trials(data, datasets=("other2020_dataset",))["utterance_text"].tolist()]


def test_the_clip_option_embeds_the_images_found_through_the_metadata_or_by_file_name(tmp_path, capsys):
    """Images are found through a metadata CSV (``image_id``, ``image_path``
    relative to the image folder, as in refbank-import's
    ``image_data/image_metadata.csv``) or, failing that, as a file in the image
    folder named after the image id; images with neither are reported."""
    cli = embed_cli()
    data = copy_tables(tmp_path / "d")
    images = tmp_path / "images"
    images.mkdir()
    (images / "tangram-three.svg").write_text("<svg/>")
    (images / "img_05.png").write_bytes(b"png")
    (images / "img_07.jpeg").write_bytes(b"jpeg")
    meta = tmp_path / "image_metadata.csv"
    pd.DataFrame({"image_id": ["img_03", "img_05", "img_99"], "image_type": "tangram",
                  "image_path": ["tangram-three.svg", "NA", "gone.svg"]}).to_csv(meta, index=False)
    seen = []

    def encode_images(paths):
        seen.extend(paths)
        return np.ones((len(paths), 4), dtype=np.float32)

    cli.main(cli.Args(data_dir=data, utterance_model="m", clip=True, clip_model="fake/clip", image_dir=images,
                      image_metadata=meta), encode_texts=FakeTextEncoder(), encode_images=encode_images)
    sd = speaker_data()
    cache = sd.read_cache(sd.cache_path(data, "images", "fake/clip"))
    assert cache["keys"].tolist() == ["img_03", "img_05", "img_07"]
    assert seen == [images / "tangram-three.svg", images / "img_05.png", images / "img_07.jpeg"]
    out = capsys.readouterr().out
    assert "3 of 12 images" in out and "img_01" in out   # the missing ones are named
    loaded = sd.load_speaker_data(data, utterance_model="m", image_model="fake/clip")
    assert set(loaded.image_embeddings) == {"img_03", "img_05", "img_07"}


def test_the_clip_option_needs_an_image_folder(tmp_path):
    cli = embed_cli()
    data = copy_tables(tmp_path / "d")
    with pytest.raises(SystemExit, match="--image-dir"):
        cli.main(cli.Args(data_dir=data, utterance_model="m", clip=True), encode_texts=FakeTextEncoder(),
                 encode_images=lambda paths: np.ones((len(paths), 4)))


def test_the_cli_defaults_to_the_task_data_folder_and_the_default_models():
    cli = embed_cli()
    sd = speaker_data()
    args = cli.Args()
    assert args.data_dir == TASK_DIR / "data"
    assert args.utterance_model == sd.DEFAULT_UTTERANCE_MODEL == "sentence-transformers/all-mpnet-base-v2"
    assert args.clip is False and args.clip_model == sd.DEFAULT_CLIP_MODEL == "openai/clip-vit-base-patch32"


@pytest.mark.slow
def test_the_real_encoders_give_unit_vectors_of_the_documented_sizes(tmp_path):
    """Downloads public model weights on first use; skipped without the
    ``refbank-embeddings`` extra (``uv sync --extra refbank-embeddings``) or
    without the cairo library that cairosvg loads."""
    pytest.importorskip("sentence_transformers")
    try:
        import cairosvg  # noqa: F401  (needs the cairo C library: README)
    except (ImportError, OSError) as exc:
        pytest.skip(f"cairosvg cannot load: {exc}")
    from PIL import Image
    cli = embed_cli()
    texts = cli.sentence_encoder(cli.Args().utterance_model)(["the one like a bird", "bird"])
    assert texts.shape == (2, 768)
    np.testing.assert_allclose(np.linalg.norm(texts, axis=1), 1.0, rtol=1e-4)
    Image.new("RGBA", (40, 40), (0, 0, 0, 0)).save(tmp_path / "a.png")
    (tmp_path / "b.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40">'
                                    '<polygon points="0,0 40,0 20,40" fill="black"/></svg>')
    images = cli.clip_encoder(cli.Args().clip_model)([tmp_path / "a.png", tmp_path / "b.svg"])
    assert images.shape == (2, 512)
    np.testing.assert_allclose(np.linalg.norm(images, axis=1), 1.0, rtol=1e-4)


# --- seeds and configs ---------------------------------------------------------------------------------

SPEAKER_CONFIGS = ("config_speaker.yaml", "config_speaker_clip.yaml", "config_speaker_fixture.yaml",
                   "config_speaker_clip_fixture.yaml")


@pytest.mark.parametrize("clip", [False, True])
def test_the_speaker_seeds_pass_the_torch_distribution_contract(clip):
    pytest.importorskip("torch")
    from auto_psych_harness.config import load_config
    from auto_psych_harness.contracts import get_contract
    from auto_psych_harness.families import get_family
    from auto_psych_harness.task import model_data
    task = speaker_task(clip)
    df = task.load_data()
    task.prepare_visible(df)
    data = model_data(task, df)
    seeds = task.seed_models("torch_distribution")
    want = {"population_mean", "repeat_or_population"} | ({"clip_kernel"} if clip else set())
    assert set(seeds) == want
    options = load_config(REFBANK / ("config_speaker_clip_fixture.yaml" if clip else "config_speaker_fixture.yaml"))
    contract = get_contract("torch_distribution", **{k: v for k, v in options.contract_options.items()})
    for path in seeds.values():
        contract.validate(path, data, get_family(task.family))
    assert task.seed_models("predictive") == {}


@pytest.mark.parametrize("name", SPEAKER_CONFIGS)
def test_the_speaker_configs_fix_a_minimum_scale_and_use_the_torch_fitter(name):
    from auto_psych_harness.config import load_config
    cfg = load_config(REFBANK / name)
    assert cfg.contract == "torch_distribution"
    assert cfg.contract_options["is_discrete"] is False and cfg.contract_options["min_scale"] == 0.01
    assert cfg.fitter.name == "torch_mle"
    assert cfg.task.name == ("task_speaker" + ("_clip" if "clip" in name else "")
                             + ("_fixture" if "fixture" in name else "") + ".py")


@pytest.mark.parametrize("name", ["config_speaker.yaml", "config_speaker_clip.yaml"])
def test_the_real_data_configs_raise_the_element_cap_for_the_default_subset(name):
    """hawkins2020_characterizing has 12,376 trials (RefBank paper, Table 2);
    with all games kept (reference_fraction=0.0) and 60% visible, about 7,426
    visible trials at 768 dimensions, and a two-component mixture spans
    2 x 768 + 2 elements per trial."""
    from auto_psych_harness.config import load_config
    cap = load_config(REFBANK / name).contract_options["max_dist_elements"]
    visible = 12_376 * 0.6
    assert cap >= 1.1 * visible * (2 * 768 + 2)


@pytest.mark.parametrize("name", ["config_speaker.yaml", "config_speaker_clip.yaml"])
def test_the_real_data_configs_suggest_a_critic_with_a_60_s_statistic_limit_for_a_real_search(name):
    """The 2 s default allows ~5 ms per table over 401 tables, too little for 768-D statistics
    (every statistic of the second Della run's critics timed out or was cut down to fit)."""
    import yaml

    from auto_psych_harness.config import DEFAULT_PER_STAT_TIMEOUT_S, load_config
    lines = [line.removeprefix("# ") for line in (REFBANK / name).read_text().splitlines()
             if line.startswith("# critic:")]
    assert len(lines) == 1 and yaml.safe_load(lines[0]) == {"critic": {"enabled": True, "per_stat_timeout_s": 60}}
    assert not load_config(REFBANK / name).critic.enabled   # as written, the seeds only
    assert DEFAULT_PER_STAT_TIMEOUT_S == 2.0


# --- review fixes: clear CLI errors, caches keyed by dataset subset -------------------------------


def test_a_missing_image_folder_or_metadata_file_is_a_clear_error(tmp_path):
    cli = embed_cli()
    data = copy_tables(tmp_path / "d")
    images = tmp_path / "images"
    images.mkdir()

    def run(**kw):
        cli.main(cli.Args(data_dir=data, utterance_model="m", clip=True, **kw), encode_texts=FakeTextEncoder(),
                 encode_images=lambda paths: np.ones((len(paths), 4)))

    with pytest.raises(SystemExit, match=r"--image-dir .*nowhere.* is not a folder"):
        run(image_dir=tmp_path / "nowhere")
    with pytest.raises(SystemExit, match=r"--image-metadata .*absent\.csv.* does not exist"):
        run(image_dir=images, image_metadata=tmp_path / "absent.csv")


def test_metadata_without_the_expected_columns_names_the_file_and_the_columns(tmp_path):
    cli = embed_cli()
    data = copy_tables(tmp_path / "d")
    images = tmp_path / "images"
    images.mkdir()
    meta = tmp_path / "meta.csv"
    pd.DataFrame({"image_id": ["img_01"], "path": ["a.svg"]}).to_csv(meta, index=False)
    with pytest.raises(SystemExit, match=r"meta\.csv.*image_path"):
        cli.main(cli.Args(data_dir=data, utterance_model="m", clip=True, image_dir=images, image_metadata=meta),
                 encode_texts=FakeTextEncoder(), encode_images=lambda paths: np.ones((len(paths), 4)))


def test_a_dataset_subset_has_its_own_cache_name():
    sd = speaker_data()
    assert sd.cache_path(FIXTURE, "utterances", "a/m", datasets=("b2020_x", "a2019_y")).name == \
        "utterances__a--m__a2019_y+b2020_x.npz"
    assert sd.cache_path(FIXTURE, "utterances", "a/m", datasets=None).name == "utterances__a--m.npz"


def test_embedding_a_subset_leaves_the_full_cache_alone_and_the_task_reads_either(tmp_path):
    cli = embed_cli()
    sd = speaker_data()
    data = copy_tables(tmp_path / "d", edit={"trials.csv": lambda t: t.assign(
        dataset_id=np.where(t["game_id"].astype(int) <= 4, "other2020_dataset", t["dataset_id"]))})
    cli.main(cli.Args(data_dir=data, utterance_model="m"), encode_texts=FakeTextEncoder())
    full = sd.cache_path(data, "utterances", "m")
    before = full.read_bytes()
    cli.main(cli.Args(data_dir=data, utterance_model="m", datasets=("other2020_dataset",)),
             encode_texts=FakeTextEncoder())
    assert full.read_bytes() == before
    subset = sd.cache_path(data, "utterances", "m", datasets=("other2020_dataset",))
    assert len(sd.read_cache(subset)["keys"]) == len(sd.speaker_trials(data, datasets=("other2020_dataset",)))
    rows = sd.load_speaker_data(data, utterance_model="m", datasets=("other2020_dataset",),
                                reference_fraction=0.0).rows
    assert set(rows["dataset_id"]) == {"other2020_dataset"}
    subset.unlink()   # without its own cache, a subset reads the full one
    assert len(sd.load_speaker_data(data, utterance_model="m", datasets=("other2020_dataset",),
                                    reference_fraction=0.0).rows) == len(rows)


# --- visible-split LOGO population means and reference_fraction toggle -------------------------------


def test_default_reference_fraction_is_zero_and_invalid_values_raise(tmp_path):
    sd = speaker_data()
    if str(TASK_DIR) not in sys.path:
        sys.path.append(str(TASK_DIR))
    st = importlib.import_module("refbank_speaker_task")
    assert sd.DEFAULT_REFERENCE_FRACTION == 0.0
    task = speaker_task()
    assert task.reference_fraction == 0.0

    data = copy_tables(tmp_path / "d")
    write_fake_utterance_cache(data)
    loaded = sd.load_speaker_data(data, utterance_model="fake-model")
    assert len(loaded.rows) == len(sd.speaker_trials(data))
    assert set(loaded.records) == set(raw("trials.csv")["game_id"])
    assert loaded.reference_means == {} and loaded.reference_counts == {} and loaded.reference_global_mean is None

    for bad in (True, False, -0.1, 1.0, 1.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            st.SpeakerTask(SPEAKER_FIXTURE, utterance_model=FIXTURE_UTTERANCE_MODEL, reference_fraction=bad)
        with pytest.raises(ValueError):
            sd.load_speaker_data(data, utterance_model="fake-model", reference_fraction=bad)


def test_visible_population_stats_computes_exact_logo_means_and_fallbacks():
    sd = speaker_data()
    empty = pd.DataFrame(columns=["game_id", "target", "utterance_embedding"])
    empty_stats = sd.compute_visible_population_stats(empty)
    assert empty_stats.means == {}
    m, c = empty_stats.mean_and_count("g1", "a")
    assert m.shape == (0,) and c == 0

    # Single visible game: LOGO for that game has 0 remaining trials -> zero vector, count 0.
    one_game = pd.DataFrame({
        "game_id": ["g1", "g1"],
        "target": ["a", "b"],
        "utterance_embedding": [np.array([1.0, 3.0]), np.array([3.0, 5.0])],
    })
    one_stats = sd.compute_visible_population_stats(one_game)
    m_in, c_in = one_stats.mean_and_count("g1", "a")
    np.testing.assert_array_equal(m_in, np.array([0.0, 0.0]))
    assert c_in == 0
    m_out, c_out = one_stats.mean_and_count("heldout", "a")
    np.testing.assert_allclose(m_out, np.array([1.0, 3.0]))
    assert c_out == 1

    # Multi-game: target "a" in g1 & g2; target "only_g1" only in g1 -> falls back to LOGO global mean (g2).
    multi = pd.DataFrame({
        "game_id": ["g1", "g1", "g2", "g2"],
        "target": ["a", "only_g1", "a", "b"],
        "utterance_embedding": [
            np.array([10.0, 0.0]),
            np.array([20.0, 20.0]),
            np.array([2.0, 4.0]),
            np.array([6.0, 8.0]),
        ],
    })
    stats = sd.compute_visible_population_stats(multi)
    m, c = stats.mean_and_count("g1", "a")
    np.testing.assert_allclose(m, np.array([2.0, 4.0]))
    assert c == 1
    m, c = stats.mean_and_count("g1", "only_g1")
    np.testing.assert_allclose(m, np.array([4.0, 6.0]))   # mean of g2's trials
    assert c == 0
    m, c = stats.mean_and_count("heldout", "a")
    np.testing.assert_allclose(m, np.array([6.0, 2.0]))   # mean of g1 + g2 for target "a"
    assert c == 2
    m, c = stats.mean_and_count("heldout", "unseen")
    np.testing.assert_allclose(m, np.array([9.5, 8.0]))   # full visible global mean
    assert c == 0
    np.testing.assert_allclose(stats.means["a"], np.array([6.0, 2.0]))
    np.testing.assert_allclose(stats.means["only_g1"], np.array([20.0, 20.0]))
    np.testing.assert_allclose(stats.means["b"], np.array([6.0, 8.0]))


def test_speaker_task_requires_prepare_visible_when_ref_fraction_is_zero_and_handles_empty_rows():
    task = speaker_task()
    df = task.load_data()
    with pytest.raises(RuntimeError, match="prepare_visible"):
        task.context(df.iloc[:2], df.iloc[:0])
    task.prepare_visible(df)
    empty_ctx = task.context(df.iloc[:0], df.iloc[:0])
    assert empty_ctx["population_mean"].shape == (0, 16)
    assert empty_ctx["population_count"].shape == (0,)
    # Reloading resets _visible_stats.
    df2 = task.load_data()
    with pytest.raises(RuntimeError, match="prepare_visible"):
        task.context(df2.iloc[:2], df2.iloc[:0])


def test_visible_split_population_means_have_zero_hidden_or_lockbox_leakage(tmp_path):
    from auto_psych_harness.config import SplitConfig
    from auto_psych_harness.split import assign_splits
    from auto_psych_harness.task import model_data, reveal_steps
    if str(TASK_DIR) not in sys.path:
        sys.path.append(str(TASK_DIR))
    st = importlib.import_module("refbank_speaker_task")
    sd = speaker_data()

    data = tmp_path / "data"
    data.mkdir()
    for name in TABLE_FILES:
        (data / name).write_bytes((SPEAKER_FIXTURE / name).read_bytes())
    utt_src = sd.read_cache(sd.cache_path(SPEAKER_FIXTURE, "utterances", FIXTURE_UTTERANCE_MODEL))
    img_src = sd.read_cache(sd.cache_path(SPEAKER_FIXTURE, "images", FIXTURE_IMAGE_MODEL))
    sd.write_cache(sd.cache_path(data, "images", FIXTURE_IMAGE_MODEL),
                   keys=img_src["keys"], embeddings=img_src["embeddings"], model=FIXTURE_IMAGE_MODEL)

    trials_df = sd.speaker_trials(data)
    assignment = assign_splits(trials_df, "game_id", SplitConfig())
    which = trials_df["game_id"].map(assignment)
    hidden_tids = set(trials_df.loc[which == "hidden", "trial_id"])
    lockbox_tids = set(trials_df.loc[which == "lockbox", "trial_id"])
    # Put extreme sentinel embeddings in hidden (+1e6) and lockbox (-1e6) splits.
    embs = utt_src["embeddings"].copy()
    for i, tid in enumerate(utt_src["keys"].tolist()):
        if tid in hidden_tids:
            embs[i] = 1e6
        elif tid in lockbox_tids:
            embs[i] = -1e6
    sd.write_cache(sd.cache_path(data, "utterances", FIXTURE_UTTERANCE_MODEL),
                   keys=utt_src["keys"], embeddings=embs, model=FIXTURE_UTTERANCE_MODEL, texts=utt_src["texts"])

    task = st.SpeakerTask(data, utterance_model=FIXTURE_UTTERANCE_MODEL, image_model=FIXTURE_IMAGE_MODEL)
    df = task.load_data()
    vis_df = df[df["game_id"].map(assignment) == "visible"].reset_index(drop=True)
    hid_df = df[df["game_id"].map(assignment) == "hidden"].reset_index(drop=True)
    lck_df = df[df["game_id"].map(assignment) == "lockbox"].reset_index(drop=True)
    assert len(vis_df) > 0 and len(hid_df) > 0 and len(lck_df) > 0

    task.prepare_visible(vis_df.copy())
    vis_ctx = model_data(task, vis_df).context
    assert np.all(np.abs(vis_ctx["population_mean"]) < 10.0)
    for k, v in vis_ctx["reference_means"].items():
        assert np.all(np.abs(v) < 10.0), k

    for split_df in (hid_df, lck_df):
        for step in reveal_steps(task, split_df):
            assert np.all(np.abs(step.context["population_mean"]) < 10.0)
            for v in step.context["reference_means"].values():
                assert np.all(np.abs(v) < 10.0)
            for target, pm, pc in zip(step.context["target"], step.context["population_mean"],
                                      step.context["population_count"]):
                vis_target = vis_df[vis_df["target"] == target]
                if len(vis_target):
                    np.testing.assert_allclose(pm, np.mean(np.stack(vis_target["utterance_embedding"]), 0))
                    assert pc == len(vis_target)
                else:
                    np.testing.assert_allclose(pm, np.mean(np.stack(vis_df["utterance_embedding"]), 0))
                    assert pc == 0


def test_reference_fraction_toggle_restores_holdout_behavior():
    from auto_psych_harness.task import model_data
    if str(TASK_DIR) not in sys.path:
        sys.path.append(str(TASK_DIR))
    st = importlib.import_module("refbank_speaker_task")
    task = st.SpeakerTask(SPEAKER_FIXTURE, utterance_model=FIXTURE_UTTERANCE_MODEL,
                          image_model=FIXTURE_IMAGE_MODEL, reference_fraction=0.2)
    df = task.load_data()
    assert len(task._data.reference_means) > 0
    task.prepare_visible(df)
    assert task._visible_stats is None
    ctx = model_data(task, df).context
    for i, target in enumerate(ctx["target"]):
        want = task._data.reference_means.get(target, task._data.reference_global_mean)
        np.testing.assert_array_equal(ctx["population_mean"][i], want)
        assert ctx["population_count"][i] == task._data.reference_counts.get(target, 0)
    assert set(ctx["reference_means"]) == set(task._data.reference_means) & set(task._data.image_embeddings)
