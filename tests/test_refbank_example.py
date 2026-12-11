"""The RefBank example (``examples/refbank``): its loader of a local Redivis
export, the listener-choice task and its seeds, on the synthetic fixture."""

import importlib
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
from pyprojroot import here

from auto_psych_harness.config import SplitConfig
from auto_psych_harness.contracts import get_contract
from auto_psych_harness.families import get_family
from auto_psych_harness.split import assign_splits
from auto_psych_harness.task import load_task, model_data, reveal_steps

REFBANK = here("examples/refbank")
TASK_DIR = REFBANK / "task"
FIXTURE = TASK_DIR / "fixture"
TABLE_FILES = ("trials.csv", "selections.csv", "messages.csv")


def fixture_task():
    return load_task(TASK_DIR / "task_fixture.py")


def refbank_data():
    """The loader module, importable once a task file put its directory on ``sys.path``."""
    if str(TASK_DIR) not in sys.path:
        sys.path.append(str(TASK_DIR))
    return importlib.import_module("refbank_data")


def raw(name):
    return pd.read_csv(FIXTURE / name, dtype=str, keep_default_na=False, na_values=[""])


def copy_fixture(dest, rename=None, edit=None):
    """Copy the fixture's tables to ``dest``; ``rename`` maps a file name to a
    new one, ``edit`` maps a file name to a function applied to its table."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in TABLE_FILES:
        df = raw(name)
        if edit and name in edit:
            df = edit[name](df)
        df.to_csv(dest / ((rename or {}).get(name, name)), index=False)
    return dest


def raw_messages(trial_id):
    """A trial's messages from the raw fixture in message_num order, with their time stamps."""
    m = raw("messages.csv")
    m = m[m["trial_id"] == trial_id].assign(n=lambda d: d["message_num"].astype(int)).sort_values("n")
    return [({"role": r, "text": t}, float(ts)) for r, t, ts in zip(m["role"], m["text"], m["time_stamp"])]


def earliest_selection(trial_id):
    sel = raw("selections.csv")
    return sel.loc[sel["trial_id"] == trial_id, "time_stamp"].astype(float).min()


# --- the loader -------------------------------------------------------------------------------


def test_the_loader_reads_the_export_into_one_row_per_listener_choice():
    df = refbank_data().load_listener_trials(FIXTURE)
    assert {"game_id", "trial_id", "room_num", "trial_num", "rep_num", "player_id", "option_set", "target",
            "messages", "choice_id", "choice_index", "correct"} <= set(df.columns)
    for row in df.itertuples():
        assert row.option_set[row.choice_index] == row.choice_id
        assert row.correct == (row.choice_id == row.target)
        assert row.target in row.option_set
    assert df["option_set"].map(len).nunique() > 1      # option sets vary in size
    assert df["rep_num"].min() == 1 and df["rep_num"].max() > 1
    assert df["game_id"].map(type).eq(str).all() and df["player_id"].map(type).eq(str).all()
    sel = raw("selections.csv").merge(raw("trials.csv"), on="trial_id")
    assert len(sel) > len(df)  # some selections were dropped (timed out, unknown, excluded)


def test_the_loader_drops_timed_out_unknown_and_excluded_choices():
    df = refbank_data().load_listener_trials(FIXTURE)
    sel = raw("selections.csv").merge(raw("trials.csv")[["trial_id", "exclude"]], on="trial_id")
    excluded = sel["exclude"].str.lower().eq("true")
    dropped = sel["selected_image"].isin(["timed_out", "unk"]) | excluded
    assert sel["selected_image"].eq("timed_out").any() and sel["selected_image"].eq("unk").any()
    assert excluded.any()
    assert len(df) == int((~dropped).sum())


def test_by_default_the_current_messages_are_all_the_trials_messages_in_recorded_order(tmp_path):
    shuffled = copy_fixture(tmp_path / "export", edit={"messages.csv": lambda d: d.sample(frac=1, random_state=0)})
    df = refbank_data().load_listener_trials(shuffled)
    late = 0
    for trial_id, messages in zip(df["trial_id"], df["messages"]):
        everything = raw_messages(trial_id)
        assert messages == [m for m, _ in everything]
        late += sum(ts >= earliest_selection(trial_id) for _, ts in everything)
    assert late > 0  # messages sent after the choice are included by default


def test_by_default_time_stamps_are_not_read(tmp_path):
    loader = refbank_data()
    data = copy_fixture(tmp_path / "export", edit={"messages.csv": lambda d: d.drop(columns="time_stamp"),
                                                   "selections.csv": lambda d: d.drop(columns="time_stamp")})
    pd.testing.assert_frame_equal(loader.load_listener_trials(data), loader.load_listener_trials(FIXTURE))
    pd.testing.assert_frame_equal(loader.load_message_lengths(data), loader.load_message_lengths(FIXTURE))
    garbled = copy_fixture(tmp_path / "garbled", edit={"messages.csv": lambda d: d.assign(time_stamp="soon"),
                                                       "selections.csv": lambda d: d.assign(time_stamp=None)})
    pd.testing.assert_frame_equal(loader.load_listener_trials(garbled), loader.load_listener_trials(FIXTURE))


def test_the_time_stamp_filter_keeps_only_messages_sent_before_the_trials_first_choice():
    df = refbank_data().load_listener_trials(FIXTURE, filter_by_time_stamp=True)
    late = 0
    for trial_id, messages in zip(df["trial_id"], df["messages"]):
        first_choice = earliest_selection(trial_id)
        everything = raw_messages(trial_id)
        assert messages == [m for m, ts in everything if ts < first_choice]
        late += len(everything) - len(messages)
    assert late > 0  # the fixture has chat after a choice, which could reveal the outcome


@pytest.mark.parametrize("bad", [None, "soon"])
def test_with_the_time_stamp_filter_a_missing_or_non_numeric_time_is_an_error(tmp_path, bad):
    loader = refbank_data()
    df = loader.load_listener_trials(FIXTURE, filter_by_time_stamp=True)
    trial = df.loc[df["messages"].map(len) >= 2, "trial_id"].iloc[0]
    text = df.loc[df["trial_id"] == trial, "messages"].iloc[0][0]["text"]

    def blank_message(d):
        d = d.copy()
        d.loc[(d["trial_id"] == trial) & (d["text"] == text), "time_stamp"] = bad
        return d

    def blank_choice(d):
        d = d.copy()
        d.loc[d["trial_id"] == trial, "time_stamp"] = bad
        return d

    for name, edit in (("messages.csv", blank_message), ("selections.csv", blank_choice)):
        data = copy_fixture(tmp_path / name, edit={name: edit})
        with pytest.raises(loader.RefBankDataError, match=f"time_stamp.*{trial}.*filter_by_time_stamp"):
            loader.load_listener_trials(data, filter_by_time_stamp=True)
        loader.load_listener_trials(data)  # without the filter, time stamps are not read


@pytest.mark.parametrize("table", ["selections.csv", "messages.csv"])
def test_with_the_time_stamp_filter_a_missing_time_stamp_column_is_named_with_its_file(tmp_path, table):
    loader = refbank_data()
    data = copy_fixture(tmp_path / "export", edit={table: lambda d: d.drop(columns="time_stamp")})
    with pytest.raises(loader.RefBankDataError) as err:
        loader.load_listener_trials(data, filter_by_time_stamp=True)
    assert "time_stamp" in str(err.value) and str(data / table) in str(err.value)


def test_a_target_outside_its_option_set_is_an_error(tmp_path):
    loader = refbank_data()

    def corrupt(d):
        d = d.copy()
        d.loc[d.index[0], "target_image"] = "no_such_target"
        return d

    data = copy_fixture(tmp_path / "export", edit={"trials.csv": corrupt})
    with pytest.raises(loader.RefBankDataError, match="no_such_target"):
        loader.load_listener_trials(data)
    with pytest.raises(loader.RefBankDataError, match="no_such_target"):
        loader.load_message_lengths(data)


def test_two_trials_at_one_game_room_and_trial_number_is_an_error(tmp_path):
    loader = refbank_data()

    def clash(d):
        d = d.copy()
        d.loc[d.index[1], ["game_id", "room_num", "trial_num"]] = d.loc[d.index[0], ["game_id", "room_num", "trial_num"]].values
        return d

    data = copy_fixture(tmp_path / "export", edit={"trials.csv": clash})
    with pytest.raises(loader.RefBankDataError, match="room_num"):
        loader.load_listener_trials(data)


@pytest.mark.parametrize("table, codebook, export", [
    ("trials.csv", "rep_num", "round_num"), ("trials.csv", "option_set", "image_options"),
    ("trials.csv", "target", "target_image"), ("selections.csv", "choice_id", "selected_image"),
    ("messages.csv", "message_number", "message_num"),
])
def test_a_table_with_both_the_codebook_and_the_export_name_of_a_column_is_an_error(tmp_path, table, codebook,
                                                                                       export):
    loader = refbank_data()
    data = copy_fixture(tmp_path / "export", edit={table: lambda d: d.assign(**{codebook: d[export]})})
    with pytest.raises(loader.RefBankDataError, match=f"{codebook}.*{export}"):
        loader.load_listener_trials(data)


def test_the_codebook_name_choices_works_like_selections(tmp_path):
    loader = refbank_data()
    data = copy_fixture(tmp_path / "export", rename={"selections.csv": "choices.csv"})
    pd.testing.assert_frame_equal(loader.load_listener_trials(data), loader.load_listener_trials(FIXTURE))


def test_the_codebook_column_names_work_like_the_export_names(tmp_path):
    loader = refbank_data()
    data = copy_fixture(tmp_path / "export", edit={
        "trials.csv": lambda d: d.rename(columns={"round_num": "rep_num", "image_options": "option_set",
                                                  "target_image": "target"}),
        "selections.csv": lambda d: d.rename(columns={"selected_image": "choice_id"}),
        "messages.csv": lambda d: d.rename(columns={"message_num": "message_number"}),
    })
    pd.testing.assert_frame_equal(loader.load_listener_trials(data), loader.load_listener_trials(FIXTURE))


def test_both_choices_and_selections_tables_is_an_error(tmp_path):
    loader = refbank_data()
    data = copy_fixture(tmp_path / "export")
    shutil.copyfile(data / "selections.csv", data / "choices.csv")
    with pytest.raises(loader.RefBankDataError, match="choices.*selections|selections.*choices"):
        loader.load_listener_trials(data)


def test_a_missing_table_names_every_file_it_looked_for(tmp_path):
    loader = refbank_data()
    data = copy_fixture(tmp_path / "export")
    (data / "selections.csv").unlink()
    with pytest.raises(loader.RefBankDataError) as err:
        loader.load_listener_trials(data)
    message = str(err.value)
    for name in ("selections.csv", "selections.parquet", "choices.csv", "choices.parquet"):
        assert name in message
    assert "Redivis" in message


def test_a_missing_data_directory_points_to_the_readme(tmp_path):
    loader = refbank_data()
    with pytest.raises(loader.RefBankDataError, match="README"):
        loader.load_listener_trials(tmp_path / "nowhere")


@pytest.mark.parametrize("table, column", [
    ("trials.csv", "trial_id"), ("trials.csv", "game_id"), ("trials.csv", "trial_num"),
    ("trials.csv", "round_num"), ("trials.csv", "image_options"), ("trials.csv", "target_image"),
    ("trials.csv", "room_num"), ("trials.csv", "describer"),
    ("selections.csv", "trial_id"), ("selections.csv", "player_id"), ("selections.csv", "selected_image"),
    ("messages.csv", "trial_id"), ("messages.csv", "role"), ("messages.csv", "text"),
    ("messages.csv", "message_num"),
])
def test_a_missing_column_is_named_with_its_table_and_file(tmp_path, table, column):
    loader = refbank_data()
    data = copy_fixture(tmp_path / "export", edit={table: lambda d: d.drop(columns=column)})
    with pytest.raises(loader.RefBankDataError) as err:
        loader.load_listener_trials(data)
    message = str(err.value)
    assert column in message and str(data / table) in message


def test_a_choice_outside_its_option_set_is_an_error(tmp_path):
    loader = refbank_data()

    def corrupt(d):
        d = d.copy()
        d.loc[d["selected_image"].ne("timed_out") & d["selected_image"].ne("unk"), "selected_image"] = "no_such_image"
        return d

    data = copy_fixture(tmp_path / "export", edit={"selections.csv": corrupt})
    with pytest.raises(loader.RefBankDataError, match="no_such_image"):
        loader.load_listener_trials(data)


def test_a_duplicated_trial_id_is_an_error(tmp_path):
    loader = refbank_data()
    data = copy_fixture(tmp_path / "export", edit={"trials.csv": lambda d: pd.concat([d, d.iloc[:1]])})
    with pytest.raises(loader.RefBankDataError, match="trial_id"):
        loader.load_listener_trials(data)


def test_a_parquet_export_reads_like_the_csv_export(tmp_path):
    loader = refbank_data()
    data = tmp_path / "export"
    data.mkdir()
    for name in TABLE_FILES:
        raw(name).to_parquet(data / name.replace(".csv", ".parquet"))
    pd.testing.assert_frame_equal(loader.load_listener_trials(data), loader.load_listener_trials(FIXTURE))


# --- the listener task -------------------------------------------------------------------------


def test_the_listener_task_predicts_the_choice_index_grouped_and_ordered_by_game():
    task = fixture_task()
    assert task.family == "categorical_varying"
    assert task.group_column == "game_id" and task.order_column == "trial_num"
    assert task.response_column == "choice_index"
    assert set(task.response_derived_columns) == {"choice_id", "correct"}
    assert task.description().strip()
    assert len(task.lenses) >= 2 and all(lens.strip() for lens in task.lenses)


def test_no_game_spans_two_splits():
    task = fixture_task()
    df = task.load_data()
    assign = assign_splits(df, task.group_column, SplitConfig())
    which = df[task.group_column].astype(str).map(assign)
    assert set(which) == {"visible", "hidden", "lockbox"}
    assert (df.assign(split=which).groupby("game_id")["split"].nunique() == 1).all()
    assert (df.groupby("trial_id")["game_id"].nunique() == 1).all()


def test_the_context_carries_text_and_the_game_history_but_no_responses_and_no_current_target():
    task = fixture_task()
    df = task.load_data()
    ctx = model_data(task, df).context
    assert set(ctx) == {"game_id", "room_num", "trial_num", "rep_num", "player_id", "option_set", "messages",
                        "history"}
    for t, hist in zip(ctx["trial_num"], ctx["history"]):   # earlier targets only: none from this trial number
        assert all(h["trial_num"] < t for h in hist)
    assert all(len(v) == len(df) for v in ctx.values())
    assert get_family(task.family).prediction_sizes(ctx, len(df)).tolist() == df["option_set"].map(len).tolist()
    assert ctx["messages"] == df["messages"].tolist()
    assert any(m["text"] for msgs in ctx["messages"] for m in msgs)


def test_the_listener_task_ignores_time_stamps_unless_asked_to_filter_by_them():
    refbank_data()  # puts the task directory on sys.path
    ListenerTask = importlib.import_module("refbank_task").ListenerTask
    assert fixture_task().filter_by_time_stamp is False
    assert load_task(TASK_DIR / "task.py").filter_by_time_stamp is False
    filtered = ListenerTask(FIXTURE, filter_by_time_stamp=True).load_data()
    pd.testing.assert_frame_equal(filtered, refbank_data().load_listener_trials(FIXTURE, filter_by_time_stamp=True))
    assert filtered["messages"].map(len).sum() < fixture_task().load_data()["messages"].map(len).sum()


def expected_history(game_id, trial_num, kept):
    """A trial's history from the raw fixture: every trial of its game (every room, excluded and
    dropped ones included) before ``trial_num``, with all its messages and its choices, None
    where the choice was dropped."""
    trials = raw("trials.csv")
    trials = trials[(trials["game_id"] == game_id) & (trials["trial_num"].astype(int) < trial_num)]
    trials = trials.assign(t=trials["trial_num"].astype(int), r=trials["room_num"].astype(int)).sort_values(["t", "r"])
    sel = raw("selections.csv")
    out = []
    for tr in trials.itertuples():
        choices = [{"player_id": p, "choice_id": kept.get((tr.trial_id, p))}
                   for p in sel.loc[sel["trial_id"] == tr.trial_id, "player_id"]]
        out.append({"trial_num": tr.t, "room_num": tr.r, "describer": tr.describer, "rep_num": int(tr.round_num),
                    "target": tr.target_image, "messages": [m for m, _ in raw_messages(tr.trial_id)],
                    "choices": sorted(choices, key=lambda c: c["player_id"])})
    return out


def test_the_history_holds_every_earlier_trial_of_the_game_in_every_room():
    task = fixture_task()
    df = task.load_data()
    trials = raw("trials.csv")
    rooms = trials.groupby(["game_id", "trial_num"])["trial_id"].nunique()
    assert (rooms > 1).any()  # the fixture has multi-room games, where trial_num repeats across rooms
    kept = {(t, p): c for t, p, c in zip(df["trial_id"], df["player_id"], df["choice_id"])}
    ctx = model_data(task, df).context
    multi = {g for g, _ in rooms[rooms > 1].index}
    checked = vanished = 0
    for i, (g, t) in enumerate(zip(ctx["game_id"], ctx["trial_num"])):
        if g in multi or i % 7 == 0:
            want = expected_history(g, int(t), kept)
            assert ctx["history"][i] == want
            checked += 1
            vanished += sum(all(c["choice_id"] is None for c in h["choices"]) for h in want)
    assert checked and vanished  # some earlier trials kept in history had every choice dropped


def test_held_out_trials_are_revealed_causally_with_listeners_of_one_trial_together():
    task = fixture_task()
    df = task.load_data()
    shared = df.groupby(["game_id", "trial_num"]).size()
    assert (shared > 1).any()  # some games have several listeners
    for step in reveal_steps(task, df):
        for t, hist in zip(step.context["trial_num"], step.context["history"]):
            assert all(h["trial_num"] < t for h in hist)
        keys = set(zip(step.context["game_id"], step.context["trial_num"]))
        assert sum(int(shared[k]) for k in keys) == step.n


def test_the_seeds_pass_the_predictive_contract():
    task = fixture_task()
    df = task.load_data()
    data = model_data(task, df)
    seeds = task.seed_models("predictive")
    assert set(seeds) == {"chance", "lexical_entrainment"}
    for path in seeds.values():
        get_contract("predictive").validate(path, data, get_family(task.family))
    assert task.seed_models("torch_distribution") == {}


def test_the_stub_proposals_pass_the_predictive_contract():
    task = fixture_task()
    data = model_data(task, task.load_data())
    proposals = sorted((REFBANK / "proposals").glob("*.py"))
    assert len(proposals) == 2
    for path in proposals:
        get_contract("predictive").validate(path, data, get_family(task.family))


def test_the_task_for_real_data_reads_task_data_and_explains_when_it_is_missing():
    task = load_task(TASK_DIR / "task.py")
    assert task.data_dir == TASK_DIR / "data"
    if not task.data_dir.exists():
        with pytest.raises(refbank_data().RefBankDataError, match="README"):
            task.load_data()


def test_the_fixture_generator_reproduces_the_committed_fixture(tmp_path):
    sys.path.insert(0, str(REFBANK / "data_gen"))
    try:
        make_fixture = importlib.import_module("make_fixture")
    finally:
        sys.path.remove(str(REFBANK / "data_gen"))
    make_fixture.main(make_fixture.Args(out=tmp_path))
    for name in TABLE_FILES:
        assert (tmp_path / name).read_bytes() == (FIXTURE / name).read_bytes(), name


def test_the_fixture_follows_the_refbank_export_schema():
    """Column sets as written by refbank-import's validate.R and merge_and_export.Rmd."""
    assert set(raw("trials.csv").columns) == {
        "trial_id", "condition_id", "game_id", "room_num", "image_options", "target_image", "stage_num",
        "trial_num", "round_num", "exclude", "exclusion_reason", "describer", "matchers", "order_match",
        "dataset_id", "option_set_size"}
    assert set(raw("selections.csv").columns) == {"selection_id", "trial_id", "selected_image", "player_id",
                                                  "time_stamp", "dataset_id"}
    assert set(raw("messages.csv").columns) == {"message_id", "trial_id", "player_id", "role", "text",
                                                "message_num", "message_irrelevant", "time_stamp", "dataset_id"}
    np.testing.assert_array_equal(raw("trials.csv")["option_set_size"].astype(int),
                                  raw("trials.csv")["image_options"].str.split(";").map(len))


def test_a_parquet_export_without_pyarrow_says_how_to_install_it(tmp_path, monkeypatch):
    loader = refbank_data()
    data = tmp_path / "export"
    data.mkdir()
    for name in TABLE_FILES:
        raw(name).to_parquet(data / name.replace(".csv", ".parquet"))

    def no_engine(*args, **kwargs):
        raise ImportError("Unable to find a usable engine")

    monkeypatch.setattr(pd, "read_parquet", no_engine)
    with pytest.raises(loader.RefBankDataError, match="uv sync --extra parquet"):
        loader.load_listener_trials(data)


# --- the message-length task -------------------------------------------------------------------


def length_task():
    return load_task(TASK_DIR / "task_length_fixture.py")


def describer_word_counts():
    """Words in each trial's relevant describer messages, computed from the raw fixture."""
    msgs = raw("messages.csv")
    msgs = msgs[msgs["role"].eq("describer") & ~msgs["message_irrelevant"].str.lower().eq("true")]
    return msgs.groupby("trial_id")["text"].apply(lambda t: sum(len(x.split()) for x in t))


def test_the_message_length_loader_counts_relevant_describer_words_per_trial():
    df = refbank_data().load_message_lengths(FIXTURE)
    trials = raw("trials.csv")
    kept = trials[~trials["exclude"].str.lower().eq("true")]
    counts = describer_word_counts()
    kept = kept[kept["trial_id"].isin(counts.index)]
    assert sorted(df["trial_id"]) == sorted(kept["trial_id"])
    assert df.set_index("trial_id")["message_length"].to_dict() == counts.loc[df["trial_id"]].to_dict()
    assert {"game_id", "trial_id", "room_num", "trial_num", "rep_num", "option_set", "target",
            "message_length"} <= set(df.columns)
    assert raw("messages.csv")["message_irrelevant"].str.lower().eq("true").any()


def test_the_message_length_loader_reads_codebook_names_and_needs_no_choices_table(tmp_path):
    loader = refbank_data()
    data = copy_fixture(tmp_path / "export", edit={
        "trials.csv": lambda d: d.rename(columns={"round_num": "rep_num", "image_options": "option_set",
                                                  "target_image": "target"}),
        "messages.csv": lambda d: d.rename(columns={"message_num": "message_number"}),
    })
    (data / "selections.csv").unlink()
    pd.testing.assert_frame_equal(loader.load_message_lengths(data), loader.load_message_lengths(FIXTURE))


def test_the_message_length_task_predicts_word_counts_from_the_game_so_far():
    task = length_task()
    assert task.family == "negative_binomial" and task.response_column == "message_length"
    assert task.group_column == "game_id" and task.order_column == "trial_num"
    assert task.description().strip() and len(task.lenses) >= 2
    assert task.description() != fixture_task().description()
    df = task.load_data()
    ctx = model_data(task, df).context
    assert set(ctx) == {"game_id", "room_num", "trial_num", "rep_num", "n_options", "target", "history"}
    assert ctx["n_options"].tolist() == df["option_set"].map(len).tolist()
    for step in reveal_steps(task, df):
        for t, hist in zip(step.context["trial_num"], step.context["history"]):
            assert all(h["trial_num"] < t for h in hist)
            assert all(set(h) == {"trial_num", "room_num", "rep_num", "target", "message_length"} for h in hist)
    ctx = model_data(task, df).context
    for i, (g, t) in enumerate(zip(ctx["game_id"], ctx["trial_num"])):
        earlier = df[(df["game_id"] == g) & (df["trial_num"] < t)].sort_values(["trial_num", "room_num"])
        assert [(h["trial_num"], h["room_num"], h["message_length"]) for h in ctx["history"][i]] == list(
            zip(earlier["trial_num"], earlier["room_num"], earlier["message_length"]))


def test_the_message_length_seeds_pass_the_predictive_contract():
    task = length_task()
    df = task.load_data()
    data = model_data(task, df)
    seeds = task.seed_models("predictive")
    assert set(seeds) == {"constant_length", "rep_decay"}
    for path in seeds.values():
        get_contract("predictive").validate(path, data, get_family(task.family))
    assert set(fixture_task().seed_models("predictive")) == {"chance", "lexical_entrainment"}


def test_selections_of_unknown_trials_are_an_error(tmp_path):
    loader = refbank_data()

    def orphan(d):
        extra = d.iloc[:2].copy()
        extra["trial_id"] = ["999001", "999002"]
        return pd.concat([d, extra])

    data = copy_fixture(tmp_path / "export", edit={"selections.csv": orphan})
    with pytest.raises(loader.RefBankDataError, match=r"2 selection.*999001"):
        loader.load_listener_trials(data)
