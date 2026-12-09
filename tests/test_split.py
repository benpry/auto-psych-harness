import pandas as pd
import pytest
from pyprojroot import here

from auto_psych_harness.config import SplitConfig
from auto_psych_harness.split import assign_splits, split_groups

GROUPS = [f"g{i:03d}" for i in range(200)] * 3  # each group appears on several trials


def shares(assignment):
    n = len(assignment)
    return {s: sum(v == s for v in assignment.values()) / n for s in ("visible", "hidden", "lockbox")}


def test_every_group_gets_one_split_at_about_the_right_fractions():
    many = [f"g{i}" for i in range(4000)]
    assignment = split_groups(many, fractions=(0.6, 0.2, 0.2), seed=1, lockbox_seed=0)
    assert set(assignment) == set(many)
    for split, target in zip(("visible", "hidden", "lockbox"), (0.6, 0.2, 0.2)):
        assert abs(shares(assignment)[split] - target) < 0.03


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_fractions_hold_when_the_run_seed_equals_the_lockbox_seed(seed):
    many = [f"g{i}" for i in range(4000)]
    assignment = split_groups(many, fractions=(0.6, 0.2, 0.2), seed=seed, lockbox_seed=seed)
    for split, target in zip(("visible", "hidden", "lockbox"), (0.6, 0.2, 0.2)):
        assert abs(shares(assignment)[split] - target) < 0.03


def test_adding_groups_never_moves_existing_ones():
    before = split_groups(GROUPS, (0.6, 0.2, 0.2), seed=1, lockbox_seed=0)
    after = split_groups(GROUPS + [f"new{i}" for i in range(50)], (0.6, 0.2, 0.2), seed=1, lockbox_seed=0)
    assert {g: after[g] for g in before} == before


def test_lockbox_is_fixed_by_lockbox_seed_and_shared_across_run_seeds():
    a = split_groups(GROUPS, fractions=(0.6, 0.2, 0.2), seed=1, lockbox_seed=0)
    b = split_groups(GROUPS, fractions=(0.6, 0.2, 0.2), seed=2, lockbox_seed=0)
    lock = lambda x: {g for g, s in x.items() if s == "lockbox"}
    hidden = lambda x: {g for g, s in x.items() if s == "hidden"}
    assert lock(a) == lock(b)
    assert hidden(a) != hidden(b)


def test_split_is_deterministic():
    assert split_groups(GROUPS, (0.6, 0.2, 0.2), 3, 0) == split_groups(GROUPS, (0.6, 0.2, 0.2), 3, 0)


def test_an_empty_split_is_refused():
    with pytest.raises(ValueError, match="empty"):
        split_groups(["a"], fractions=(0.6, 0.2, 0.2), seed=1, lockbox_seed=0)


def test_fractions_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        split_groups(GROUPS, fractions=(0.5, 0.2, 0.2), seed=1, lockbox_seed=0)


def test_assign_splits_hash_matches_split_groups_identically():
    df = pd.read_csv(here("examples/toy_binary/data.csv"), dtype={"stimulus": str})
    cfg = SplitConfig(visible=0.6, hidden=0.2, lockbox=0.2, seed=1, lockbox_seed=0)
    expected = split_groups(df["stimulus"].astype(str), (0.6, 0.2, 0.2), seed=1, lockbox_seed=0)
    assert assign_splits(df, "stimulus", cfg) == expected


def test_assign_splits_hash_stratified_shares_stability_and_lockbox():
    rows = []
    for stratum in ("easy", "hard"):
        for i in range(1500):
            g = f"{stratum}_g{i}"
            rows.append({"group": g, "stratum": stratum, "trial": 0})
            rows.append({"group": g, "stratum": stratum, "trial": 1})
    df = pd.DataFrame(rows)
    cfg1 = SplitConfig(strategy="hash", visible=0.6, hidden=0.2, lockbox=0.2, seed=1, lockbox_seed=0, stratify_by="stratum")
    cfg2 = SplitConfig(strategy="hash", visible=0.6, hidden=0.2, lockbox=0.2, seed=2, lockbox_seed=0, stratify_by="stratum")

    a = assign_splits(df, "group", cfg1)
    b = assign_splits(df, "group", cfg2)
    assert set(a) == set(df["group"])

    for stratum in ("easy", "hard"):
        sub = {g: a[g] for g in a if g.startswith(f"{stratum}_")}
        for split_name, target in zip(("visible", "hidden", "lockbox"), (0.6, 0.2, 0.2)):
            assert abs(shares(sub)[split_name] - target) < 0.04

    # Lockbox is fixed across run seeds; hidden changes.
    assert {g for g, s in a.items() if s == "lockbox"} == {g for g, s in b.items() if s == "lockbox"}
    assert {g for g, s in a.items() if s == "hidden"} != {g for g, s in b.items() if s == "hidden"}

    # Adding groups inside a stratum never moves existing groups.
    extra = pd.DataFrame([{"group": f"easy_new{i}", "stratum": "easy", "trial": 0} for i in range(50)])
    after = assign_splits(pd.concat([df, extra], ignore_index=True), "group", cfg1)
    assert {g: after[g] for g in a} == a


def test_assign_splits_hash_stratified_allows_tiny_stratum_if_overall_populated():
    rows = [{"group": f"m{i}", "stratum": "main"} for i in range(100)]
    rows.append({"group": "solo", "stratum": "tiny"})
    df = pd.DataFrame(rows)
    cfg = SplitConfig(strategy="hash", stratify_by="stratum", seed=1, lockbox_seed=0)
    assignment = assign_splits(df, "group", cfg)
    assert set(assignment) == set(df["group"])
    assert set(assignment.values()) == {"visible", "hidden", "lockbox"}


def test_assign_splits_hash_stratified_refuses_empty_overall_split():
    df = pd.DataFrame([{"group": "g0", "stratum": "a"}])
    cfg = SplitConfig(strategy="hash", stratify_by="stratum")
    with pytest.raises(ValueError, match="empty"):
        assign_splits(df, "group", cfg)


def test_assign_splits_hash_stratified_checks_column_and_group_integrity():
    df = pd.DataFrame({"group": ["g0", "g0", "g1"], "stratum": ["a", "b", "a"]})
    with pytest.raises(ValueError, match="varies"):
        assign_splits(df, "group", SplitConfig(strategy="hash", stratify_by="stratum"))
    with pytest.raises(ValueError, match="not found"):
        assign_splits(df, "group", SplitConfig(strategy="hash", stratify_by="missing"))
    df_na = pd.DataFrame({"group": ["g0", "g1"], "stratum": ["a", None]})
    with pytest.raises(ValueError, match="missing"):
        assign_splits(df_na, "group", SplitConfig(strategy="hash", stratify_by="stratum"))


def test_assign_splits_column_strategy():
    df = pd.DataFrame({
        "group": ["g0", "g0", "g1", "g2", "g2"],
        "split_col": ["visible", "visible", "hidden", "lockbox", "lockbox"],
    })
    cfg = SplitConfig(strategy="column", column="split_col")
    assert assign_splits(df, "group", cfg) == {"g0": "visible", "g1": "hidden", "g2": "lockbox"}


def test_assign_splits_column_errors():
    df_bad_val = pd.DataFrame({"group": ["g0", "g1", "g2"], "s": ["train", "hidden", "lockbox"]})
    with pytest.raises(ValueError, match="invalid"):
        assign_splits(df_bad_val, "group", SplitConfig(strategy="column", column="s"))

    df_varies = pd.DataFrame({"group": ["g0", "g0", "g1", "g2"], "s": ["visible", "hidden", "hidden", "lockbox"]})
    with pytest.raises(ValueError, match="varies"):
        assign_splits(df_varies, "group", SplitConfig(strategy="column", column="s"))

    df_empty = pd.DataFrame({"group": ["g0", "g1"], "s": ["visible", "hidden"]})
    with pytest.raises(ValueError, match="empty"):
        assign_splits(df_empty, "group", SplitConfig(strategy="column", column="s"))

    with pytest.raises(ValueError, match="not found"):
        assign_splits(df_empty, "group", SplitConfig(strategy="column", column="nope"))

    df_na = pd.DataFrame({"group": ["g0", "g1", "g2"], "s": ["visible", None, "lockbox"]})
    with pytest.raises(ValueError, match="missing"):
        assign_splits(df_na, "group", SplitConfig(strategy="column", column="s"))


def test_assign_splits_values_strategy_implicit_and_explicit_visible():
    df = pd.DataFrame({
        "group": ["g0", "g0", "g1", "g2", "g3"],
        "exp": [1, 1, 2, 3, 4],
    })
    cfg_implicit = SplitConfig(strategy="values", by="exp", hidden_values=("2",), lockbox_values=("3",))
    assert assign_splits(df, "group", cfg_implicit) == {
        "g0": "visible",
        "g1": "hidden",
        "g2": "lockbox",
        "g3": "visible",
    }

    cfg_explicit = SplitConfig(
        strategy="values",
        by="exp",
        visible_values=("1", "4"),
        hidden_values=("2",),
        lockbox_values=("3",),
    )
    assert assign_splits(df, "group", cfg_explicit) == {
        "g0": "visible",
        "g1": "hidden",
        "g2": "lockbox",
        "g3": "visible",
    }


def test_assign_splits_values_errors():
    df = pd.DataFrame({"group": ["g0", "g1", "g2", "g3"], "exp": ["a", "b", "c", "d"]})
    # Unassigned value when visible_values is specified: no silently dropped data.
    cfg_drop = SplitConfig(
        strategy="values",
        by="exp",
        visible_values=("a",),
        hidden_values=("b",),
        lockbox_values=("c",),
    )
    with pytest.raises(ValueError, match="unassigned"):
        assign_splits(df, "group", cfg_drop)

    # Empty split when a configured value is absent from the data.
    cfg_empty = SplitConfig(strategy="values", by="exp", hidden_values=("z",), lockbox_values=("c",))
    with pytest.raises(ValueError, match="empty"):
        assign_splits(df, "group", cfg_empty)

    # Varies within group.
    df_varies = pd.DataFrame({"group": ["g0", "g0", "g1", "g2"], "exp": ["a", "b", "b", "c"]})
    with pytest.raises(ValueError, match="varies"):
        assign_splits(df_varies, "group", SplitConfig(strategy="values", by="exp", hidden_values=("b",), lockbox_values=("c",)))

    # Missing by column.
    with pytest.raises(ValueError, match="not found"):
        assign_splits(df, "group", SplitConfig(strategy="values", by="missing", hidden_values=("b",), lockbox_values=("c",)))

    # Missing values in by column.
    df_na = pd.DataFrame({"group": ["g0", "g1", "g2"], "exp": ["a", None, "c"]})
    with pytest.raises(ValueError, match="missing"):
        assign_splits(df_na, "group", SplitConfig(strategy="values", by="exp", hidden_values=("b",), lockbox_values=("c",)))


def test_assign_splits_common_errors():
    df = pd.DataFrame({"other": ["g0"]})
    with pytest.raises(ValueError, match="group column"):
        assign_splits(df, "group", SplitConfig())
    with pytest.raises(ValueError, match="empty"):
        assign_splits(pd.DataFrame({"group": []}), "group", SplitConfig())
    with pytest.raises(ValueError, match="strategy"):
        assign_splits(pd.DataFrame({"group": ["g0"]}), "group", SplitConfig(strategy="bogus"))
