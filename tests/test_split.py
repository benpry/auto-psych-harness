import pytest

from auto_psych_harness.split import split_groups

GROUPS = [f"g{i:02d}" for i in range(20)] * 3  # each group appears on several trials


def test_every_group_gets_exactly_one_split_with_the_right_sizes():
    assignment = split_groups(GROUPS, fractions=(0.6, 0.2, 0.2), seed=1, lockbox_seed=0)
    assert set(assignment) == set(GROUPS)
    sizes = {s: sum(v == s for v in assignment.values()) for s in ("visible", "hidden", "lockbox")}
    assert sizes == {"visible": 12, "hidden": 4, "lockbox": 4}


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
        split_groups(["a", "b"], fractions=(0.6, 0.2, 0.2), seed=1, lockbox_seed=0)


def test_fractions_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        split_groups(GROUPS, fractions=(0.5, 0.2, 0.2), seed=1, lockbox_seed=0)
