import pytest

from auto_psych_harness.split import split_groups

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
