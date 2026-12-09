"""Split a dataset's groups into visible, hidden and lockbox.

The split is always by group (the task's grouping unit: a stimulus, a game, a
problem), never by trial, because trials of one group move together. Three
strategies are supported via ``assign_splits``:

- ``hash`` (the default): each group's split depends only on its own id and the
  seeds, so adding groups (a dataset that grows, like RefBank) never moves an
  existing one:

  - the group goes to the lockbox if ``hash("lockbox", lockbox_seed, id)``
    falls below the lockbox fraction, so runs that differ only in ``seed``
    share one lockbox;
  - otherwise it goes to hidden if ``hash("split", seed, id)`` falls below the
    hidden share of the rest, and to visible if not.

  The two hashes carry different domain labels, so they are independent even
  when ``seed == lockbox_seed`` (without the labels, a group that missed the
  lockbox would also tend to miss hidden). With ``stratify_by``, distinct
  groups are partitioned by their constant stratum column (at least 3 groups
  per stratum), sorted by their domain-labeled hashes within each stratum, and
  sliced to exact per-stratum counts (trading append-stability for exact
  within-stratum balance while still fixing the lockbox by ``lockbox_seed``).
- ``column``: read each group's split directly from a column whose values are
  ``visible``, ``hidden`` or ``lockbox`` and constant within every group.
- ``values``: map values of a constant-per-group column (``by``) to
  ``lockbox_values``, ``hidden_values`` and ``visible_values`` (or all
  remaining values when ``visible_values`` is omitted).
"""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING, Hashable, Iterable

import pandas as pd

if TYPE_CHECKING:
    from auto_psych_harness.config import SplitConfig

SPLITS = ("visible", "hidden", "lockbox")


def _uniform(domain: str, seed: int, group: Hashable) -> float:
    """A number in [0, 1) fixed by the domain label, the seed and the group's id."""
    digest = hashlib.sha256(f"{domain}\0{seed}\0{group}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _validate_fractions(fractions: tuple[float, float, float]) -> None:
    if any(not math.isfinite(f) or f <= 0 for f in fractions):
        raise ValueError(f"split fractions must be positive and finite; got {fractions}")
    if not math.isclose(sum(fractions), 1.0):
        raise ValueError(f"split fractions must sum to 1; got {fractions}")


def _hash_assign(
    groups: Iterable[Hashable],
    fractions: tuple[float, float, float],
    seed: int,
    lockbox_seed: int,
) -> dict[Hashable, str]:
    _, hidden, lockbox = fractions
    hidden_share_of_rest = hidden / (1 - lockbox)
    assignment: dict[Hashable, str] = {}
    for group in set(groups):
        if _uniform("lockbox", lockbox_seed, group) < lockbox:
            assignment[group] = "lockbox"
        elif _uniform("split", seed, group) < hidden_share_of_rest:
            assignment[group] = "hidden"
        else:
            assignment[group] = "visible"
    return assignment


def split_groups(
    groups: Iterable[Hashable],
    fractions: tuple[float, float, float],
    seed: int,
    lockbox_seed: int,
) -> dict[Hashable, str]:
    """Assign every distinct group to ``visible``, ``hidden`` or ``lockbox``.

    ``fractions`` are the (visible, hidden, lockbox) shares of groups, met on
    average. Raises if they do not sum to 1 or a split comes out empty.
    """
    _validate_fractions(fractions)
    assignment = _hash_assign(groups, fractions, seed, lockbox_seed)
    empty = [s for s in SPLITS if s not in assignment.values()]
    if empty:
        raise ValueError(f"{len(assignment)} groups at fractions {fractions} leave {empty} empty")
    return assignment


def _group_attribute(df: pd.DataFrame, group_column: str, groups: pd.Series, col_name: str) -> dict[str, str]:
    """Read a column as strings, requiring it to exist, have no missing values,
    and take a single constant value within every group."""
    if col_name not in df.columns:
        raise ValueError(f"split column {col_name!r} not found in data")
    series = df[col_name]
    if series.isna().any():
        raise ValueError(f"split column {col_name!r} contains missing values")
    vals = series.astype(str)
    mapping: dict[str, str] = {}
    inconsistent: list[str] = []
    for group, val in zip(groups, vals):
        prev = mapping.get(group)
        if prev is None:
            mapping[group] = val
        elif prev != val:
            inconsistent.append(group)
    if inconsistent:
        examples = sorted(set(inconsistent))[:5]
        raise ValueError(
            f"split column {col_name!r} varies within {group_column} "
            f"(for example {examples}); every row of a group must share one value"
        )
    return mapping


def assign_splits(df: pd.DataFrame, group_column: str, split: SplitConfig) -> dict[str, str]:
    """Assign every distinct group (as a string) in ``df`` to ``visible``,
    ``hidden`` or ``lockbox`` according to ``split``.

    Group integrity is enforced for every strategy: any column referenced by
    ``split`` must exist, have no missing values, and be constant within every
    group. All three splits must be non-empty. Raises ``ValueError`` otherwise.
    """
    if group_column not in df.columns:
        raise ValueError(f"group column {group_column!r} not found in data")
    if len(df) == 0:
        raise ValueError("cannot split an empty dataset")
    if df[group_column].isna().any():
        raise ValueError(f"group column {group_column!r} contains missing values")
    groups = df[group_column].astype(str)

    if split.strategy == "hash":
        fractions = (split.visible, split.hidden, split.lockbox)
        if split.stratify_by is None:
            return split_groups(groups, fractions, split.seed, split.lockbox_seed)
        _validate_fractions(fractions)
        _, hidden, lockbox = fractions
        group_to_stratum = _group_attribute(df, group_column, groups, split.stratify_by)
        by_stratum: dict[str, list[str]] = {}
        for group, stratum in group_to_stratum.items():
            by_stratum.setdefault(stratum, []).append(group)
        assignment: dict[str, str] = {}
        for stratum, stratum_groups in by_stratum.items():
            n = len(stratum_groups)
            if n < len(SPLITS):
                raise ValueError(
                    f"stratum {stratum!r} in {split.stratify_by!r} has only {n} group(s); "
                    f"at least {len(SPLITS)} are required to populate all splits"
                )
            by_lockbox = sorted(stratum_groups, key=lambda g: (_uniform("lockbox", split.lockbox_seed, g), str(g)))
            n_lockbox = max(1, min(n - 2, round(n * lockbox)))
            for g in by_lockbox[:n_lockbox]:
                assignment[g] = "lockbox"
            rest = sorted(by_lockbox[n_lockbox:], key=lambda g: (_uniform("split", split.seed, g), str(g)))
            n_hidden = max(1, min(n - n_lockbox - 1, round(n * hidden)))
            for g in rest[:n_hidden]:
                assignment[g] = "hidden"
            for g in rest[n_hidden:]:
                assignment[g] = "visible"
        return assignment

    if split.strategy == "column":
        if not split.column:
            raise ValueError("split.column is required for strategy 'column'")
        assignment = _group_attribute(df, group_column, groups, split.column)
        invalid = sorted(set(assignment.values()) - set(SPLITS))
        if invalid:
            raise ValueError(
                f"split column {split.column!r} has invalid split value(s) {invalid}; allowed: {SPLITS}"
            )
        empty = [s for s in SPLITS if s not in assignment.values()]
        if empty:
            raise ValueError(f"split column {split.column!r} leaves {empty} empty")
        return assignment

    if split.strategy == "values":
        if not split.by:
            raise ValueError("split.by is required for strategy 'values'")
        hidden_set = set(split.hidden_values)
        lockbox_set = set(split.lockbox_values)
        visible_set = None if split.visible_values is None else set(split.visible_values)
        sets = [("hidden_values", hidden_set), ("lockbox_values", lockbox_set)]
        if visible_set is not None:
            sets.append(("visible_values", visible_set))
        for i, (name_a, set_a) in enumerate(sets):
            for name_b, set_b in sets[i + 1:]:
                overlap = sorted(set_a & set_b)
                if overlap:
                    raise ValueError(f"split.{name_a} and split.{name_b} overlap on {overlap}")
        group_to_val = _group_attribute(df, group_column, groups, split.by)
        assignment = {}
        unassigned: set[str] = set()
        for group, val in group_to_val.items():
            if val in lockbox_set:
                assignment[group] = "lockbox"
            elif val in hidden_set:
                assignment[group] = "hidden"
            elif visible_set is None or val in visible_set:
                assignment[group] = "visible"
            else:
                unassigned.add(val)
        if unassigned:
            raise ValueError(
                f"split column {split.by!r} has unassigned value(s) {sorted(unassigned)} "
                f"not in visible_values, hidden_values, or lockbox_values"
            )
        empty = [s for s in SPLITS if s not in assignment.values()]
        if empty:
            raise ValueError(f"split by {split.by!r} leaves {empty} empty")
        return assignment

    raise ValueError(f"unknown split strategy {split.strategy!r}")
