"""Split a dataset's groups into visible, hidden and lockbox.

The split is by group (the task's grouping unit: a stimulus, a game, a
problem), never by trial, because trials of one group move together. The
lockbox is drawn first from ``lockbox_seed``, so runs that differ only in
``seed`` share one lockbox and reshuffle only visible vs. hidden.
"""

from __future__ import annotations

import math
from typing import Hashable, Iterable

import numpy as np

SPLITS = ("visible", "hidden", "lockbox")


def split_groups(
    groups: Iterable[Hashable],
    fractions: tuple[float, float, float],
    seed: int,
    lockbox_seed: int,
) -> dict[Hashable, str]:
    """Assign every distinct group to ``visible``, ``hidden`` or ``lockbox``.

    ``fractions`` are (visible, hidden, lockbox) shares of the groups; the
    hidden and lockbox counts are rounded and visible takes the rest. Raises
    if the fractions do not sum to 1 or any split would be empty.
    """
    if not math.isclose(sum(fractions), 1.0):
        raise ValueError(f"split fractions must sum to 1; got {fractions}")
    unique = sorted(set(groups), key=str)
    n = len(unique)
    n_lockbox = round(n * fractions[2])
    n_hidden = round(n * fractions[1])
    if min(n - n_lockbox - n_hidden, n_hidden, n_lockbox) <= 0:
        raise ValueError(f"{n} groups at fractions {fractions} leave a split empty")
    order = np.random.default_rng(lockbox_seed).permutation(n)
    lockbox = [unique[i] for i in order[:n_lockbox]]
    rest = [unique[i] for i in sorted(order[n_lockbox:])]
    order = np.random.default_rng(seed).permutation(len(rest))
    hidden = {rest[i] for i in order[:n_hidden]}
    assignment = {g: "lockbox" for g in lockbox}
    assignment.update({g: "hidden" if g in hidden else "visible" for g in rest})
    return assignment
