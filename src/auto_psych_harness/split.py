"""Split a dataset's groups into visible, hidden and lockbox.

The split is by group (the task's grouping unit: a stimulus, a game, a
problem), never by trial, because trials of one group move together.

Each group's split depends only on its own id and the seeds, so adding groups
(a dataset that grows, like RefBank) never moves an existing one:

- the group goes to the lockbox if ``hash("lockbox", lockbox_seed, id)``
  falls below the lockbox fraction, so runs that differ only in ``seed``
  share one lockbox;
- otherwise it goes to hidden if ``hash("split", seed, id)`` falls below the
  hidden share of the rest, and to visible if not.

The two hashes carry different domain labels, so they are independent even
when ``seed == lockbox_seed`` (without the labels, a group that missed the
lockbox would also tend to miss hidden).

The fractions are therefore met on average, not exactly.
"""

from __future__ import annotations

import hashlib
import math
from typing import Hashable, Iterable

SPLITS = ("visible", "hidden", "lockbox")


def _uniform(domain: str, seed: int, group: Hashable) -> float:
    """A number in [0, 1) fixed by the domain label, the seed and the group's id."""
    digest = hashlib.sha256(f"{domain}\0{seed}\0{group}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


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
    if not math.isclose(sum(fractions), 1.0):
        raise ValueError(f"split fractions must sum to 1; got {fractions}")
    _, hidden, lockbox = fractions
    hidden_share_of_rest = hidden / (1 - lockbox)
    assignment = {}
    for group in set(groups):
        if _uniform("lockbox", lockbox_seed, group) < lockbox:
            assignment[group] = "lockbox"
        elif _uniform("split", seed, group) < hidden_share_of_rest:
            assignment[group] = "hidden"
        else:
            assignment[group] = "visible"
    empty = [s for s in SPLITS if s not in assignment.values()]
    if empty:
        raise ValueError(f"{len(assignment)} groups at fractions {fractions} leave {empty} empty")
    return assignment
