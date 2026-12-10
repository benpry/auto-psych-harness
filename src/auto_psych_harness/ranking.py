"""Ranking the zoo and spotting duplicates, from pointwise held-out log-likelihoods.

Ranking is by summed held-out (hidden-split) log-likelihood, highest first,
with ``entry_id`` breaking exact ties. Each entry's gap to the best has a
standard error clustered by group: the trials of one group move together, so
treating them as independent understates the error. A held-out score already
charges for parameters that only fit noise, so there is no penalty term.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from auto_psych_harness.complexity import CodeComplexity
from auto_psych_harness.fitting import FitResult

SELECTION_RULES = ("best", "one_se")


@dataclass(frozen=True)
class RankRow:
    entry_id: str
    score: float
    gap: float      # best's score minus this entry's
    gap_se: float   # group-clustered SE of the gap
    n_params: int
    ast_nodes: int | None = None

    def to_record(self) -> dict:
        record = {
            "entry_id": self.entry_id,
            "score": self.score,
            "gap": self.gap,
            "gap_se": self.gap_se,
            "n_params": self.n_params,
        }
        if self.ast_nodes is not None:
            record["ast_nodes"] = self.ast_nodes
        return record


def group_sums(fit: FitResult) -> dict[str, float]:
    """Held-out log-likelihood summed within each group."""
    sums: dict[str, float] = {}
    for group, value in zip(fit.heldout_groups, fit.heldout_pointwise):
        sums[str(group)] = sums.get(str(group), 0.0) + float(value)
    return sums


def rank(
    fits: Mapping[str, FitResult],
    complexities: Mapping[str, CodeComplexity] | None = None,
) -> list[RankRow]:
    """Every entry, best first, with its clustered gap to the best.

    When ``complexities`` is provided, attaches each entry's active-code
    ``ast_nodes`` to its :class:`RankRow` for reporting and parsimony
    tie-breaking.
    """
    if not fits:
        raise ValueError("cannot rank an empty zoo")
    order = sorted(fits, key=lambda e: (-fits[e].score, e))
    best = group_sums(fits[order[0]])
    rows = []
    for entry_id in order:
        sums = group_sums(fits[entry_id])
        diffs = np.array([best[g] - sums[g] for g in sorted(best)])
        se = math.sqrt(len(diffs) * diffs.var(ddof=1)) if len(diffs) > 1 else 0.0
        cx = complexities.get(entry_id) if complexities is not None else None
        rows.append(
            RankRow(
                entry_id,
                fits[entry_id].score,
                float(diffs.sum()),
                se,
                fits[entry_id].n_params,
                ast_nodes=cx.ast_nodes if cx is not None else None,
            )
        )
    return rows


def select_winner(
    rows: Sequence[RankRow],
    *,
    rule: str = "best",
    parsimony_k: float = 1.0,
) -> RankRow:
    """Select the winning entry from a best-first ranking.

    - ``rule == "best"``: highest score (``rows[0]``).
    - ``rule == "one_se"``: among entries with ``row.gap <= parsimony_k * row.gap_se``
      (``rows[0]`` always qualifies), pick fewest ``n_params``, breaking ties by
      fewest ``ast_nodes`` (if available), then highest ``score``, then ``entry_id``.
    """
    if not rows:
        raise ValueError("cannot select a winner from an empty ranking")
    if not isinstance(rule, str) or rule not in SELECTION_RULES:
        raise ValueError(f"unknown selection rule {rule!r}; expected one of {SELECTION_RULES}")
    if (
        isinstance(parsimony_k, bool)
        or not isinstance(parsimony_k, (int, float))
        or not math.isfinite(parsimony_k)
        or parsimony_k <= 0
    ):
        raise ValueError(f"parsimony_k must be a positive finite number; got {parsimony_k!r}")
    if rule == "best":
        return rows[0]
    eligible = [row for i, row in enumerate(rows) if i == 0 or row.gap <= parsimony_k * row.gap_se]
    return min(
        eligible,
        key=lambda r: (
            r.n_params,
            r.ast_nodes if r.ast_nodes is not None else float("inf"),
            -r.score,
            r.entry_id,
        ),
    )


def duplicate_of(fit: FitResult, zoo: Mapping[str, FitResult], tolerance: float) -> str | None:
    """The first entry (in sorted order) whose held-out log-probabilities
    differ from ``fit``'s by at most ``tolerance`` nats per trial on average:
    two models that score every trial alike make the same predictions,
    whatever their code says. (Group sums could hide differences that cancel
    within a group.)"""
    for entry_id in sorted(zoo):
        if np.mean(np.abs(fit.heldout_pointwise - zoo[entry_id].heldout_pointwise)) <= tolerance:
            return entry_id
    return None
