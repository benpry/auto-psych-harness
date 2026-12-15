"""Composable admission gates for candidate and seed models."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from auto_psych_harness.complexity import CodeComplexity, check_no_hand_set_numbers
from auto_psych_harness.errors import ContractViolation
from auto_psych_harness.fitting import FitResult
from auto_psych_harness.modelfile import ModelFile
from auto_psych_harness.ranking import RankRow, duplicate_of, group_sums

if TYPE_CHECKING:
    from auto_psych_harness.config import RunConfig

ACCEPTANCE_POLICIES = ("all_valid", "within_se", "beats_incumbent_or_simpler", "pareto_frontier")


def _validate_nonneg_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number; got {value!r}")
    return float(value)


@dataclass(frozen=True)
class AcceptanceConfig:
    """Configuration for the post-fit candidate acceptance gate."""

    policy: str = "all_valid"
    max_gap_se: float = 2.0
    min_improvement_se: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.policy, str) or self.policy not in ACCEPTANCE_POLICIES:
            raise ValueError(f"acceptance.policy must be one of {ACCEPTANCE_POLICIES}; got {self.policy!r}")
        object.__setattr__(self, "max_gap_se", _validate_nonneg_finite("acceptance.max_gap_se", self.max_gap_se))
        object.__setattr__(
            self,
            "min_improvement_se",
            _validate_nonneg_finite("acceptance.min_improvement_se", self.min_improvement_se),
        )


@dataclass(frozen=True)
class GateResult:
    """Outcome of a single gate check or a gate pipeline."""

    passed: bool
    reason: str = ""
    detail: str = ""
    error_type: str | None = None


@dataclass(frozen=True)
class GateContext:
    """Inputs made available to pre-fit and post-fit gates."""

    model_file: ModelFile
    source: str | None = None
    complexity: CodeComplexity | None = None
    fit: FitResult | None = None
    zoo_fits: Mapping[str, FitResult] = field(default_factory=dict)
    zoo_complexities: Mapping[str, CodeComplexity] = field(default_factory=dict)
    ranking: Sequence[RankRow] = ()
    incumbent: str | None = None
    is_seed: bool = False
    config: RunConfig | None = None
    fit_detail: str = ""


@runtime_checkable
class Gate(Protocol):
    """One composable admission check."""

    name: str
    applies_to_seeds: bool

    def check(self, ctx: GateContext) -> GateResult: ...


class HandSetNumbersGate:
    """Reject candidate models containing hand-set float literals outside ``PARAMS``."""

    name = "hand_set_numbers"
    applies_to_seeds = False

    def check(self, ctx: GateContext) -> GateResult:
        if ctx.source is None:
            return GateResult(True)
        try:
            check_no_hand_set_numbers(ctx.source, ctx.model_file.name)
        except ContractViolation as exc:
            return GateResult(False, str(exc), detail=str(exc), error_type="HandSetNumbers")
        return GateResult(True)


class FitTrustGate:
    """Reject models whose fit did not converge or produced invalid/non-finite likelihoods."""

    name = "fit_trust"
    applies_to_seeds = True

    def check(self, ctx: GateContext) -> GateResult:
        fit = ctx.fit
        if fit is None:
            return GateResult(False, "the fit is missing", detail="the fit is missing")
        if fit.trusted:
            return GateResult(True)
        detail = ctx.fit_detail
        if not detail:
            if not np.isfinite(fit.train_loglik):
                detail = fit.reason
            elif not np.all(np.isfinite(fit.heldout_pointwise)):
                n_bad = int(np.sum(~np.isfinite(fit.heldout_pointwise)))
                detail = f"{n_bad} held-out log-likelihoods are not finite"
            elif fit.reason == "a held-out log-probability is above 0, which is impossible":
                n_pos = int(np.sum(fit.heldout_pointwise > 1e-9))
                detail = f"{n_pos} held-out log-probabilities are above 0"
            else:
                detail = fit.reason
        return GateResult(
            False,
            f"the fit is not trusted: {fit.reason}",
            detail=f"the fit is not trusted: {detail}",
        )


class DuplicateGate:
    """Reject models whose held-out predictions match an existing zoo entry within tolerance."""

    name = "duplicate"
    applies_to_seeds = True

    def __init__(self, tolerance: float) -> None:
        self.tolerance = float(tolerance)

    def check(self, ctx: GateContext) -> GateResult:
        if ctx.fit is None:
            return GateResult(True)
        twin = duplicate_of(ctx.fit, ctx.zoo_fits, self.tolerance)
        if twin is None:
            return GateResult(True)
        return GateResult(
            False,
            f"duplicate of {twin}: its held-out log-probabilities are within "
            f"{self.tolerance} nats per trial on average",
        )


def _pairwise_gap_se(inc_fit: FitResult, cand_fit: FitResult) -> tuple[float, float]:
    """Return ``(inc_score - cand_score, group_clustered_se)``."""
    inc_sums = group_sums(inc_fit)
    cand_sums = group_sums(cand_fit)
    diffs = np.array([inc_sums[g] - cand_sums[g] for g in sorted(inc_sums)])
    se = math.sqrt(len(diffs) * diffs.var(ddof=1)) if len(diffs) > 1 else 0.0
    return float(inc_fit.score - cand_fit.score), se


def _ast_nodes_for(entry_id: str, ctx: GateContext) -> int | None:
    cx = ctx.zoo_complexities.get(entry_id)
    if cx is not None:
        return cx.ast_nodes
    for row in ctx.ranking:
        if row.entry_id == entry_id:
            return row.ast_nodes
    return None


def _resolve_incumbent(ctx: GateContext) -> tuple[str, FitResult] | None:
    if not ctx.zoo_fits:
        return None
    if ctx.incumbent is not None and ctx.incumbent in ctx.zoo_fits:
        return ctx.incumbent, ctx.zoo_fits[ctx.incumbent]
    if ctx.ranking:
        top_id = ctx.ranking[0].entry_id
        if top_id in ctx.zoo_fits:
            return top_id, ctx.zoo_fits[top_id]
    top_id = min(ctx.zoo_fits, key=lambda eid: (-ctx.zoo_fits[eid].score, eid))
    return top_id, ctx.zoo_fits[top_id]


class AcceptanceGate:
    """Configurable post-fit admission gate comparing candidates against the zoo."""

    name = "acceptance"
    applies_to_seeds = False

    def __init__(self, acceptance: AcceptanceConfig) -> None:
        self.acceptance = acceptance

    def check(self, ctx: GateContext) -> GateResult:
        policy = self.acceptance.policy
        if policy == "all_valid" or ctx.fit is None or not ctx.zoo_fits:
            return GateResult(True)
        if policy == "pareto_frontier":
            return self._check_pareto(ctx)
        inc = _resolve_incumbent(ctx)
        if inc is None:
            return GateResult(True)
        inc_id, inc_fit = inc
        gap, gap_se = _pairwise_gap_se(inc_fit, ctx.fit)
        if policy == "within_se":
            if gap <= self.acceptance.max_gap_se * gap_se:
                return GateResult(True)
            return GateResult(
                False,
                reason=f"not within {self.acceptance.max_gap_se:g} SE of incumbent {inc_id} on held-out score",
                detail=(
                    f"score={ctx.fit.score:.4f}, incumbent={inc_id} ({inc_fit.score:.4f}), "
                    f"gap={gap:.4f}, gap_se={gap_se:.4f}, max_gap_se={self.acceptance.max_gap_se}"
                ),
                error_type="Acceptance",
            )
        # policy == "beats_incumbent_or_simpler"
        improvement = -gap
        if improvement > self.acceptance.min_improvement_se * gap_se:
            return GateResult(True)
        cand_ast = ctx.complexity.ast_nodes if ctx.complexity is not None else None
        inc_ast = _ast_nodes_for(inc_id, ctx)
        simpler = (ctx.fit.n_params < inc_fit.n_params) or (
            cand_ast is not None and inc_ast is not None and cand_ast < inc_ast
        )
        if simpler and gap <= self.acceptance.max_gap_se * gap_se:
            return GateResult(True)
        return GateResult(
            False,
            reason=(
                f"did not beat incumbent {inc_id} by > {self.acceptance.min_improvement_se:g} SE "
                f"or simplify it within {self.acceptance.max_gap_se:g} SE"
            ),
            detail=(
                f"score={ctx.fit.score:.4f}, incumbent={inc_id} ({inc_fit.score:.4f}), "
                f"gap={gap:.4f}, gap_se={gap_se:.4f}, cand_params={ctx.fit.n_params}, "
                f"inc_params={inc_fit.n_params}, cand_ast={cand_ast}, inc_ast={inc_ast}"
            ),
            error_type="Acceptance",
        )

    def _check_pareto(self, ctx: GateContext) -> GateResult:
        cand_fit = ctx.fit
        assert cand_fit is not None
        cand_score = cand_fit.score
        cand_params = cand_fit.n_params
        cand_ast = ctx.complexity.ast_nodes if ctx.complexity is not None else None
        for entry_id in sorted(ctx.zoo_fits):
            z_fit = ctx.zoo_fits[entry_id]
            if z_fit.score < cand_score:
                continue
            z_params = z_fit.n_params
            z_ast = _ast_nodes_for(entry_id, ctx)
            if cand_ast is not None and z_ast is not None:
                no_worse_complexity = z_params <= cand_params and z_ast <= cand_ast
                strictly_simpler = z_params < cand_params or z_ast < cand_ast
            else:
                no_worse_complexity = z_params <= cand_params
                strictly_simpler = z_params < cand_params
            dominated = no_worse_complexity and (z_fit.score > cand_score or strictly_simpler)
            if dominated:
                return GateResult(
                    False,
                    reason=f"dominated on the score-complexity Pareto frontier by {entry_id}",
                    detail=(
                        f"candidate (score={cand_score:.4f}, n_params={cand_params}, ast_nodes={cand_ast}) "
                        f"dominated by {entry_id} (score={z_fit.score:.4f}, n_params={z_params}, ast_nodes={z_ast})"
                    ),
                    error_type="Acceptance",
                )
        return GateResult(True)


def run_gates(gates: Sequence[Gate], ctx: GateContext) -> GateResult:
    """Run ``gates`` in order, skipping seed-exempt gates when ``ctx.is_seed`` is True."""
    for gate in gates:
        if ctx.is_seed and not gate.applies_to_seeds:
            continue
        res = gate.check(ctx)
        if not res.passed:
            return res
    return GateResult(True)


def default_pre_fit_gates(cfg: RunConfig) -> tuple[Gate, ...]:
    """Ordered pre-fit gates for ``cfg``."""
    return (HandSetNumbersGate(),) if cfg.no_hand_set_numbers else ()


def zoo_post_fit_gates(cfg: RunConfig) -> tuple[Gate, ...]:
    """Post-fit gates whose outcomes depend on the zoo state (re-checked on live admission)."""
    return (DuplicateGate(cfg.duplicate_tolerance), AcceptanceGate(cfg.acceptance))


def default_post_fit_gates(cfg: RunConfig) -> tuple[Gate, ...]:
    """Ordered post-fit gates for ``cfg``."""
    return (FitTrustGate(), *zoo_post_fit_gates(cfg))
