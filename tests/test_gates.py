"""Tests for composable Gate protocol, built-in gates, and acceptance policies."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from auto_psych_harness.complexity import CodeComplexity
from auto_psych_harness.config import AcceptanceConfig
from auto_psych_harness.fitting import FitResult
from auto_psych_harness.gates import (
    AcceptanceGate,
    DuplicateGate,
    FitTrustGate,
    Gate,
    GateContext,
    GateResult,
    HandSetNumbersGate,
    run_gates,
)
from auto_psych_harness.modelfile import ModelFile
from auto_psych_harness.ranking import rank

GROUPS = np.array(["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"], dtype=object)


def _fit(pointwise, params=None, *, trusted=True, reason=""):
    p = {"a": 1.0} if params is None else params
    return FitResult(
        params=p,
        draws={k: [v] for k, v in p.items()},
        train_loglik=-1.0,
        heldout_pointwise=np.asarray(pointwise, dtype=float),
        heldout_groups=GROUPS,
        converged=trusted,
        trusted=trusted,
        reason=reason,
        wall_time_s=0.1,
        fitter="mle",
    )


def _cx(ast_nodes: int, n_params: int = 1) -> CodeComplexity:
    return CodeComplexity(
        active_lines=5,
        ast_nodes=ast_nodes,
        halstead_volume=20.0,
        zlib_bytes=40,
        n_params=n_params,
        hand_set_numbers=[],
    )


def _ctx(
    *,
    source: str = '"""Hyp."""\nPARAMS = {"a": (0.0, 1.0)}\n',
    complexity: CodeComplexity | None = None,
    fit: FitResult | None = None,
    zoo_fits: dict[str, FitResult] | None = None,
    zoo_complexities: dict[str, CodeComplexity] | None = None,
    is_seed: bool = False,
) -> GateContext:
    mf = ModelFile("model.py", source.encode("utf-8"), "Hyp.", ("a",))
    fits = zoo_fits or {}
    cxs = zoo_complexities or {}
    ranking = rank(fits, cxs) if fits else []
    incumbent = ranking[0].entry_id if ranking else None
    return GateContext(
        model_file=mf,
        source=source,
        complexity=complexity,
        fit=fit,
        zoo_fits=fits,
        zoo_complexities=cxs,
        ranking=ranking,
        incumbent=incumbent,
        is_seed=is_seed,
    )


def test_builtin_gates_conform_to_gate_protocol():
    gates = [
        HandSetNumbersGate(),
        FitTrustGate(),
        DuplicateGate(tolerance=1e-3),
        AcceptanceGate(AcceptanceConfig()),
    ]
    assert all(isinstance(g, Gate) for g in gates)
    assert HandSetNumbersGate().applies_to_seeds is False
    assert FitTrustGate().applies_to_seeds is True
    assert DuplicateGate(tolerance=1e-3).applies_to_seeds is True
    assert AcceptanceGate(AcceptanceConfig()).applies_to_seeds is False


def test_hand_set_numbers_gate_rejects_candidates_and_skips_seeds():
    bad_src = '"""H."""\nPARAMS = {"a": (0.0, 1.0)}\ndef predict(p, c):\n    return 0.37\n'
    gate = HandSetNumbersGate()
    res = gate.check(_ctx(source=bad_src, is_seed=False))
    assert not res.passed
    assert res.error_type == "HandSetNumbers"
    assert "0.37" in res.reason

    # run_gates skips gates where applies_to_seeds is False when ctx.is_seed is True.
    seed_res = run_gates([gate], _ctx(source=bad_src, is_seed=True))
    assert seed_res.passed


def test_fit_trust_gate_checks_trusted_and_populates_nonfinite_detail():
    gate = FitTrustGate()
    ok = gate.check(_ctx(fit=_fit([-1.0] * 8)))
    assert ok.passed

    bad_fit = _fit(
        [-1.0, float("nan"), -1.0, float("-inf"), -1.0, -1.0, -1.0, -1.0],
        trusted=False,
        reason="the held-out log-likelihood is not finite",
    )
    bad = gate.check(_ctx(fit=bad_fit))
    assert not bad.passed
    assert bad.reason == "the fit is not trusted: the held-out log-likelihood is not finite"
    assert "2 held-out log-likelihoods are not finite" in bad.detail


def test_duplicate_gate_rejects_matching_predictions():
    zoo = {"seed__a": _fit([-1.0] * 8)}
    gate = DuplicateGate(tolerance=1e-3)
    same = gate.check(_ctx(fit=_fit([-1.0] * 8), zoo_fits=zoo))
    assert not same.passed
    assert same.reason.startswith("duplicate of seed__a")

    diff = gate.check(_ctx(fit=_fit([-0.5] * 8), zoo_fits=zoo))
    assert diff.passed


def test_acceptance_gate_all_valid_always_passes():
    zoo = {"inc": _fit([-0.5] * 8, {"a": 1.0})}
    gate = AcceptanceGate(AcceptanceConfig(policy="all_valid"))
    worse = gate.check(_ctx(fit=_fit([-5.0] * 8, {"a": 1.0, "b": 2.0}), zoo_fits=zoo))
    assert worse.passed


def test_acceptance_gate_within_se():
    # Incumbent: per-group sums [-2.0, -2.0, -2.0, -2.0] = -8.0
    # Close candidate: per-group sums [-1.5, -3.5, -1.5, -4.5] = -11.0
    # diffs (inc - cand) = [-0.5, 1.5, -0.5, 2.5] -> gap = 3.0, var(ddof=1) = 2.25, se = sqrt(4 * 2.25) = 3.0.
    # gap=3.0 > max_gap_se=2.0 (would fail unscaled check) yet <= max_gap_se * se = 6.0 -> passes!
    inc = _fit([-1.0] * 8, {"a": 1.0})
    close = _fit([-0.75, -0.75, -1.75, -1.75, -0.75, -0.75, -2.25, -2.25], {"a": 1.0})
    # Far candidate: diffs = [0.5, 2.5, 0.5, 3.5] -> gap = 7.0, se = 3.0 > max_gap_se * se = 6.0 -> rejected!
    far = _fit([-1.25, -1.25, -2.25, -2.25, -1.25, -1.25, -2.75, -2.75], {"a": 1.0})
    zoo = {"inc": inc}

    gate = AcceptanceGate(AcceptanceConfig(policy="within_se", max_gap_se=2.0))
    assert gate.check(_ctx(fit=close, zoo_fits=zoo)).passed
    rejected = gate.check(_ctx(fit=far, zoo_fits=zoo))
    assert not rejected.passed
    assert rejected.error_type == "Acceptance"
    assert "within 2 SE" in rejected.reason
    # Non-leaking reason must not mention group ids or trial indices.
    assert "g1" not in rejected.reason and "g2" not in rejected.reason


def test_acceptance_gate_beats_incumbent_or_simpler():
    # Incumbent: 2 params, ast=50, per-group sums [-2, -2, -2, -2] = -8.0
    inc = _fit([-1.0] * 8, {"a": 1.0, "b": 2.0})
    # Stronger candidate: diffs (cand - inc) = [+1.5, +0.5, +1.0, +0.5] -> sum = +3.5, se = sqrt(4 * var) ~= 0.957
    # 3.5 > 1.0 * 0.957 -> passes!
    stronger = _fit([-0.25, -0.25, -0.75, -0.75, -0.5, -0.5, -0.75, -0.75], {"a": 1.0, "b": 2.0, "c": 3.0})
    # Slightly better candidate (below min_improvement_se=1.0) and NOT simpler (same 2 params, larger ast=80):
    # diffs = [+0.5, -0.5, +0.5, 0.0] -> sum = +0.5, var = 0.229, se ~= 0.957 -> 0.5 <= 1.0 * 0.957 -> rejected!
    tiny_gain = _fit([-0.75, -0.75, -1.25, -1.25, -0.75, -0.75, -1.0, -1.0], {"a": 1.0, "b": 2.0})
    # Simpler candidate (1 param < 2 params) within max_gap_se=2.0 (gap = 0.5, se = 1.0): passes!
    simpler_ok = _fit([-0.75, -0.75, -1.25, -1.25, -1.0, -1.0, -1.25, -1.25], {"a": 1.0})
    # Simpler candidate (2 params, smaller ast=20 < 50) within max_gap_se=2.0: passes!
    simpler_ast_ok = _fit([-0.75, -0.75, -1.25, -1.25, -1.0, -1.0, -1.25, -1.25], {"a": 1.0, "b": 2.0})
    # Simpler candidate too far behind (gap = 8.5, se = 1.0 > 2.0): rejected!
    simpler_far = _fit([-1.75, -1.75, -2.25, -2.25, -2.0, -2.0, -2.25, -2.25], {"a": 1.0})

    zoo = {"inc": inc}
    zoo_cx = {"inc": _cx(50, 2)}
    gate = AcceptanceGate(AcceptanceConfig(policy="beats_incumbent_or_simpler", max_gap_se=2.0, min_improvement_se=1.0))

    assert gate.check(_ctx(fit=stronger, complexity=_cx(80, 3), zoo_fits=zoo, zoo_complexities=zoo_cx)).passed
    res_tiny = gate.check(_ctx(fit=tiny_gain, complexity=_cx(80, 2), zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert not res_tiny.passed
    assert res_tiny.error_type == "Acceptance"
    assert gate.check(_ctx(fit=simpler_ok, complexity=_cx(60, 1), zoo_fits=zoo, zoo_complexities=zoo_cx)).passed
    assert gate.check(_ctx(fit=simpler_ast_ok, complexity=_cx(20, 2), zoo_fits=zoo, zoo_complexities=zoo_cx)).passed
    assert not gate.check(_ctx(fit=simpler_far, complexity=_cx(20, 1), zoo_fits=zoo, zoo_complexities=zoo_cx)).passed


def test_acceptance_gate_pareto_frontier():
    zoo = {
        "m_simple": _fit([-1.0] * 8, {"a": 1.0}),               # score -8.0, n_params=1, ast=30
        "m_complex": _fit([-0.5] * 8, {"a": 1.0, "b": 2.0}),     # score -4.0, n_params=2, ast=60
    }
    zoo_cx = {"m_simple": _cx(30, 1), "m_complex": _cx(60, 2)}
    gate = AcceptanceGate(AcceptanceConfig(policy="pareto_frontier"))

    # Dominated by m_complex (score -5.0 < -4.0, n_params=2 >= 2, ast=70 >= 60): rejected
    dominated = gate.check(_ctx(fit=_fit([-0.625] * 8, {"a": 1.0, "b": 2.0}), complexity=_cx(70, 2), zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert not dominated.passed
    assert "m_complex" in dominated.reason

    # Non-dominated: worse score (-5.0 < -4.0) than m_complex, better than m_simple (-8.0), same params=2, smaller ast=40 < 60 -> NOT dominated!
    tradeoff_ast = gate.check(_ctx(fit=_fit([-0.625] * 8, {"a": 1.0, "b": 2.0}), complexity=_cx(40, 2), zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert tradeoff_ast.passed

    # Non-dominated: strictly better score (-3.0) than everything -> passes even if huge
    new_best = gate.check(_ctx(fit=_fit([-0.375] * 8, {"a": 1.0, "b": 2.0, "c": 3.0}), complexity=_cx(120, 3), zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert new_best.passed

    # Unknown complexity falls back to n_params only:
    # Candidate with complexity=None, n_params=2, score=-5.0 is dominated by m_complex (n_params=2 <= 2, score -4.0 > -5.0).
    unknown_dom = gate.check(_ctx(fit=_fit([-0.625] * 8, {"a": 1.0, "b": 2.0}), complexity=None, zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert not unknown_dom.passed
    # Candidate with complexity=None, n_params=1, score=-5.0 is NOT dominated (m_complex has 2 > 1; m_simple has -8.0 < -5.0).
    unknown_ok = gate.check(_ctx(fit=_fit([-0.625] * 8, {"a": 1.0}), complexity=None, zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert unknown_ok.passed


def test_acceptance_gate_pareto_frontier_tie_handling():
    zoo = {"m": _fit([-0.5] * 8, {"a": 1.0, "b": 2.0})}  # score -4.0, n_params=2, ast=50
    zoo_cx = {"m": _cx(50, 2)}
    gate = AcceptanceGate(AcceptanceConfig(policy="pareto_frontier"))

    # Exact score tie (-4.0), strictly more AST nodes (ast=70 > 50, n_params=2): dominated!
    tie_more_ast = gate.check(_ctx(fit=_fit([-0.5] * 8, {"a": 1.0, "b": 2.0}), complexity=_cx(70, 2), zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert not tie_more_ast.passed
    assert "m" in tie_more_ast.reason

    # Exact score tie (-4.0), strictly more params (n_params=3 > 2, ast=50): dominated!
    tie_more_params = gate.check(_ctx(fit=_fit([-0.5] * 8, {"a": 1.0, "b": 2.0, "c": 3.0}), complexity=_cx(50, 3), zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert not tie_more_params.passed

    # Exact tie on score, n_params, and ast_nodes: NOT dominated (not strictly worse on any dimension).
    exact_tie = gate.check(_ctx(fit=_fit([-0.5] * 8, {"a": 1.0, "b": 2.0}), complexity=_cx(50, 2), zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert exact_tie.passed

    # Score tie, tradeoff (more params=3 > 2, fewer ast=30 < 50): NOT dominated!
    tradeoff = gate.check(_ctx(fit=_fit([-0.5] * 8, {"a": 1.0, "b": 2.0, "c": 3.0}), complexity=_cx(30, 3), zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert tradeoff.passed

    # Unknown AST complexity on tie: dominated iff z_params < cand_params.
    unknown_more_params = gate.check(_ctx(fit=_fit([-0.5] * 8, {"a": 1.0, "b": 2.0, "c": 3.0}), complexity=None, zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert not unknown_more_params.passed
    unknown_same_params = gate.check(_ctx(fit=_fit([-0.5] * 8, {"a": 1.0, "b": 2.0}), complexity=None, zoo_fits=zoo, zoo_complexities=zoo_cx))
    assert unknown_same_params.passed


def test_run_gates_short_circuits_and_respects_applies_to_seeds():
    calls = []

    class RecordingGate:
        def __init__(self, name: str, applies_to_seeds: bool, passed: bool) -> None:
            self.name = name
            self.applies_to_seeds = applies_to_seeds
            self._passed = passed

        def check(self, ctx: GateContext) -> GateResult:
            calls.append(self.name)
            return GateResult(self._passed, reason=f"failed {self.name}" if not self._passed else "")

    g1 = RecordingGate("seed_only_ok", applies_to_seeds=True, passed=True)
    g2 = RecordingGate("cand_only_fail", applies_to_seeds=False, passed=False)
    g3 = RecordingGate("after", applies_to_seeds=True, passed=True)

    res_cand = run_gates([g1, g2, g3], _ctx(is_seed=False))
    assert not res_cand.passed and res_cand.reason == "failed cand_only_fail"
    assert calls == ["seed_only_ok", "cand_only_fail"]

    calls.clear()
    res_seed = run_gates([g1, g2, g3], _ctx(is_seed=True))
    assert res_seed.passed
    assert calls == ["seed_only_ok", "after"]
