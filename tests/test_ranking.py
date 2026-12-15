"""Tests for ranking, complexity frontier attachment, select_winner, and zoo_table."""

from __future__ import annotations

import numpy as np
import pytest

from auto_psych_harness.complexity import CodeComplexity
from auto_psych_harness.fitting import FitResult
from auto_psych_harness.prompts import zoo_table
from auto_psych_harness.ranking import (
    SELECTION_RULES,
    ComplexityPenaltyConfig,
    RankRow,
    rank,
    select_winner,
)

GROUPS = np.array(["g1", "g1", "g2", "g2", "g3", "g3"], dtype=object)


def _fit(pointwise, params):
    return FitResult(
        params=params,
        draws={k: [v] for k, v in params.items()},
        train_loglik=-1.0,
        heldout_pointwise=np.asarray(pointwise, float),
        heldout_groups=GROUPS,
        converged=True,
        trusted=True,
        reason="",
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


def test_rank_is_backwards_compatible_and_attaches_optional_ast_nodes():
    fits = {
        "best": _fit([-0.1, -0.1, -0.2, -0.2, -0.1, -0.1], {"a": 1.0, "b": 2.0}),
        "simpler": _fit([-0.2, -0.1, -0.1, -0.2, -0.2, -0.1], {"a": 1.0}),
    }
    plain = rank(fits)
    assert [r.entry_id for r in plain] == ["best", "simpler"]
    assert all(r.ast_nodes is None for r in plain)
    assert "ast_nodes" not in plain[0].to_record()

    with_cx = rank(fits, complexities={"best": _cx(80, 2), "simpler": _cx(30, 1)})
    assert with_cx[0].ast_nodes == 80
    assert with_cx[1].ast_nodes == 30
    assert with_cx[0].to_record()["ast_nodes"] == 80


def test_select_winner_best_picks_top_row():
    rows = [
        RankRow("complex", score=-10.0, gap=0.0, gap_se=0.0, n_params=5, ast_nodes=120),
        RankRow("simple", score=-10.5, gap=0.5, gap_se=1.0, n_params=1, ast_nodes=25),
    ]
    assert select_winner(rows, rule="best").entry_id == "complex"


def test_select_winner_one_se_picks_fewest_params_within_k_se():
    rows = [
        RankRow("best_3p", score=-10.0, gap=0.0, gap_se=0.0, n_params=3, ast_nodes=80),
        RankRow("within_1p", score=-11.6, gap=1.6, gap_se=2.0, n_params=1, ast_nodes=40),
        RankRow("outside_0p", score=-15.0, gap=5.0, gap_se=2.0, n_params=0, ast_nodes=15),
    ]
    assert select_winner(rows, rule="one_se", parsimony_k=1.0).entry_id == "within_1p"
    # SEs other than 1 make the rule's SE scaling matter. Tighter k excludes within_1p
    # (gap 1.6 > 0.5 * 2.0), leaving best_3p.
    assert select_winner(rows, rule="one_se", parsimony_k=0.5).entry_id == "best_3p"
    # Wider k includes outside_0p (gap 5.0 <= 3.0 * 2.0).
    assert select_winner(rows, rule="one_se", parsimony_k=3.0).entry_id == "outside_0p"


def test_select_winner_one_se_tie_breaks_by_ast_nodes_then_score_then_entry_id():
    rows = [
        RankRow("best", score=-10.0, gap=0.0, gap_se=0.0, n_params=2, ast_nodes=90),
        RankRow("same_p_bigger_ast", score=-10.2, gap=0.2, gap_se=1.0, n_params=1, ast_nodes=60),
        RankRow("same_p_smaller_ast", score=-10.5, gap=0.5, gap_se=1.0, n_params=1, ast_nodes=30),
    ]
    assert select_winner(rows, rule="one_se").entry_id == "same_p_smaller_ast"

    # Tie on n_params and ast_nodes -> higher score wins
    rows_score_tie = [
        RankRow("best", score=-10.0, gap=0.0, gap_se=0.0, n_params=2, ast_nodes=90),
        RankRow("higher_score", score=-10.2, gap=0.2, gap_se=1.0, n_params=1, ast_nodes=30),
        RankRow("lower_score", score=-10.5, gap=0.5, gap_se=1.0, n_params=1, ast_nodes=30),
    ]
    assert select_winner(rows_score_tie, rule="one_se").entry_id == "higher_score"

    # Tie on n_params, ast_nodes (None), and score -> entry_id wins
    rows_id_tie = [
        RankRow("best", score=-10.0, gap=0.0, gap_se=0.0, n_params=2),
        RankRow("z_model", score=-10.2, gap=0.2, gap_se=1.0, n_params=1),
        RankRow("a_model", score=-10.2, gap=0.2, gap_se=1.0, n_params=1),
    ]
    assert select_winner(rows_id_tie, rule="one_se").entry_id == "a_model"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"rule": "aic"}, "selection rule"),
        ({"rule": "one_se", "parsimony_k": 0.0}, "parsimony_k"),
        ({"rule": "one_se", "parsimony_k": -1.0}, "parsimony_k"),
        ({"rule": "one_se", "parsimony_k": True}, "parsimony_k"),
        ({"rule": "one_se", "parsimony_k": float("nan")}, "parsimony_k"),
        ({"rule": "one_se", "parsimony_k": float("inf")}, "parsimony_k"),
    ],
)
def test_select_winner_rejects_invalid_arguments(kwargs, match):
    rows = [RankRow("m", score=-1.0, gap=0.0, gap_se=0.0, n_params=1)]
    with pytest.raises(ValueError, match=match):
        select_winner(rows, **kwargs)


def test_select_winner_rejects_empty_rows():
    with pytest.raises(ValueError, match="empty"):
        select_winner([])


def test_zoo_table_surfaces_ast_nodes():
    rows = [
        RankRow("m1", score=-12.34, gap=0.0, gap_se=0.0, n_params=2, ast_nodes=47),
        RankRow("m2", score=-15.00, gap=2.66, gap_se=1.1, n_params=1, ast_nodes=None),
    ]
    table = zoo_table(rows, {"m1": "First model", "m2": "Second model"}, {"m1": {"b": 1.0}, "m2": {"a": 0.5}})
    assert "ast_nodes" in table
    assert "| 47 |" in table
    assert "| - |" in table


def test_complexity_penalty_config_validation():
    assert "penalized" in SELECTION_RULES
    default = ComplexityPenaltyConfig()
    assert (default.halstead_weight, default.line_weight, default.ast_weight, default.param_weight) == (
        0.0,
        0.0,
        0.0,
        0.0,
    )
    for field in ("halstead_weight", "line_weight", "ast_weight", "param_weight"):
        for bad in (-0.1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match=field):
                ComplexityPenaltyConfig(**{field: bad})


def test_rank_with_complexity_penalty_computes_penalized_score_and_preserves_raw_score():
    fits = {
        "complex": _fit([-0.1, -0.1, -0.1, -0.1, -0.1, -0.1], {"a": 1.0, "b": 2.0, "c": 3.0}),
        "simple": _fit([-0.2, -0.2, -0.2, -0.2, -0.2, -0.2], {"a": 1.0}),
    }
    complexities = {
        "complex": CodeComplexity(
            active_lines=20, ast_nodes=100, halstead_volume=200.0, zlib_bytes=80, n_params=3, hand_set_numbers=[]
        ),
        "simple": CodeComplexity(
            active_lines=4, ast_nodes=20, halstead_volume=30.0, zlib_bytes=30, n_params=1, hand_set_numbers=[]
        ),
    }
    penalty = ComplexityPenaltyConfig(
        halstead_weight=0.01, line_weight=0.1, ast_weight=0.02, param_weight=0.5
    )
    rows = rank(fits, complexities=complexities, penalty=penalty)
    # Raw score order is still highest raw score first.
    assert [r.entry_id for r in rows] == ["complex", "simple"]
    assert rows[0].score == pytest.approx(-0.6)
    assert rows[1].score == pytest.approx(-1.2)
    # complex: -0.6 - (0.01*200 + 0.1*20 + 0.02*100 + 0.5*3) = -0.6 - (2 + 2 + 2 + 1.5) = -8.1
    assert rows[0].penalized_score == pytest.approx(-8.1)
    # simple: -1.2 - (0.01*30 + 0.1*4 + 0.02*20 + 0.5*1) = -1.2 - (0.3 + 0.4 + 0.4 + 0.5) = -2.8
    assert rows[1].penalized_score == pytest.approx(-2.8)
    assert rows[0].to_record()["penalized_score"] == pytest.approx(-8.1)

    winner = select_winner(rows, rule="penalized")
    assert winner.entry_id == "simple"


def test_rank_penalized_score_handles_unknown_complexity():
    fits = {
        "known": _fit([-0.5] * 6, {"a": 1.0}),
        "unknown_cx": _fit([-0.1] * 6, {"a": 1.0, "b": 2.0}),
    }
    complexities = {"known": _cx(20, 1)}

    # With code weights > 0, missing complexity keeps penalized_score=None and ranks last under penalized selection.
    code_pen = ComplexityPenaltyConfig(ast_weight=0.01)
    rows = rank(fits, complexities=complexities, penalty=code_pen)
    by_id = {r.entry_id: r for r in rows}
    assert by_id["unknown_cx"].penalized_score is None
    assert "penalized_score" not in by_id["unknown_cx"].to_record()
    assert by_id["known"].penalized_score == pytest.approx(-3.0 - 0.2)
    assert select_winner(rows, rule="penalized").entry_id == "known"

    # With only param_weight > 0, missing CodeComplexity still allows computing penalized_score via n_params.
    param_only = ComplexityPenaltyConfig(param_weight=1.0)
    rows_param = rank(fits, complexities=complexities, penalty=param_only)
    by_id_param = {r.entry_id: r for r in rows_param}
    assert by_id_param["unknown_cx"].penalized_score == pytest.approx(-0.6 - 2.0)
    assert select_winner(rows_param, rule="penalized").entry_id == "unknown_cx"


def test_select_winner_penalized_tie_breaks_by_raw_score_then_entry_id():
    rows = [
        RankRow("z_high_raw", score=-1.0, gap=0.0, gap_se=0.0, n_params=2, penalized_score=-5.0),
        RankRow("a_low_raw", score=-2.0, gap=1.0, gap_se=0.5, n_params=1, penalized_score=-5.0),
    ]
    assert select_winner(rows, rule="penalized").entry_id == "z_high_raw"

    tied_both = [
        RankRow("z_model", score=-1.0, gap=0.0, gap_se=0.0, n_params=1, penalized_score=-5.0),
        RankRow("a_model", score=-1.0, gap=0.0, gap_se=0.0, n_params=1, penalized_score=-5.0),
    ]
    assert select_winner(tied_both, rule="penalized").entry_id == "a_model"
