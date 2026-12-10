"""Tests for ranking, complexity frontier attachment, select_winner, and zoo_table."""

from __future__ import annotations

import numpy as np
import pytest

from auto_psych_harness.complexity import CodeComplexity
from auto_psych_harness.fitting import FitResult
from auto_psych_harness.prompts import zoo_table
from auto_psych_harness.ranking import RankRow, rank, select_winner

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
