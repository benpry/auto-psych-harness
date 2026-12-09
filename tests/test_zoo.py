import math

import numpy as np
import pytest

from auto_psych_harness.fitting import FitResult
from auto_psych_harness.ledger import Ledger
from auto_psych_harness.ranking import duplicate_of, rank
from auto_psych_harness.zoo import Zoo

GROUPS = np.array(["a", "a", "b", "b", "c", "c"], dtype=object)


def fit(pointwise, params=None):
    return FitResult(params=params or {}, draws={k: [v] for k, v in (params or {}).items()}, train_loglik=-1.0, heldout_pointwise=np.asarray(pointwise, float),
                     heldout_groups=GROUPS, converged=True, trusted=True, reason="", wall_time_s=0.1, fitter="mle")


def test_rank_orders_by_heldout_loglik_with_clustered_gaps():
    best = fit([-0.1, -0.2, -0.3, -0.1, -0.2, -0.2])
    worse = fit([-0.5, -0.2, -0.3, -0.4, -0.2, -0.6])
    rows = rank({"m_worse": worse, "m_best": best})
    assert [r.entry_id for r in rows] == ["m_best", "m_worse"]
    assert rows[0].gap == 0 and rows[0].gap_se == 0
    per_group = np.array([0.4, 0.3, 0.4])  # best - worse, summed per group
    assert rows[1].gap == pytest.approx(per_group.sum())
    assert rows[1].gap_se == pytest.approx(math.sqrt(3 * per_group.var(ddof=1)))


def test_rank_breaks_exact_ties_by_entry_id():
    rows = rank({"b": fit([-1] * 6), "a": fit([-1] * 6)})
    assert [r.entry_id for r in rows] == ["a", "b"]


def test_duplicate_is_within_tolerance_on_mean_pointwise_difference():
    base = [-0.1, -0.2, -0.3, -0.1, -0.2, -0.2]
    near = [v - 1e-4 for v in base]
    far = [v - 0.01 for v in base]
    zoo = {"seed__x": fit(base)}
    assert duplicate_of(fit(near), zoo, tolerance=1e-3) == "seed__x"
    assert duplicate_of(fit(far), zoo, tolerance=1e-3) is None


def test_duplicates_are_judged_trial_by_trial_not_by_group_sums():
    base = [-0.1, -0.5, -0.3, -0.1, -0.2, -0.2]
    same_group_sums = [-0.5, -0.1, -0.1, -0.3, -0.2, -0.2]  # trials swapped within groups
    assert duplicate_of(fit(same_group_sums), {"seed__x": fit(base)}, tolerance=1e-3) is None


def test_zoo_records_atomically_and_drops_an_unfinished_round(tmp_path, write_model):
    zoo = Zoo(tmp_path / "zoo")
    model = write_model('"""h"""\nPARAMS = {}\n')
    source = model.read_bytes()
    zoo.record("seed__a", source, fit([-1] * 6), {"round": 0})
    zoo.record("round_001__slot_0", source, fit([-0.5] * 6), {"round": 1})
    assert [e.entry_id for e in zoo.entries()] == ["round_001__slot_0", "seed__a"]
    assert zoo.fits()["seed__a"].score == -6
    assert zoo.get("seed__a").model_path.read_text() == model.read_text()
    assert zoo.get("seed__a").origin()["round"] == 0
    assert not any(p.name.startswith(".") for p in (tmp_path / "zoo").iterdir())
    zoo.drop_from_round(1)
    assert [e.entry_id for e in zoo.entries()] == ["seed__a"]


def test_ledger_appends_and_drops_an_unfinished_round(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append({"round": 0, "outcome": "admitted"})
    ledger.append({"round": 1, "outcome": "rejected"})
    ledger.append({"round": 2, "outcome": "rejected"})
    ledger.drop_from_round(1)
    assert [e["round"] for e in ledger.entries()] == [0]
