"""How a task's held-out trials are revealed step by step (``reveal_steps``)."""

import pandas as pd

from auto_psych_harness.task import model_data, reveal_steps


class Listeners:
    """Several listeners per trial; ``correct`` is derived from the response."""

    group_column = "game"
    response_column = "choice"
    response_derived_columns = ("correct",)
    order_column = "trial"
    family = "bernoulli"

    def context(self, rows, history):
        return {"columns": sorted(rows.columns), "trial": rows["trial"].tolist(),
                "history_trials": history["trial"].tolist(), "history_columns": sorted(history.columns)}


ROWS = pd.DataFrame({
    "game": ["g1", "g1", "g1", "g1", "g2", "g2", "g2"],
    "trial": [0, 0, 1, 1, 0, 1, 2],
    "listener": ["a", "b", "a", "b", "c", "c", "c"],
    "choice": [1, 0, 1, 1, 0, 0, 1],
    "correct": [True, False, True, True, False, False, True],
})


def test_trials_at_the_same_position_are_revealed_together():
    steps = reveal_steps(Listeners(), ROWS)
    assert [s.n for s in steps] == [3, 3, 1]
    assert [sorted(s.index) for s in steps] == [[0, 1, 4], [2, 3, 5], [6]]
    assert steps[1].context["history_trials"] == [0, 0, 0]


def test_responses_and_columns_derived_from_them_stay_out_of_current_trials():
    for step in reveal_steps(Listeners(), ROWS):
        assert "choice" not in step.context["columns"] and "correct" not in step.context["columns"]
        assert "correct" in step.context["history_columns"] and "choice" in step.context["history_columns"]
    visible = model_data(Listeners(), ROWS).context
    assert "correct" not in visible["columns"] and "correct" in visible["history_columns"]
