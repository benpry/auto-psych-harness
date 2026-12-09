"""End-to-end tests for the RefBank-shaped mini task fixture (listener choice & message length)."""

import numpy as np
import pytest
from pyprojroot import here

from auto_psych_harness.contracts import get_contract
from auto_psych_harness.families import get_family, nuisance
from auto_psych_harness.fitting import get_fitter
from auto_psych_harness.split import split_groups
from auto_psych_harness.task import load_task, model_data, reveal_steps


def _split_task_data(task):
    df = task.load_data()
    assign = split_groups(df[task.group_column].astype(str), (0.6, 0.2, 0.2), seed=0, lockbox_seed=0)
    which = df[task.group_column].astype(str).map(assign)
    vis_rows = df[which == "visible"].reset_index(drop=True)
    hid_rows = df[which == "hidden"].reset_index(drop=True)
    return vis_rows, hid_rows


def test_refbank_mini_listener_causal_reveal_and_all_fitters():
    from tasks.refbank_mini.task import LISTENER_TASK

    assert LISTENER_TASK.family == "categorical_varying"
    assert LISTENER_TASK.group_column == "game_id"
    assert LISTENER_TASK.order_column == "trial_num"

    vis_rows, hid_rows = _split_task_data(LISTENER_TASK)
    vis = model_data(LISTENER_TASK, vis_rows)
    steps = reveal_steps(LISTENER_TASK, hid_rows)
    assert len(steps) > 1  # multiple sequential trial positions per game

    # Causal check: at step t, every history entry must have strictly earlier trial_num.
    for step in steps:
        trial_nums = step.context["trial_num"]
        for t_cur, hist in zip(trial_nums, step.context["history"]):
            assert all(h["trial_num"] < t_cur for h in hist)
        assert "choice_id" not in step.context and "correct" not in step.context

    family = get_family(LISTENER_TASK.family)
    contract = get_contract("predictive")
    seed_path = LISTENER_TASK.seed_models("predictive")["listener_lexical_history"]
    model = contract.validate(seed_path, vis, family)

    fit_mle = get_fitter("mle", n_starts=3).fit(model, vis, seed=0)
    fit_jax = get_fitter("jax_mle", n_starts=3).fit(model, vis, seed=0)
    assert fit_mle.converged and fit_jax.converged
    assert fit_jax.train_loglik == pytest.approx(fit_mle.train_loglik, rel=1e-4, abs=1e-4)
    for k in model.param_bounds:
        assert fit_jax.params[k] == pytest.approx(fit_mle.params[k], abs=5e-3)

    # Held-out step-by-step scoring beats uniform chance
    hid_y = hid_rows[LISTENER_TASK.response_column].to_numpy(int)
    chance_ll = -np.sum(np.log([len(s) for s in hid_rows["option_set"]]))
    step_lls = []
    for step in steps:
        pred = get_fitter("jax_mle").predict(model, fit_jax.params, step.context, step.n)
        sizes = family.prediction_sizes(step.context, step.n)
        step_lls.append(family.log_prob(hid_y[step.index], pred, sizes, {}))
    heldout_ll = float(np.sum(np.concatenate(step_lls)))
    assert heldout_ll > chance_ll + 10.0

    # NumPyro NUTS also converges and produces valid simplex posterior-mean predictions
    nuts = get_fitter("numpyro_nuts", num_warmup=200, num_samples=250, num_chains=2)
    fit_nuts = nuts.fit(model, vis, seed=0)
    assert fit_nuts.converged and fit_nuts.note == ""
    step0 = steps[0]
    p_post = nuts.predict(model, fit_nuts.params, step0.context, step0.n)
    family.check_prediction(p_post, family.prediction_sizes(step0.context, step0.n))


def test_refbank_mini_message_length_negative_binomial_and_poisson():
    from tasks.refbank_mini.task import MESSAGE_LENGTH_TASK, RefBankMessageLengthTask

    vis_rows, hid_rows = _split_task_data(MESSAGE_LENGTH_TASK)
    vis = model_data(MESSAGE_LENGTH_TASK, vis_rows)
    hid = model_data(MESSAGE_LENGTH_TASK, hid_rows)
    contract = get_contract("predictive")
    seed_path = MESSAGE_LENGTH_TASK.seed_models("predictive")["length_rep_decay"]

    # Negative Binomial beats Poisson on overdispersed message-length counts
    nb_fam = get_family("negative_binomial")
    pois_fam = get_family("poisson")
    nb_model = contract.validate(seed_path, vis, nb_fam)
    pois_model = contract.validate(seed_path, vis, pois_fam)

    fit_nb_jax = get_fitter("jax_mle", n_starts=4).fit(nb_model, vis, seed=0)
    fit_nb_mle = get_fitter("mle", n_starts=4).fit(nb_model, vis, seed=0)
    fit_pois_jax = get_fitter("jax_mle", n_starts=4).fit(pois_model, vis, seed=0)
    assert fit_nb_jax.converged and fit_nb_mle.converged and fit_pois_jax.converged
    assert fit_nb_jax.train_loglik == pytest.approx(fit_nb_mle.train_loglik, rel=1e-4, abs=1e-4)
    assert "dispersion" in fit_nb_jax.params and fit_nb_jax.params["dispersion"] < 10.0
    # Overdispersed counts should be scored strictly better by negative_binomial than poisson
    nb_hid_ll = float(np.sum(nb_model.pointwise_loglik(fit_nb_jax.params, hid)))
    pois_hid_ll = float(np.sum(pois_model.pointwise_loglik(fit_pois_jax.params, hid)))
    assert nb_hid_ll > pois_hid_ll + 5.0

    # NumPyro NUTS recovers negative_binomial parameters including dispersion
    nuts = get_fitter("numpyro_nuts", num_warmup=250, num_samples=300, num_chains=2)
    fit_nuts = nuts.fit(nb_model, vis, seed=0)
    assert fit_nuts.converged and "dispersion" in fit_nuts.params
    assert abs(fit_nuts.params["b"] - fit_nb_jax.params["b"]) < 0.2

    # Poisson task variant loads cleanly too
    pois_task = RefBankMessageLengthTask(family="poisson")
    assert pois_task.family == "poisson"
    assert load_task(here("tests/tasks/refbank_mini/task.py")).name == "refbank_mini_listener"
