"""A fitter's draws (one for MLE, a thinned posterior sample for NUTS) set the held-out
score: each trial's log posterior predictive, log mean_s p(y | theta_s), computed by the
harness from per-draw predictions, with the same draws for hidden and lockbox trials."""

from dataclasses import replace

import numpy as np
import pytest
from pyprojroot import here
from scipy.stats import nbinom, poisson

from auto_psych_harness import loop
from auto_psych_harness.config import AgentConfig, FitterConfig, RunConfig, SplitConfig
from auto_psych_harness.families import get_family
from auto_psych_harness.records import read_json
from auto_psych_harness.task import Step
from auto_psych_harness.worker import FitJob, run_job

from conftest import LOGISTIC
from test_numpyro_nuts import JAX_LOGISTIC


def test_poisson_scores_the_mixture_over_draws_not_the_mean_prediction():
    from auto_psych_harness.families import log_posterior_predictive

    y = np.array([3, 0])
    rates = np.array([[1.0, 2.0], [4.0, 0.5]])  # draw x trial
    got = log_posterior_predictive(get_family("poisson"), y, rates, np.ones(2, dtype=int), {})
    np.testing.assert_allclose(got, np.log(poisson.pmf(y, rates).mean(axis=0)))
    assert not np.allclose(got, poisson.logpmf(y, rates.mean(axis=0)))


def test_negative_binomial_mixes_over_each_draws_own_dispersion():
    from auto_psych_harness.families import log_posterior_predictive

    y = np.array([4, 1, 0])
    means = np.array([[1.0, 2.0, 0.3], [3.0, 0.5, 1.5]])
    r = np.array([2.0, 5.0])
    draws = {"a": [0.1, 0.2], "dispersion": list(r)}
    got = log_posterior_predictive(get_family("negative_binomial"), y, means, np.ones(3, dtype=int), draws)
    pmf = nbinom.pmf(y, r[:, None], r[:, None] / (r[:, None] + means))
    np.testing.assert_allclose(got, np.log(pmf.mean(axis=0)))


def test_one_draw_scores_as_before():
    from auto_psych_harness.families import log_posterior_predictive

    y = np.array([1, 0, 1])
    p = np.array([[0.2, 0.7, 0.9]])
    got = log_posterior_predictive(get_family("bernoulli"), y, p, np.ones(3, dtype=int), {"beta": [1.0]})
    np.testing.assert_allclose(got, np.log([0.2, 0.3, 0.9]))


def held_out_job(path, data, fitter, options):
    x = np.linspace(-2, 2, 7)
    return FitJob(model_path=str(path), contract="predictive", family="bernoulli", fitter=fitter,
                  fitter_options=options, seed=0, train=data, predict={"hidden": [Step({"x": x}, 7, np.arange(7))]}), x


@pytest.mark.slow
def test_a_nuts_job_predicts_once_per_draw_and_given_draws_reproduce_it(write_model, logistic_data):
    options = {"num_warmup": 100, "num_samples": 150, "num_chains": 2, "predictive_draws": 12}
    job, x = held_out_job(write_model(JAX_LOGISTIC), logistic_data, "numpyro_nuts", options)
    result = run_job(job, sandbox=False)
    assert result["status"] == "ok", result
    beta = np.asarray(result["draws"]["beta"])
    assert beta.shape == (12,) and len(set(beta)) > 1
    expected = 1 / (1 + np.exp(-beta[:, None] * x[None, :]))
    np.testing.assert_allclose(result["predictions"]["hidden"], expected, rtol=1e-5)  # the model computes in float32
    again = run_job(replace(job, draws=result["draws"]), sandbox=False)
    assert again["status"] == "ok", again
    assert again["draws"] == result["draws"]
    np.testing.assert_allclose(again["predictions"]["hidden"], result["predictions"]["hidden"])


@pytest.mark.slow
def test_an_mle_job_has_one_draw_at_its_estimate(write_model, logistic_data):
    job, x = held_out_job(write_model(LOGISTIC), logistic_data, "mle", {})
    result = run_job(job, sandbox=False)
    assert result["draws"] == {"beta": [result["params"]["beta"]]}
    np.testing.assert_allclose(result["predictions"]["hidden"],
                               [1 / (1 + np.exp(-result["params"]["beta"] * x))])


def split_responses(task, run_dir, split):
    df = task.load_data()
    groups = read_json(run_dir / "split.json")["groups"]
    rows = df[df[task.group_column].astype(str).map(groups) == split].reset_index(drop=True)
    return rows[task.response_column].to_numpy()


@pytest.mark.slow
def test_nuts_scores_hidden_and_lockbox_trials_with_the_same_draws(tmp_path, monkeypatch):
    from auto_psych_harness.families import log_posterior_predictive
    from tasks.refbank_mini.task import MESSAGE_LENGTH_TASK

    task_file = tmp_path / "task" / "task.py"
    task_file.parent.mkdir()
    task_file.write_text("from tasks.refbank_mini.task import MESSAGE_LENGTH_TASK as TASK\n")
    options = {"num_warmup": 200, "num_samples": 300, "num_chains": 2, "predictive_draws": 25}
    cfg = RunConfig(label="exploratory", run_dir=tmp_path / "run", task=task_file, contract="predictive",
                    fitter=FitterConfig(name="numpyro_nuts", options=options),
                    agent=AgentConfig(backend="stub", options={"proposals": {}}), rounds=1, slots=1,
                    split=SplitConfig(seed=0, lockbox_seed=0))
    jobs = []
    original = loop.run_job

    def recording(job, timeout_s=None, **kwargs):
        result = original(job, timeout_s, **kwargs)
        jobs.append((job, result))
        return result

    monkeypatch.setattr(loop, "run_job", recording)
    summary = loop.run(cfg)
    assert read_json(cfg.run_dir / "run.json")["predictive_draws"] == 25
    [(hidden_job, hidden)] = [(j, r) for j, r in jobs if "hidden" in j.predict]
    [(lockbox_job, lockbox)] = [(j, r) for j, r in jobs if "lockbox" in j.predict]
    assert hidden["status"] == "ok" and lockbox["status"] == "ok"
    assert hidden_job.draws is None
    assert lockbox_job.draws == hidden["draws"] and len(hidden["draws"]["dispersion"]) == 25
    fit = read_json(cfg.run_dir / "zoo/seed__length_rep_decay/fit.json")
    assert fit["draws"] == hidden["draws"]

    family = get_family("negative_binomial")
    for split, result, recorded in (("hidden", hidden, fit["heldout_pointwise"]),
                                    ("lockbox", lockbox, None)):
        y = split_responses(MESSAGE_LENGTH_TASK, cfg.run_dir, split)
        expected = log_posterior_predictive(family, y, result["predictions"][split], result["sizes"][split],
                                            hidden["draws"])
        if recorded is not None:
            np.testing.assert_allclose(recorded, expected)
        else:
            assert summary["lockbox"]["seed__length_rep_decay"]["score"] == pytest.approx(expected.sum())
