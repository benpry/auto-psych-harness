"""Model code runs in a child process that gets visible rows and held-out contexts only."""

import os

import numpy as np
import pytest

from auto_psych_harness.errors import InfrastructureError
from auto_psych_harness.worker import FitJob, run_job

from conftest import LOGISTIC


def job(path, data, **changes):
    fields = dict(model_path=str(path), contract="predictive", family="bernoulli", fitter="mle",
                  fitter_options={}, seed=0, train=data, predict={"hidden": (data.context, len(data))})
    return FitJob(**{**fields, **changes})


def test_a_job_fits_in_a_child_process_and_returns_plain_predictions(write_model, logistic_data, tmp_path):
    marker = tmp_path / "pid.txt"
    source = LOGISTIC + f'\nimport os\nopen({str(marker)!r}, "w").write(str(os.getpid()))\n'
    result = run_job(job(write_model(source), logistic_data))
    assert result["status"] == "ok"
    assert int(marker.read_text()) != os.getpid()
    assert abs(result["params"]["beta"] - 2.0) < 0.6
    assert result["converged"] is True and np.isfinite(result["train_loglik"])
    assert isinstance(result["predictions"]["hidden"], list)
    assert len(result["predictions"]["hidden"]) == len(logistic_data)


def test_given_params_the_job_predicts_without_fitting(write_model, logistic_data):
    result = run_job(job(write_model(LOGISTIC), logistic_data, params={"beta": 1.0}))
    assert result["params"] == {"beta": 1.0}
    expected = 1 / (1 + np.exp(-logistic_data.context["x"]))
    np.testing.assert_allclose(result["predictions"]["hidden"], expected)


def test_an_error_in_model_code_is_a_model_failure(write_model, logistic_data):
    src = '"""h"""\nPARAMS = {}\ndef predict(params, context):\n    return context["width"]\n'
    result = run_job(job(write_model(src), logistic_data))
    assert result["status"] == "model_failure"
    assert result["error_type"] == "KeyError" and "width" in result["reason"]


def test_an_error_in_harness_code_is_reported_as_an_error(write_model, logistic_data):
    result = run_job(job(write_model(LOGISTIC), logistic_data, fitter="no_such_fitter"))
    assert result["status"] == "error" and "no_such_fitter" in result["detail"]


def test_a_worker_that_dies_without_a_result_is_infrastructure(write_model, logistic_data):
    src = '"""h"""\nimport os\nPARAMS = {}\ndef predict(params, context):\n    os._exit(3)\n'
    with pytest.raises(InfrastructureError, match="exit code 3"):
        run_job(job(write_model(src), logistic_data))
