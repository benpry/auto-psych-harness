from auto_psych_harness.attribution import model_failure_reason
from auto_psych_harness.contracts.predictive import load_module
from auto_psych_harness.errors import ContractViolation


def raise_from(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return exc
    raise AssertionError("no exception")


def test_a_model_failure_is_its_own_reason(tmp_path):
    exc = ContractViolation("bad bounds")
    assert model_failure_reason(exc, tmp_path / "model.py") == "bad bounds"


def test_an_exception_raised_through_the_model_file_is_the_models(write_model):
    path = write_model('"""h"""\nimport numpy as np\ndef predict(p, c):\n    return np.dot([1, 2], [1, 2, 3])\n')
    module, _ = load_module(path)
    exc = raise_from(lambda: module.predict({}, {}))
    reason = model_failure_reason(exc, path)
    assert reason is not None
    assert "ValueError" in reason and "model.py" in reason and "line 4" in reason


def test_an_exception_from_harness_code_is_infrastructure(tmp_path):
    exc = raise_from(lambda: open(tmp_path / "nope.txt"))
    assert model_failure_reason(exc, tmp_path / "model.py") is None
