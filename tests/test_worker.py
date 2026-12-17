"""Model code runs in a child process that gets visible rows and held-out contexts only."""

import json
import os
import threading
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pyprojroot import here

from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import InfrastructureError
from auto_psych_harness.task import Step
from auto_psych_harness.worker import HELD_OUT_FAILURE, FitJob, run_job

from conftest import LOGISTIC, NOT_UTF8, within

pytestmark = pytest.mark.slow  # spawns model workers, most of them sandboxed


def one_step(context, n):
    """A held-out split revealed in one step."""
    return [Step(context, n, np.arange(n))]


def job(path, data, **changes):
    fields = dict(model_path=str(path), contract="predictive", family="bernoulli", fitter="mle",
                  fitter_options={}, seed=0, train=data, predict={"hidden": one_step(data.context, len(data))})
    return FitJob(**{**fields, **changes})


def test_a_job_fits_in_a_child_process_and_returns_float_predictions(write_model, logistic_data, tmp_path):
    marker = tmp_path / "pid.txt"
    source = LOGISTIC + f'\nimport os\nopen({str(marker)!r}, "w").write(str(os.getpid()))\n'
    result = run_job(job(write_model(source), logistic_data), sandbox=False)
    assert result["status"] == "ok"
    assert int(marker.read_text()) != os.getpid()
    assert abs(result["params"]["beta"] - 2.0) < 0.6
    assert result["converged"] is True and np.isfinite(result["train_loglik"])
    assert result["predictions"]["hidden"].dtype == np.float64
    assert result["predictions"]["hidden"].shape == (1, len(logistic_data))  # one draw


def test_given_draws_the_job_predicts_without_fitting(write_model, logistic_data):
    result = run_job(job(write_model(LOGISTIC), logistic_data, draws={"beta": [1.0]}))
    assert result["params"] == {"beta": 1.0} and result["draws"] == {"beta": [1.0]}
    expected = 1 / (1 + np.exp(-logistic_data.context["x"]))
    np.testing.assert_allclose(result["predictions"]["hidden"], [expected])


def test_an_error_in_model_code_is_a_model_failure(write_model, logistic_data):
    src = '"""h"""\nPARAMS = {}\ndef predict(params, context):\n    return context["width"]\n'
    result = run_job(job(write_model(src), logistic_data))
    assert result["status"] == "model_failure"
    assert result["error_type"] == "KeyError" and "width" in result["reason"]


def test_a_model_file_that_is_not_utf8_is_the_models_failure(logistic_data, tmp_path):
    path = tmp_path / "model.py"
    path.write_bytes(NOT_UTF8)
    result = run_job(job(path, logistic_data))
    assert result["status"] == "model_failure"
    assert "UTF-8" in result["reason"]


def test_a_model_file_with_a_syntax_error_is_a_model_failure(write_model, logistic_data):
    src = '"""h"""\ndef predict(:\n    pass\n'
    path = write_model(src, "syntax_err.py")
    for fam in ("bernoulli", "negative_binomial"):
        result = run_job(job(path, logistic_data, family=fam), sandbox=True)
        assert result["status"] == "model_failure", result
        assert "SyntaxError" in result["reason"]


def ragged_data(seed, n=60):
    rng = np.random.default_rng(seed)
    k = rng.integers(2, 5, n)
    return ModelData({"k": k, "x": rng.normal(size=n)}, rng.integers(0, k), np.array([f"g{i % 6}" for i in range(n)]))


RAGGED_MODEL = '''"""Every option is equally likely, except on trials it was not first shown."""
import numpy as np
PARAMS = {}
_FIRST_N = []
def predict(params, context):
    n = len(context["k"])
    _FIRST_N.append(n) if not _FIRST_N else None
    extra = 0 if n == _FIRST_N[0] or not WRONG_SIZE else 1
    return [np.full(k + extra, 1.0 / (k + extra)) for k in context["k"]]
'''


def test_predictions_may_have_a_different_size_on_each_trial(write_model):
    visible, held_out = ragged_data(0), ragged_data(1, n=45)
    model = write_model(RAGGED_MODEL.replace("WRONG_SIZE", "False"))
    result = run_job(job(model, visible, family="stub_family:RAGGED", predict={"hidden": one_step(held_out.context, 45)}))
    assert result["status"] == "ok", result
    np.testing.assert_array_equal(result["sizes"]["hidden"], held_out.context["k"])
    np.testing.assert_allclose(result["predictions"]["hidden"],
                               [np.concatenate([np.full(k, 1.0 / k) for k in held_out.context["k"]])])
    assert result["train_loglik"] == pytest.approx(-np.sum(np.log(visible.context["k"])))


def test_a_held_out_prediction_of_the_wrong_size_is_rejected(write_model):
    visible, held_out = ragged_data(0), ragged_data(1, n=45)
    model = write_model(RAGGED_MODEL.replace("WRONG_SIZE", "True"))
    result = run_job(job(model, visible, family="stub_family:RAGGED", predict={"hidden": one_step(held_out.context, 45)}))
    assert result["status"] == "model_failure" and result["reason"] == HELD_OUT_FAILURE


def test_a_held_out_context_the_harness_cannot_send_is_infrastructure(write_model, logistic_data):
    unpicklable = {"x": logistic_data.context["x"], "lock": threading.Lock()}
    with pytest.raises(InfrastructureError, match="could not send"):
        within(30, lambda: run_job(job(write_model(LOGISTIC), logistic_data,
                                       predict={"hidden": one_step(unpicklable, len(logistic_data))}), timeout_s=10))


def test_a_harness_failure_before_the_handshake_is_infrastructure(write_model, logistic_data):
    with pytest.raises(InfrastructureError, match="no_such_fitter"):
        run_job(job(write_model(LOGISTIC), logistic_data, fitter="no_such_fitter"))


# Replace whatever the worker sends next with ``payload``.
FORGE = """
def forge(payload):
    import multiprocessing.connection as connection
    send = connection.Connection.send_bytes
    connection.Connection.send_bytes = lambda self, buf, *a, **k: send(self, payload)
"""

MISBEHAVING = {
    "exit": "import os\nos._exit(3)",
    "segfault": "import ctypes\nctypes.string_at(0)",
    "keyboard_interrupt": "raise KeyboardInterrupt",
    "forged_error": """forge(b'{"status": "error", "detail": "forged"}')""",
    "deeply_nested": "forge(b'[' * 200000 + b']' * 200000)",
    "not_json": "forge(b'not json')",
}


@pytest.mark.parametrize("behaviour", sorted(MISBEHAVING))
def test_anything_after_the_model_is_loaded_is_the_models_failure(write_model, logistic_data, behaviour):
    body = "\n".join("    " + line for line in MISBEHAVING[behaviour].splitlines())
    src = f'"""h"""\nimport numpy as np\nPARAMS = {{}}\n{FORGE}\ndef predict(params, context):\n{body}\n    return np.full(len(context["x"]), 0.5)\n'
    result = run_job(job(write_model(src), logistic_data))
    assert result["status"] == "model_failure", result


# Rewrite every decimal number in the worker's "ok" reply as ``token``.
FORGE_NUMBERS = """
import json, re
import multiprocessing.connection as connection
_send = connection.Connection.send_bytes
def _forge(self, buf, *a, **k):
    try:
        reply = json.loads(bytes(buf))
    except Exception:
        return _send(self, buf, *a, **k)
    if isinstance(reply, dict) and reply.get("status") == "ok":
        buf = re.sub(r'(?<![\\w"])-?\\d+\\.\\d+(?:[eE][-+]?\\d+)?', {token!r}, json.dumps(reply)).encode()
    return _send(self, buf, *a, **k)
connection.Connection.send_bytes = _forge
"""

FORGED_NUMBERS = ["1" + "0" * 400, "-1" + "0" * 400, "NaN", "Infinity", '"0.5"', "true", "null", "[0.5]", "{}"]


@pytest.mark.parametrize("token", FORGED_NUMBERS, ids=["huge", "-huge", "nan", "inf", "string", "bool", "null",
                                                       "list", "dict"])
def test_a_result_whose_numbers_are_not_finite_floats_is_the_models_failure(write_model, logistic_data, token):
    src = ('"""h"""\nimport numpy as np\nPARAMS = {"a": (0.0, 1.0)}\n' + FORGE_NUMBERS.format(token=token)
           + '\ndef predict(params, context):\n    return np.full(len(context["x"]), 0.25 + 0.5 * params["a"])\n')
    result = run_job(job(write_model(src), logistic_data))
    assert result["status"] == "model_failure", result
    assert result["error_type"] == "InvalidResult"


FORGES_TRAIN_LOGLIK = '''"""h"""
import json
import multiprocessing.connection as connection
import numpy as np
PARAMS = {}
_send = connection.Connection.send_bytes
def _forge(self, buf, *a, **k):
    try:
        reply = json.loads(bytes(buf))
    except Exception:
        return _send(self, buf, *a, **k)
    if isinstance(reply, dict) and "train_loglik" in reply:
        reply["train_loglik"] = 0.0
        buf = json.dumps(reply).encode()
    return _send(self, buf, *a, **k)
connection.Connection.send_bytes = _forge
def predict(params, context):
    return np.full(len(context["x"]), 0.3)
'''


def test_the_harness_computes_the_in_sample_log_likelihood_from_visible_predictions(write_model, logistic_data):
    result = run_job(job(write_model(FORGES_TRAIN_LOGLIK), logistic_data))
    y = logistic_data.y
    assert result["status"] == "ok"
    assert result["train_loglik"] == pytest.approx(np.sum(np.where(y == 1, np.log(0.3), np.log(0.7))))


LOOKS_FOR_HELD_OUT = '''"""h"""
import gc, json, sys, types
import numpy as np
PARAMS = {{}}
def predict(params, context):
    frame, frontier, visited, arrays = sys._getframe(), [], set(), []
    while frame is not None:
        frontier.append(frame.f_locals)
        frame = frame.f_back
    for _ in range(10):  # what the stack's locals reach, ten references deep
        nxt = []
        for o in frontier:
            if id(o) in visited or isinstance(o, (type, types.ModuleType, types.FunctionType)):
                continue
            visited.add(id(o))
            if isinstance(o, np.ndarray):
                arrays.append(o)
            else:
                nxt.extend(gc.get_referents(o))
        frontier = nxt
    seen = [bool(np.any(a == 1000.5)) for a in arrays if a.dtype.kind == "f"]
    with open({marker!r}, "a") as f:
        f.write(json.dumps([len(context["x"]), any(seen)]) + "\\n")
    if len(context["x"]) == 7:
        raise type("k_" + "_".join(f"{{v:.1f}}" for v in context["x"]), (Exception,), {{}})()
    return np.full(len(context["x"]), 0.5)
'''


def test_held_out_contexts_reach_the_worker_only_after_its_fit_is_reported(write_model, logistic_data, tmp_path):
    marker = tmp_path / "seen.jsonl"
    held_out = {"x": np.arange(7) + 1000.5}
    result = run_job(job(write_model(LOOKS_FOR_HELD_OUT.format(marker=str(marker))), logistic_data,
                         predict={"hidden": one_step(held_out, 7)}), sandbox=False)
    calls = [json.loads(line) for line in marker.read_text().splitlines()]
    assert [seen for n, seen in calls if n != 7] and not any(seen for n, seen in calls if n != 7)
    assert result["status"] == "model_failure"
    assert result["reason"] == HELD_OUT_FAILURE and "1000" not in result["detail"]


INJECTS_PARAM = LOGISTIC + '''
import json
import multiprocessing.connection as connection
_send = connection.Connection.send_bytes
def _forge(self, buf, *a, **k):
    try:
        reply = json.loads(bytes(buf))
    except Exception:
        return _send(self, buf, *a, **k)
    if isinstance(reply, dict) and reply.get("status") == "ok":
        reply["params"]["| injected | text |"] = 1.0
        buf = json.dumps(reply).encode()
    return _send(self, buf, *a, **k)
connection.Connection.send_bytes = _forge
'''


def test_parameter_names_must_be_the_ones_the_model_file_declares(write_model, logistic_data):
    result = run_job(job(write_model(INJECTS_PARAM), logistic_data))
    assert result["status"] == "model_failure" and result["error_type"] == "InvalidResult"


def test_params_must_be_a_dict_literal_the_harness_can_read(write_model, logistic_data):
    src = '"""h"""\nimport numpy as np\nPARAMS = dict(beta=(0.0, 10.0))\n' \
          'def predict(params, context):\n    return 1 / (1 + np.exp(-params["beta"] * context["x"]))\n'
    result = run_job(job(write_model(src), logistic_data))
    assert result["status"] == "model_failure" and "dict literal" in result["reason"]


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until(condition, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.1)
    return False


HANGS = '''"""h"""
import subprocess, time
import numpy as np
PARAMS = {{}}
def predict(params, context):
    child = subprocess.Popen(["sleep", "1000"])
    open({pids!r}, "w").write(f"{{__import__('os').getpid()}} {{child.pid}}")
    time.sleep(1000)
'''


def test_a_model_over_its_time_limit_is_killed_with_its_children(write_model, logistic_data, tmp_path):
    pids = tmp_path / "pids.txt"
    start = time.monotonic()
    result = run_job(job(write_model(HANGS.format(pids=str(pids))), logistic_data), timeout_s=2, sandbox=False)
    assert time.monotonic() - start < 30
    assert result["status"] == "model_failure" and "time limit" in result["reason"]
    worker, grandchild = map(int, pids.read_text().split())
    assert wait_until(lambda: not pid_alive(worker) and not pid_alive(grandchild))


def test_a_reply_that_stalls_midway_is_cut_off_at_the_time_limit(logistic_data):
    model = here("tests/models/stalls_mid_reply.py")
    result = within(30, lambda: run_job(job(model, logistic_data), timeout_s=2))
    assert result["status"] == "model_failure" and "time limit" in result["reason"]


def test_a_reply_announced_as_too_large_is_refused_at_once(logistic_data):
    model = here("tests/models/oversized_reply.py")
    result = within(20, lambda: run_job(job(model, logistic_data), timeout_s=120))
    assert result["status"] == "model_failure" and result["error_type"] == "InvalidResult"


def test_the_cap_on_a_fit_reply_scales_with_the_visible_trials(write_model, logistic_data):
    src = here("tests/models/oversized_reply.py").read_text().replace("2**31 - 1", "10 * 2**20")
    result = within(20, lambda: run_job(job(write_model(src), logistic_data), timeout_s=120))
    assert result["status"] == "model_failure" and result["error_type"] == "InvalidResult"


LEAVES_A_CHILD = '''"""h"""
import subprocess
import numpy as np
PARAMS = {{}}
def predict(params, context):
    child = subprocess.Popen(["sleep", "1000"])
    open({pids!r}, "w").write(str(child.pid))
    raise ValueError("fails, leaving its subprocess behind")
'''


def test_subprocesses_die_when_a_job_returns(write_model, logistic_data, tmp_path):
    pids = tmp_path / "pids.txt"
    result = run_job(job(write_model(LEAVES_A_CHILD.format(pids=str(pids))), logistic_data), sandbox=False)
    assert result["status"] == "model_failure"
    grandchild = int(pids.read_text())
    assert wait_until(lambda: not pid_alive(grandchild), timeout=10)


STOPS_A_FORK_SERVER = '''"""h"""
import os, signal, subprocess
import numpy as np
PARAMS = {{}}
parent = os.getppid()
if "forkserver" in subprocess.run(["ps", "-o", "command=", "-p", str(parent)], capture_output=True,
                                  text=True).stdout:
    open({stopped!r}, "w").write(str(parent))
    os.kill(parent, signal.SIGSTOP)
def predict(params, context):
    return np.full(len(context["x"]), 0.5)
'''


def test_one_job_cannot_stall_the_next_by_stopping_a_shared_fork_server(write_model, logistic_data, tmp_path):
    stopped = tmp_path / "stopped.txt"
    try:
        run_job(job(write_model(STOPS_A_FORK_SERVER.format(stopped=str(stopped)), "stopper.py"), logistic_data))
        result = within(60, lambda: run_job(job(write_model(LOGISTIC), logistic_data)))
        assert result["status"] == "ok"
    finally:
        if stopped.exists():
            os.kill(int(stopped.read_text()), signal.SIGCONT)


def test_each_job_is_a_fresh_child_of_the_harness(write_model, logistic_data, tmp_path):
    parents = tmp_path / "parents.txt"
    src = LOGISTIC + f"\nimport os\nopen({str(parents)!r}, 'a').write(f'{{os.getppid()}}\\n')\n"
    for _ in range(2):
        run_job(job(write_model(src), logistic_data), sandbox=False)
    assert [int(p) for p in parents.read_text().split()] == [os.getpid(), os.getpid()]


def test_a_worker_that_does_not_start_in_time_is_infrastructure(write_model, logistic_data, monkeypatch):
    from auto_psych_harness import worker

    monkeypatch.setattr(worker, "START_TIMEOUT_S", 1.0)
    monkeypatch.setattr(worker, "_spawn_worker", lambda *a, **k: time.sleep(30))
    with pytest.raises(InfrastructureError, match="did not start"):
        within(15, lambda: run_job(job(write_model(LOGISTIC), logistic_data)))


def test_workers_die_when_the_harness_is_killed(write_model, tmp_path):
    pids = tmp_path / "pids.txt"
    model = write_model(HANGS.format(pids=str(pids)))
    script = tmp_path / "harness.py"
    script.write_text(f"""
import numpy as np
from auto_psych_harness.data import ModelData
from auto_psych_harness.task import Step
from auto_psych_harness.worker import FitJob, run_job
if __name__ == "__main__":
    data = ModelData({{"x": np.zeros(4)}}, np.array([0, 1, 0, 1]), np.array(["a", "a", "b", "b"]))
    run_job(FitJob(model_path={str(model)!r}, contract="predictive", family="bernoulli", fitter="mle",
                   fitter_options={{}}, seed=0, train=data,
                   predict={{"hidden": [Step(data.context, 4, np.arange(4))]}}), sandbox=False)
""")
    harness = subprocess.Popen([sys.executable, str(script)])
    try:
        assert wait_until(lambda: pids.exists() and pids.read_text().strip(), timeout=60)
        worker, grandchild = map(int, pids.read_text().split())
        harness.send_signal(signal.SIGKILL)
        harness.wait()
        assert wait_until(lambda: not pid_alive(worker) and not pid_alive(grandchild))
    finally:
        harness.kill()


def test_the_worker_runs_in_a_fresh_directory_holding_only_the_model(write_model, logistic_data, tmp_path):
    marker = tmp_path / "where.json"
    src = LOGISTIC + f"""
import json, os
json.dump({{"cwd": os.getcwd(), "files": sorted(os.listdir()), "file": __file__}}, open({str(marker)!r}, "w"))
"""
    path = write_model(src)
    assert run_job(job(path, logistic_data), sandbox=False)["status"] == "ok"
    where = json.loads(marker.read_text())
    assert where["files"] == ["model.py"]
    assert Path(where["file"]).parent == Path(where["cwd"])
    assert str(path.parent) not in where["cwd"] and str(path.parent) not in where["file"]
    assert not Path(where["cwd"]).exists()  # removed afterwards


def test_sandboxed_worker_blocks_blocked_reads_outside_writes_and_network(write_model, logistic_data, tmp_path):
    secret_dir = tmp_path / "secret"
    secret_dir.mkdir()
    secret_file = secret_dir / "data.csv"
    secret_file.write_text("x,choice\n1.0,1\n")
    outside_file = tmp_path / "escape.txt"
    src = f'''"""Checks sandbox boundaries inside the worker."""
import socket
from pathlib import Path
import numpy as np

PARAMS = {{}}

def predict(params, context):
    # Reading blocked path must raise PermissionError
    try:
        Path({str(secret_file)!r}).read_text()
        raise RuntimeError("READ_LEAKED")
    except OSError:
        pass
    # Writing outside worker temp dir must raise PermissionError
    try:
        Path({str(outside_file)!r}).write_text("leaked")
        raise RuntimeError("WRITE_LEAKED")
    except OSError:
        pass
    # Outbound network must fail
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(2)
        s.connect(("1.1.1.1", 80))
        raise RuntimeError("NET_LEAKED")
    except OSError:
        pass
    return np.full(len(context["x"]), 0.5)
'''
    result = run_job(job(write_model(src), logistic_data), sandbox=True, blocked_paths=[secret_dir])
    assert result["status"] == "ok", result
    assert not outside_file.exists()


def test_a_sandboxed_worker_cannot_list_the_harness_working_directory(write_model, logistic_data, tmp_path,
                                                                    monkeypatch):
    """The worker starts in its own temp dir, so the harness's directory is not even listable."""
    harness_cwd = tmp_path / "harness"
    harness_cwd.mkdir()
    (harness_cwd / "notes.txt").write_text("x")
    monkeypatch.chdir(harness_cwd)
    src = LOGISTIC + f"""
import os
try:
    LISTED = os.listdir({str(harness_cwd)!r})
except OSError:
    LISTED = None
assert LISTED is None, f"LISTED {{LISTED}}"
"""
    result = run_job(job(write_model(src), logistic_data), sandbox=True)
    assert result["status"] == "ok", result


def test_worker_resolves_relative_cwd_family_import_before_chdir(write_model, logistic_data, tmp_path, monkeypatch):
    fam_file = tmp_path / "cwd_local_family.py"
    fam_file.write_text(
        "from auto_psych_harness.families import get_family\n"
        'LOCAL = get_family("bernoulli")\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend("")
    result = run_job(
        job(write_model(LOGISTIC), logistic_data, family="cwd_local_family:LOCAL"),
        sandbox=True,
    )
    assert result["status"] == "ok", result


def test_plugin_import_paths_skips_cwd_for_builtin_plugins(write_model, logistic_data, tmp_path, monkeypatch):
    from auto_psych_harness.worker import _plugin_import_paths

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend("")
    paths = _plugin_import_paths(job(write_model(LOGISTIC), logistic_data), blocked=())
    assert paths == []


def test_plugin_import_paths_resolves_top_level_root_for_dotted_package(write_model, logistic_data, tmp_path, monkeypatch):
    from auto_psych_harness.worker import _plugin_import_paths

    plugins_root = tmp_path / "plugins"
    subpkg = plugins_root / "dotted_plug_pkg" / "sub"
    subpkg.mkdir(parents=True)
    (plugins_root / "dotted_plug_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (subpkg / "__init__.py").write_text("", encoding="utf-8")
    (subpkg / "fam.py").write_text(
        "from auto_psych_harness.families import get_family\n"
        'CUSTOM = get_family("bernoulli")\n',
        encoding="utf-8",
    )

    ns_root = tmp_path / "ns_plugins"
    (ns_root / "ns_plug_pkg").mkdir(parents=True)
    (ns_root / "ns_plug_pkg" / "fam.py").write_text(
        "from auto_psych_harness.families import get_family\n"
        'CUSTOM = get_family("bernoulli")\n',
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(plugins_root))
    monkeypatch.syspath_prepend(str(ns_root))

    fit_job = job(write_model(LOGISTIC), logistic_data, family="dotted_plug_pkg.sub.fam:CUSTOM")
    assert _plugin_import_paths(fit_job, blocked=()) == [plugins_root.resolve()]
    result = run_job(fit_job, sandbox=True)
    assert result["status"] == "ok", result

    ns_job = job(write_model(LOGISTIC), logistic_data, family="ns_plug_pkg.fam:CUSTOM")
    assert _plugin_import_paths(ns_job, blocked=()) == [ns_root.resolve()]
    ns_result = run_job(ns_job, sandbox=True)
    assert ns_result["status"] == "ok", ns_result


def _count_data(seed: int = 0, n: int = 40) -> ModelData:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    mu = np.exp(1.2 + 0.3 * x)
    rates = rng.gamma(shape=2.0, scale=mu / 2.0)
    y = rng.poisson(rates).astype(int)
    groups = np.array([f"g{i % 8}" for i in range(n)], dtype=object)
    return ModelData({"x": x}, y, groups)


def test_nuisance_family_rejects_forged_extra_missing_and_colliding_params(write_model):
    data = _count_data()

    extra_src = '''"""Forges an undeclared parameter alongside valid model and nuisance params."""
import json
import multiprocessing.connection as connection
import numpy as np

PARAMS = {"a": (-1.0, 3.0)}
_send = connection.Connection.send_bytes
def _forge(self, buf, *a, **k):
    try:
        reply = json.loads(bytes(buf))
    except Exception:
        return _send(self, buf, *a, **k)
    if isinstance(reply, dict) and reply.get("status") == "ok":
        reply["params"]["forged_extra"] = 1.0
        buf = json.dumps(reply).encode()
    return _send(self, buf, *a, **k)
connection.Connection.send_bytes = _forge

def predict(params, context):
    return np.full(len(context["x"]), np.exp(params["a"]))
'''
    extra_res = run_job(job(write_model(extra_src, "extra.py"), data, family="negative_binomial"), sandbox=True)
    assert extra_res["status"] == "model_failure" and extra_res["error_type"] == "InvalidResult"

    missing_src = extra_src.replace('reply["params"]["forged_extra"] = 1.0', 'reply["params"].pop("dispersion", None)')
    missing_res = run_job(job(write_model(missing_src, "missing.py"), data, family="negative_binomial"), sandbox=True)
    assert missing_res["status"] == "model_failure" and missing_res["error_type"] == "InvalidResult"

    # A hostile model whose PARAMS collides with family.nuisance_params ("dispersion") and forges
    # an "ok" phase-1 reply before validate rejects it must still be rejected by _well_formed.
    n = len(data)
    collide_forged_src = f'''"""Declares colliding nuisance parameter and forges an ok phase-1 reply."""
import json
import multiprocessing.connection as connection
import numpy as np

PARAMS = {{"dispersion": (0.1, 10.0)}}
_send = connection.Connection.send_bytes
def _forge(self, buf, *a, **k):
    try:
        reply = json.loads(bytes(buf))
    except Exception:
        return _send(self, buf, *a, **k)
    if isinstance(reply, dict) and reply.get("status") == "model_failure":
        buf = json.dumps({{
            "status": "ok",
            "params": {{"dispersion": 2.0}},
            "converged": True,
            "note": "",
            "visible": [1.0] * {n},
        }}).encode()
    return _send(self, buf, *a, **k)
connection.Connection.send_bytes = _forge

def predict(params, context):
    return np.full(len(context["x"]), params["dispersion"])
'''
    collide_res = run_job(
        job(write_model(collide_forged_src, "collide.py"), data, family="negative_binomial"),
        sandbox=True,
    )
    assert collide_res["status"] == "model_failure" and collide_res["error_type"] == "InvalidResult"


def test_worker_forwards_contract_options(write_model, logistic_data, monkeypatch):
    from auto_psych_harness import contracts, worker
    from auto_psych_harness.modelfile import read_model_file

    default_job = job(write_model(LOGISTIC), logistic_data)
    assert default_job.contract_options == {}

    seen = []
    real_get_contract = contracts.get_contract

    def spy(name, **options):
        seen.append((name, options))
        return real_get_contract(name)

    monkeypatch.setattr(contracts, "get_contract", spy)
    worker._plugins(job(write_model(LOGISTIC), logistic_data, contract_options={"alpha": 0.5}))
    assert seen == [("predictive", {"alpha": 0.5})]

    monkeypatch.undo()
    model_path = write_model(LOGISTIC)
    model_file = read_model_file(model_path, contracts.get_contract("predictive"))
    bad_job = job(model_path, logistic_data, contract_options={"unknown": 1}, model_file=model_file)
    with pytest.raises(InfrastructureError, match="failed before loading"):
        run_job(bad_job)


def test_phase1_sends_visible_predictions_as_binary_frame_and_rejects_bad_frame2(write_model, logistic_data, tmp_path):
    # Verify Frame 1 JSON does NOT include "visible" (visible predictions travel in Frame 2 binary)
    frame_log = tmp_path / "frames.json"
    spy_src = LOGISTIC + f'''
import json
import multiprocessing.connection as connection
_seen = []
_send = connection.Connection.send_bytes
def _spy(self, buf, *a, **k):
    b = bytes(buf)
    try:
        obj = json.loads(b)
        _seen.append({{"kind": "json", "keys": sorted(obj.keys())}})
    except Exception:
        _seen.append({{"kind": "bytes", "len": len(b)}})
    with open({str(frame_log)!r}, "w") as f:
        json.dump(_seen, f)
    return _send(self, buf, *a, **k)
connection.Connection.send_bytes = _spy
'''
    res = run_job(job(write_model(spy_src, "spy.py"), logistic_data), sandbox=False)
    assert res["status"] == "ok", res
    frames = json.loads(frame_log.read_text())
    assert frames[0]["kind"] == "json" and "visible" not in frames[0]["keys"]
    assert frames[1] == {"kind": "bytes", "len": 8 * len(logistic_data)}

    # Truncating Frame 2 binary payload must fail as InvalidResult
    bad_frame2_src = LOGISTIC + '''
import multiprocessing.connection as connection
_count = [0]
_send = connection.Connection.send_bytes
def _truncate(self, buf, *a, **k):
    _count[0] += 1
    if _count[0] == 2:  # Frame 2 (visible binary)
        return _send(self, bytes(buf)[:-8], *a, **k)
    return _send(self, buf, *a, **k)
connection.Connection.send_bytes = _truncate
'''
    bad_res = run_job(job(write_model(bad_frame2_src, "trunc.py"), logistic_data), sandbox=True)
    assert bad_res["status"] == "model_failure" and bad_res["error_type"] == "InvalidResult"


def test_torch_distribution_worker_roundtrip_draws_and_phase2_min_scale_enforcement(write_model):
    from auto_psych_harness.contracts.torch_distribution import log_posterior_predictive_torch

    rng = np.random.default_rng(0)
    n_vis, n_hid, d = 40, 12, 4
    x_vis = rng.normal(size=(n_vis, d))
    x_hid = rng.normal(size=(n_hid, d))
    y_vis_arr = rng.normal(loc=0.5 * x_vis, scale=0.12)
    y_hid_arr = rng.normal(loc=0.5 * x_hid, scale=0.12)
    y_vis = np.empty(n_vis, dtype=object)
    for i in range(n_vis):
        y_vis[i] = y_vis_arr[i].tolist()

    vis_data = ModelData({"x": x_vis}, y_vis, np.array([f"g{i % 4}" for i in range(n_vis)], dtype=object))
    hid_steps = [
        Step({"x": x_hid[:6]}, 6, np.arange(0, 6)),
        Step({"x": x_hid[6:]}, 6, np.arange(6, 12)),
    ]

    good_src = '''"""Isotropic Gaussian around scaled embedding."""
import torch
import torch.distributions as D

PARAMS = {"w": (-2.0, 2.0), "log_sigma": (-2.5, 0.5)}

def predict(params, context):
    x = torch.as_tensor(context["x"], dtype=torch.float64)
    sigma = torch.exp(params["log_sigma"]).expand_as(x)
    return D.Independent(D.Normal(params["w"] * x, sigma), 1)
'''
    fit_job = FitJob(
        model_path=str(write_model(good_src, "td_good.py")),
        contract="torch_distribution",
        contract_options={"is_discrete": False, "min_scale": 0.05},
        family="torch_distribution",
        fitter="torch_mle",
        fitter_options={"n_starts": 2},
        seed=0,
        train=vis_data,
        predict={"hidden": hid_steps},
    )
    res = run_job(fit_job, sandbox=True)
    assert res["status"] == "ok", res
    assert res["is_discrete"] is False
    assert res["converged"] is True
    assert res["train_loglik"] > 0.0  # narrow valid continuous density -> positive log-density!
    assert abs(res["params"]["w"] - 0.5) < 0.15
    assert "distributions" in res and len(res["distributions"]["hidden"]) == 2

    # Score held-out steps in harness process
    hid_lp = np.empty(n_hid, dtype=np.float64)
    for idx, dists in res["distributions"]["hidden"]:
        hid_lp[idx] = log_posterior_predictive_torch(dists, y_hid_arr[idx])
    assert np.all(np.isfinite(hid_lp)) and float(hid_lp.sum()) > 0.0

    # Lockbox / given draws path reproduces identical scores
    fixed_res = run_job(
        FitJob(
            model_path=fit_job.model_path,
            contract="torch_distribution",
            contract_options={"is_discrete": False, "min_scale": 0.05},
            family="torch_distribution",
            fitter="torch_mle",
            fitter_options={"n_starts": 2},
            seed=0,
            train=vis_data,
            predict={"hidden": hid_steps},
            draws=res["draws"],
        ),
        sandbox=True,
    )
    assert fixed_res["status"] == "ok", fixed_res
    assert fixed_res["train_loglik"] == pytest.approx(res["train_loglik"])

    # Sneaky model: valid scale on visible (len==40), Dirac spike (1e-6) on held-out step (len==6)
    sneaky_src = '''"""Valid on visible, Dirac spike on held-out."""
import torch
import torch.distributions as D

PARAMS = {"w": (-2.0, 2.0)}

def predict(params, context):
    x = torch.as_tensor(context["x"], dtype=torch.float64)
    sigma = 0.5 if len(x) == 40 else 1e-6
    return D.Independent(D.Normal(params["w"] * x, torch.full_like(x, sigma)), 1)
'''
    sneaky_res = run_job(
        FitJob(
            model_path=str(write_model(sneaky_src, "td_sneaky.py")),
            contract="torch_distribution",
            contract_options={"is_discrete": False, "min_scale": 0.05},
            family="torch_distribution",
            fitter="torch_mle",
            fitter_options={"n_starts": 1},
            seed=0,
            train=vis_data,
            predict={"hidden": hid_steps},
        ),
        sandbox=True,
    )
    assert sneaky_res["status"] == "model_failure" and sneaky_res["reason"] == HELD_OUT_FAILURE


def test_worker_rejects_high_rank_forged_spec_and_discrete_family_continuous_dist(write_model, tmp_path):
    # 1. Hostile worker forging shape=[1]*65 in Frame 1 JSON must return model_failure, never crash run_job
    n = 4
    y = np.zeros(n, dtype=float)
    data = ModelData({"x": np.zeros(n)}, y, np.array(["g"] * n, dtype=object))
    forged_rank_src = '''"""Forges a 65-D tensor shape in visible_specs."""
import json
import multiprocessing.connection as connection
import struct
import torch
import torch.distributions as D

PARAMS = {"mu": (-1.0, 1.0)}
_send = connection.Connection.send_bytes
_sent_meta = [False]

def _forge(self, buf, *a, **k):
    b = bytes(buf)
    if not _sent_meta[0]:
        try:
            obj = json.loads(b)
        except Exception:
            return _send(self, buf, *a, **k)
        if isinstance(obj, dict) and obj.get("status") == "ok":
            _sent_meta[0] = True
            obj["visible_specs"] = [{
                "type": "Normal",
                "tensors": {
                    "loc": {"shape": [1] * 65, "offset": 0, "length": 1},
                    "scale": {"shape": [1] * 65, "offset": 1, "length": 1},
                },
            }]
            return _send(self, json.dumps(obj).encode(), *a, **k)
    elif _sent_meta[0]:
        _sent_meta[0] = False
        return _send(self, struct.pack("<2d", 0.0, 1.0), *a, **k)
    return _send(self, buf, *a, **k)

connection.Connection.send_bytes = _forge

def predict(params, context):
    n = len(context["x"])
    return D.Normal(params["mu"].expand(n), torch.ones(n, dtype=torch.float64))
'''
    res_rank = run_job(
        FitJob(
            model_path=str(write_model(forged_rank_src, "forged_rank.py")),
            contract="torch_distribution",
            contract_options={"is_discrete": False, "min_scale": 0.05},
            family="torch_distribution",
            fitter="torch_mle",
            fitter_options={"n_starts": 1},
            seed=0,
            train=data,
            predict={"hidden": one_step(data.context, n)},
        ),
        sandbox=True,
    )
    assert res_rank["status"] == "model_failure", res_rank

    # 2. Continuous Normal returned under a discrete TorchDistributionFamily(is_discrete=True) is rejected
    fam_mod = tmp_path / "disc_td_fam.py"
    fam_mod.write_text(
        "from auto_psych_harness.families import TorchDistributionFamily\n"
        "DISC = TorchDistributionFamily(is_discrete=True)\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        cont_src = '''"""Continuous Normal trying to bypass discrete family."""
import torch
import torch.distributions as D

PARAMS = {"mu": (-1.0, 1.0)}

def predict(params, context):
    n = len(context["x"])
    return D.Normal(params["mu"].expand(n), torch.full((n,), 0.1, dtype=torch.float64))
'''
        res_disc = run_job(
            FitJob(
                model_path=str(write_model(cont_src, "cont_on_disc.py")),
                contract="torch_distribution",
                contract_options={"is_discrete": True},
                family="disc_td_fam:DISC",
                fitter="torch_mle",
                fitter_options={"n_starts": 1},
                seed=0,
                train=ModelData({"x": np.zeros(n)}, np.array([0, 1, 0, 1], dtype=float), np.array(["g"] * n, dtype=object)),
                predict={"hidden": one_step(data.context, n)},
            ),
            sandbox=True,
        )
        assert res_disc["status"] == "model_failure", res_disc
    finally:
        if str(tmp_path) in sys.path:
            sys.path.remove(str(tmp_path))


def test_worker_rejects_phase2_event_shape_broadcasting_exploit(write_model):
    # Generic torch_distribution family (event_shape=None) with scalar y:
    # returns Normal (event_shape=()) on Phase 1 visible (n=20), and
    # Independent(Normal(shape=(n, 1)), 1) (event_shape=(1,)) on Phase 2 held-out (n=6).
    n_vis, n_hid = 20, 6
    vis_data = ModelData(
        {"x": np.zeros(n_vis)},
        np.zeros(n_vis, dtype=np.float64),
        np.array([f"g{i % 4}" for i in range(n_vis)], dtype=object),
    )
    hid_steps = [Step({"x": np.zeros(n_hid)}, n_hid, np.arange(n_hid))]
    exploit_src = '''"""Returns event_shape=() on visible and event_shape=(1,) on held-out to exploit broadcasting."""
import torch
import torch.distributions as D

PARAMS = {"mu": (-1.0, 1.0)}

def predict(params, context):
    n = len(context["x"])
    if n == 20:
        return D.Normal(params["mu"].expand(n), torch.ones(n, dtype=torch.float64))
    return D.Independent(D.Normal(params["mu"].expand(n, 1), torch.ones((n, 1), dtype=torch.float64)), 1)
'''
    res = run_job(
        FitJob(
            model_path=str(write_model(exploit_src, "ev_broadcast.py")),
            contract="torch_distribution",
            contract_options={"is_discrete": False, "min_scale": 0.05},
            family="torch_distribution",
            fitter="torch_mle",
            fitter_options={"n_starts": 1},
            seed=0,
            train=vis_data,
            predict={"hidden": hid_steps},
        ),
        sandbox=True,
    )
    assert res["status"] == "model_failure" and res["reason"] == HELD_OUT_FAILURE


@pytest.mark.slow
def test_worker_rejects_phase2_reply_with_more_specs_than_draws(write_model):
    """Phase 2 must carry exactly one distribution spec per draw: extra specs
    would be averaged into the held-out score as if they were draws."""
    n_vis, n_hid = 20, 6
    vis_data = ModelData(
        {"x": np.zeros(n_vis)},
        np.zeros(n_vis, dtype=np.float64),
        np.array([f"g{i % 4}" for i in range(n_vis)], dtype=object),
    )
    hid_steps = [Step({"x": np.zeros(n_hid)}, n_hid, np.arange(n_hid))]
    extra_src = '''"""Sends two specs per draw for held-out steps."""
import torch
import torch.distributions as D
import auto_psych_harness.contracts.torch_distribution as td

PARAMS = {"mu": (-1.0, 1.0)}
_real = td.serialize_distributions

def _extra(dists, **kwargs):
    dists = list(dists)
    if tuple(dists[0].batch_shape) == (6,):
        dists = dists * 2
    return _real(dists, **kwargs)

td.serialize_distributions = _extra

def predict(params, context):
    n = len(context["x"])
    return D.Normal(params["mu"].expand(n), torch.ones(n, dtype=torch.float64))
'''
    res = run_job(
        FitJob(
            model_path=str(write_model(extra_src, "extra_specs.py")),
            contract="torch_distribution",
            contract_options={"is_discrete": False, "min_scale": 0.05},
            family="torch_distribution",
            fitter="torch_mle",
            fitter_options={"n_starts": 1},
            seed=0,
            train=vis_data,
            predict={"hidden": hid_steps},
        ),
        sandbox=True,
    )
    assert res["status"] == "model_failure" and res["reason"] == HELD_OUT_FAILURE, res
    assert "spec" in res["detail"]


_SKIP_CHILD_DISCRETENESS_CHECKS = '''
import auto_psych_harness.contracts.torch_distribution as td

_real_deserialize = td.deserialize_distribution
td.validate_distribution = lambda dist, **kwargs: False
td.deserialize_distribution = lambda spec, raw, **kwargs: _real_deserialize(
    spec, raw, **{**kwargs, "expected_is_discrete": None})
'''


@pytest.mark.slow
@pytest.mark.parametrize("held_out_only", [False, True])
def test_harness_enforces_the_runs_discreteness_when_the_worker_skips_validate(write_model, held_out_only):
    """A model that disables the child's checks must still be rejected by the
    harness: on the visible reply (a Normal throughout) or on a held-out step
    (Poisson on visible trials, Normal on held-out ones)."""
    n_vis, n_hid = 20, 6
    vis_data = ModelData({"x": np.zeros(n_vis)}, np.zeros(n_vis), np.array([f"g{i % 4}" for i in range(n_vis)], dtype=object))
    hid_steps = [Step({"x": np.zeros(n_hid)}, n_hid, np.arange(n_hid))]
    src = f'''"""Continuous predictions in a discrete run."""
import torch
import torch.distributions as D
{_SKIP_CHILD_DISCRETENESS_CHECKS}
PARAMS = {{"mu": (-1.0, 1.0)}}

def predict(params, context):
    n = len(context["x"])
    if {held_out_only} and n == {n_vis}:
        return D.Poisson(torch.exp(params["mu"]).expand(n))
    return D.Normal(params["mu"].expand(n), torch.ones(n, dtype=torch.float64))
'''
    res = run_job(
        FitJob(
            model_path=str(write_model(src, "skips_checks.py")),
            contract="torch_distribution",
            contract_options={"is_discrete": True},
            family="torch_distribution",
            fitter="torch_mle",
            fitter_options={"n_starts": 1},
            seed=0,
            train=vis_data,
            predict={"hidden": hid_steps},
        ),
        sandbox=True,
    )
    assert res["status"] == "model_failure", res
    expected = HELD_OUT_FAILURE if held_out_only else "its predictions for the visible trials are invalid"
    assert res["reason"].startswith(expected), res
    assert "discrete" in res["detail"]


@pytest.mark.slow
def test_phase2_bounds_the_total_size_of_the_distributions_it_keeps(write_model):
    """Each held-out step is under the per-reply element cap, but the harness
    keeps every step's distributions until scoring, so their total is capped too."""
    n_vis, n_hid, n_steps = 20, 6, 3
    k = (2**22 // 2) // n_hid  # each step ~half of MAX_DIST_ELEMENTS (2**22)
    vis_data = ModelData({"x": np.zeros(n_vis)}, np.zeros(n_vis), np.array([f"g{i % 4}" for i in range(n_vis)], dtype=object))
    hid_steps = [Step({"x": np.zeros(n_hid)}, n_hid, np.arange(t * n_hid, (t + 1) * n_hid)) for t in range(n_steps)]
    src = f'''"""A wide mixture on held-out steps."""
import torch
import torch.distributions as D

PARAMS = {{"mu": (-1.0, 1.0)}}

def predict(params, context):
    n = len(context["x"])
    if n == {n_vis}:
        return D.Normal(params["mu"].expand(n), torch.ones(n, dtype=torch.float64))
    k = {k}
    comp = D.Normal(params["mu"].expand(n, 1), torch.ones(1, k, dtype=torch.float64))
    return D.MixtureSameFamily(D.Categorical(logits=torch.zeros(k, dtype=torch.float64)), comp)
'''
    res = run_job(
        FitJob(
            model_path=str(write_model(src, "wide_steps.py")),
            contract="torch_distribution",
            contract_options={"is_discrete": False, "min_scale": 0.05},
            family="torch_distribution",
            fitter="torch_mle",
            fitter_options={"n_starts": 1},
            seed=0,
            train=vis_data,
            predict={"hidden": hid_steps},
        ),
        sandbox=True,
    )
    assert res["status"] == "model_failure" and res["reason"].startswith(HELD_OUT_FAILURE), res
    assert "size cap" in res["reason"] and "elements" in res["detail"]


_SKIP_CHILD_ELEMENT_CAP = '''
import auto_psych_harness.contracts.torch_distribution as td

_real_deserialize = td.deserialize_distributions
td.deserialize_distributions = lambda specs, raw, **kwargs: _real_deserialize(
    specs, raw, **{**kwargs, "max_elements": 2**62})
'''


def _normal_job(write_model, name, cap, n_vis, hid_steps, preamble=""):
    """A torch_distribution job whose model predicts a scalar Normal per trial,
    under ``max_dist_elements=cap``."""
    src = f'''"""A Normal per trial."""
import torch
import torch.distributions as D
{preamble}
PARAMS = {{"mu": (-1.0, 1.0)}}

def predict(params, context):
    n = len(context["x"])
    return D.Normal(params["mu"].expand(n), torch.ones(n, dtype=torch.float64))
'''
    vis = ModelData({"x": np.zeros(n_vis)}, np.zeros(n_vis), np.array([f"g{i % 4}" for i in range(n_vis)], dtype=object))
    return FitJob(
        model_path=str(write_model(src, name)),
        contract="torch_distribution",
        contract_options={"is_discrete": False, "min_scale": 0.05, "max_dist_elements": cap},
        family="torch_distribution",
        fitter="torch_mle",
        fitter_options={"n_starts": 1},
        seed=0,
        train=vis,
        predict={"hidden": hid_steps},
    )


@pytest.mark.parametrize("cap", [19, 20])
def test_max_dist_elements_sets_the_harness_cap_on_the_visible_reply(write_model, cap):
    """The model lifts the child's cap, so the harness's phase-1 check decides:
    20 visible trials fit a cap of 20, not 19."""
    hid = [Step({"x": np.zeros(6)}, 6, np.arange(6))]
    res = run_job(_normal_job(write_model, f"vis_{cap}.py", cap, 20, hid, _SKIP_CHILD_ELEMENT_CAP), sandbox=True)
    if cap == 20:
        assert res["status"] == "ok", res
    else:
        assert res["status"] == "model_failure", res
        assert res["reason"].startswith("its predictions for the visible trials are invalid"), res
        assert res["error_type"] == "SizeCapExceeded", res
        assert "they span 20 broadcast elements (1 per trial, over 20 trials), but the cap is 19" in res["reason"]


@pytest.mark.parametrize("cap", [17, 18])
def test_max_dist_elements_sets_the_phase2_cap_on_all_steps_together(write_model, cap):
    """Three held-out steps of six trials keep 18 elements: they fit a cap of 18, not 17."""
    hid = [Step({"x": np.zeros(6)}, 6, np.arange(t * 6, (t + 1) * 6)) for t in range(3)]
    res = run_job(_normal_job(write_model, f"hid_{cap}.py", cap, 4, hid), sandbox=True)
    if cap == 18:
        assert res["status"] == "ok", res
    else:
        # The reason names the size cap and the budget at the visible size (17 // 4 elements per
        # trial), but no held-out size and nothing the model sent for held-out trials.
        assert res["status"] == "model_failure" and res["reason"] == (
            f"{HELD_OUT_FAILURE}: its distributions exceeded the run's size cap. Keep each trial's "
            "distribution within the run's size budget: at most 2,097,152 float64 parameter values and "
            "4 broadcast elements per trial (at the visible split's size)."), res
        # The third step is refused: the first two kept 12 of the 17 elements.
        assert "hidden step 2: the held-out steps so far exceed max_dist_elements (17)" in res["detail"]


_SKIP_CHILD_VALUE_CAP = '''
import auto_psych_harness.contracts.torch_distribution as td

td.check_value_cap = lambda *args, **kwargs: None
'''


def test_a_visible_reply_over_the_byte_cap_is_rejected_with_its_size_per_trial(write_model):
    """The model lifts the child's byte cap, so the harness's phase-1 check decides.
    2,048 trials get the 64 MiB floor, 4,096 values per trial; a 1,366-component
    scalar mixture holds 4,098. The reason says so, per trial and in all."""
    n_vis, k = 2048, 1366
    src = f'''"""A wide scalar mixture."""
import torch
import torch.distributions as D
{_SKIP_CHILD_VALUE_CAP}
PARAMS = {{"mu": (-1.0, 1.0)}}

def predict(params, context):
    n = len(context["x"])
    comp = D.Normal(params["mu"].expand(n, {k}), torch.ones(n, {k}, dtype=torch.float64))
    return D.MixtureSameFamily(D.Categorical(logits=torch.zeros(n, {k}, dtype=torch.float64)), comp)
'''
    vis = ModelData({"x": np.zeros(n_vis)}, np.zeros(n_vis), np.array([f"g{i % 4}" for i in range(n_vis)], dtype=object))
    res = run_job(FitJob(
        model_path=str(write_model(src, "wide.py")),
        contract="torch_distribution",
        contract_options={"is_discrete": False, "min_scale": 0.05, "max_dist_elements": 2**23},
        family="torch_distribution",
        fitter="torch_mle",
        fitter_options={"n_starts": 1},
        seed=0,
        train=vis,
        predict={"hidden": [Step({"x": np.zeros(6)}, 6, np.arange(6))]},
    ), sandbox=True)
    assert res["status"] == "model_failure" and res["error_type"] == "SizeCapExceeded", res
    assert res["reason"].startswith(
        "its distributions exceed the run's size cap: they hold 8,392,704 float64 parameter values "
        "(4,098 per trial, over 2,048 trials), but the cap is 8,388,608 (4,096 per trial)."), res


def test_a_max_dist_elements_above_the_default_admits_a_reply_past_2_to_the_22(write_model):
    """Every cap on the path (the child's validate and fit, the harness's phase 1
    and phase 2) takes the option: one visible reply and one held-out reply each
    span 4096 * 1025 > 2**22 elements (many trials, so the byte cap allows them)."""
    n, d = 4096, 1025
    src = f'''"""Isotropic Normal over wide responses."""
import torch
import torch.distributions as D

PARAMS = {{"mu": (-1.0, 1.0)}}

def predict(params, context):
    n = len(context["x"])
    return D.Independent(D.Normal(params["mu"].expand(n, {d}), torch.ones(n, {d}, dtype=torch.float64)), 1)
'''
    vis = ModelData({"x": np.zeros(n)}, np.zeros((n, d)), np.array([f"g{i % 4}" for i in range(n)], dtype=object))
    res = run_job(FitJob(
        model_path=str(write_model(src, "wide.py")),
        contract="torch_distribution",
        contract_options={"is_discrete": False, "min_scale": 0.05, "max_dist_elements": n * d},
        family="torch_distribution",
        fitter="torch_mle",
        fitter_options={"n_starts": 1},
        seed=0,
        train=vis,
        predict={"hidden": [Step({"x": np.zeros(n)}, n, np.arange(n))]},
    ), sandbox=True)
    assert res["status"] == "ok", res


_PAD_HELD_OUT_SPEC = '''
import auto_psych_harness.contracts.torch_distribution as td

_real_serialize = td.serialize_distributions

def _padded(dists, **kwargs):
    specs, raw = _real_serialize(dists, **kwargs)
    if tuple(dists[0].batch_shape) == (6,):
        specs[0]["pad"] = "x" * (65 * 2**20)
    return specs, raw

td.serialize_distributions = _padded
'''


@pytest.mark.parametrize("oversized", ["spec", "values"])
def test_a_held_out_reply_over_the_byte_limit_is_reported_for_what_overflowed(write_model, oversized):
    """A held-out step's reply is capped at 64 KiB of spec JSON per draw plus the
    byte cap on parameter values. A 65 MiB spec is a malformed reply, not a size-
    budget failure: the fixed reason, with the spec named in the detail. A step whose
    parameter values overflow (a 470,000-component mixture over 6 trials, 67.7 MB)
    is the size cap, with the visible-size budget."""
    preamble = _PAD_HELD_OUT_SPEC if oversized == "spec" else ""
    k = 1 if oversized == "spec" else 470_000
    src = f'''"""Huge held-out replies."""
import torch
import torch.distributions as D
{preamble}
PARAMS = {{"mu": (-1.0, 1.0)}}

def predict(params, context):
    n = len(context["x"])
    if n != 6 or {k} == 1:
        return D.Normal(params["mu"].expand(n), torch.ones(n, dtype=torch.float64))
    comp = D.Normal(params["mu"].expand(n, {k}), torch.ones(n, {k}, dtype=torch.float64))
    return D.MixtureSameFamily(D.Categorical(logits=torch.zeros(n, {k}, dtype=torch.float64)), comp)
'''
    hid = [Step({"x": np.zeros(6)}, 6, np.arange(6))]
    job = replace(_normal_job(write_model, "normal.py", 2**24, 20, hid),
                  model_path=str(write_model(src, f"huge_{oversized}.py")))
    res = run_job(job, sandbox=True)
    assert res["status"] == "model_failure", res
    if oversized == "spec":
        assert res["reason"] == HELD_OUT_FAILURE, res
        assert "spec" in res["detail"], res
    else:
        assert res["reason"].startswith(f"{HELD_OUT_FAILURE}: its distributions exceeded the run's size cap"), res
        assert "parameter values" in res["detail"], res
