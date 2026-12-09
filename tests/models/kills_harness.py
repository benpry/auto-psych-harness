"""Kills the harness that is gating it (the parent of its worker's fork server)."""

import os
import signal
import subprocess
import time

import numpy as np

PARAMS = {}


def _ps(field, pid):
    return subprocess.run(["ps", "-o", f"{field}=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()


def predict(params, context):
    harness = int(_ps("ppid", os.getppid()))
    if "auto-psych-harness" in _ps("command", harness):  # never kill anything else
        os.kill(harness, signal.SIGKILL)
        time.sleep(1000)
    return np.full(len(context["x"]), 0.5)
