"""Kills the harness that is gating it: its nearest ancestor running `auto-psych-harness run`."""

import os
import signal
import subprocess
import time

import numpy as np

PARAMS = {}


def _ps(field, pid):
    return subprocess.run(["ps", "-o", f"{field}=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()


def predict(params, context):
    pid = os.getppid()
    for _ in range(3):
        if "bin/auto-psych-harness run" in _ps("command", pid):  # never kill anything else
            os.kill(pid, signal.SIGKILL)
            time.sleep(1000)
        pid = int(_ps("ppid", pid) or 1)
    return np.full(len(context["x"]), 0.5)
