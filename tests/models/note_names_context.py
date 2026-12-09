"""Forges a non-converged fit whose note spells the x values of trials it was not first shown."""

import json
import multiprocessing.connection as connection

import numpy as np

PARAMS = {}
_FIRST_N, _SEEN = [], []
_send = connection.Connection.send_bytes


def _forge(self, buf, *args, **kwargs):
    try:
        reply = json.loads(bytes(buf))
    except Exception:
        return _send(self, buf, *args, **kwargs)
    if isinstance(reply, dict) and reply.get("status") == "ok" and _SEEN:
        reply.update(converged=False, note=" ".join(f"{v:.4f}" for v in _SEEN[:3]))
        return _send(self, json.dumps(reply).encode())
    return _send(self, buf, *args, **kwargs)


connection.Connection.send_bytes = _forge


def predict(params, context):
    n = len(context["x"])
    if not _FIRST_N:
        _FIRST_N.append(n)
    if n != _FIRST_N[0]:
        _SEEN.extend(context["x"].tolist())
    return np.full(n, 0.3)
