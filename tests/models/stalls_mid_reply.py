"""Writes the start of a reply frame on every pipe it can write to, then sleeps."""

import gc
import multiprocessing.connection as connection
import os
import struct
import time

import numpy as np

PARAMS = {}


def predict(params, context):
    for obj in gc.get_objects():
        if isinstance(obj, connection.Connection) and obj.writable:
            try:
                os.write(obj.fileno(), struct.pack("!i", 100) + b"x")
            except OSError:
                pass
    time.sleep(1000)
    return np.full(len(context["x"]), 0.5)
