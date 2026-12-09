"""A response family that a task keeps beside its ``task.py``: Bernoulli under another name."""

from auto_psych_harness.families import Bernoulli


class LocalBernoulli(Bernoulli):
    name = "local_bernoulli"


LOCAL_BERNOULLI = LocalBernoulli()
