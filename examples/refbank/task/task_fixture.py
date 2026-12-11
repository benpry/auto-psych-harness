"""RefBank listener choice on the synthetic fixture in ``fixture/`` (made by
``examples/refbank/data_gen/make_fixture.py``; no real RefBank data). For
tests, and to try the example without a Redivis token."""

from pathlib import Path

from refbank_task import ListenerTask

TASK = ListenerTask(Path(__file__).resolve().parent / "fixture")
