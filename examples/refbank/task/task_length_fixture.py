"""RefBank message length on the synthetic fixture in ``fixture/`` (made by
``examples/refbank/data_gen/make_fixture.py``; no real RefBank data)."""

from pathlib import Path

from refbank_task import MessageLengthTask

TASK = MessageLengthTask(Path(__file__).resolve().parent / "fixture")
