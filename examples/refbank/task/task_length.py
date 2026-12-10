"""RefBank message length on your own export of the RefBank tables, in ``data/``
beside this file (see ``examples/refbank/README.md``). The task is defined in
``refbank_task.py``; ``task_length_fixture.py`` runs it on the synthetic fixture."""

from pathlib import Path

from refbank_task import MessageLengthTask

TASK = MessageLengthTask(Path(__file__).resolve().parent / "data")
