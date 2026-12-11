"""RefBank speaker task on your own export in ``data/`` beside this file, with
utterance embeddings cached by ``examples/refbank/data_gen/embed_speaker.py``
(see ``examples/refbank/README.md``). The task is defined in
``refbank_speaker_task.py``.

Only ``hawkins2020_characterizing`` (Hawkins, Frank & Goodman, 2020; about
12,400 trials) is modeled by default: at 768 dimensions the whole of RefBank
(about 150,000 trials) is too big for one reply of the ``torch_distribution``
contract (README, "Speaker task: size"). Change ``datasets`` to model others."""

from pathlib import Path

from refbank_speaker_task import SpeakerTask

TASK = SpeakerTask(Path(__file__).resolve().parent / "data", datasets=("hawkins2020_characterizing",))
