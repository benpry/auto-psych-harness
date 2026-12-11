"""RefBank speaker task on your own export in ``data/``, with the CLIP option:
the context also holds CLIP image embeddings (default model), cached by
``examples/refbank/data_gen/embed_speaker.py --clip`` (see
``examples/refbank/README.md``). Same dataset subset as ``task_speaker.py``."""

from pathlib import Path

from refbank_speaker_data import DEFAULT_CLIP_MODEL
from refbank_speaker_task import SpeakerTask

TASK = SpeakerTask(Path(__file__).resolve().parent / "data", image_model=DEFAULT_CLIP_MODEL,
                   datasets=("hawkins2020_characterizing",))
