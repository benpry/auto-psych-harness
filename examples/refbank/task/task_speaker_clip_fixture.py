"""RefBank speaker task with the CLIP option on the synthetic fixture in
``fixture_speaker/``: 8-D synthetic image embeddings stand in for CLIP's
(``img_12`` has none, as if its file were missing)."""

from pathlib import Path

from refbank_speaker_task import SpeakerTask

TASK = SpeakerTask(Path(__file__).resolve().parent / "fixture_speaker", utterance_model="synthetic-bow16",
                   image_model="synthetic-image8")
