"""RefBank speaker task on the synthetic fixture in ``fixture_speaker/`` (made by
``examples/refbank/data_gen/make_speaker_fixture.py``; no real data, and
16-D synthetic utterance embeddings instead of an encoder's). For tests, and
to try the task without a Redivis token or model downloads."""

from pathlib import Path

from refbank_speaker_task import SpeakerTask

TASK = SpeakerTask(Path(__file__).resolve().parent / "fixture_speaker", utterance_model="synthetic-bow16")
