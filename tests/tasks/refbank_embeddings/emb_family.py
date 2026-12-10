"""Task-local configured TorchDistributionFamily for 8-D utterance embeddings."""

from auto_psych_harness.families import TorchDistributionFamily

EMBEDDINGS = TorchDistributionFamily(event_shape=(8,), is_discrete=False, min_scale=0.05)
