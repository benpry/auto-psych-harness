"""The data a model and a fitter see for one split."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ModelData:
    """One split as models see it: the task's ``context`` for its trials, the
    responses ``y``, and each trial's group id (as a string)."""

    context: Any
    y: np.ndarray
    groups: np.ndarray

    def __len__(self) -> int:
        return len(self.y)
