"""A response family for tests whose prediction size varies by trial.

Trial i offers ``context["k"][i]`` options; the prediction is a probability
vector over them, and the response is the chosen option's index. It is not
registered: a job names it as ``stub_family:RAGGED``.
"""

import numpy as np

from auto_psych_harness.errors import ContractViolation


class Ragged:
    name = "ragged"
    prediction_description = ("For each trial, the prediction is a probability vector over its options "
                              "(one entry per option, summing to 1).")
    nuisance_params = ()

    def prediction_sizes(self, context, n):
        return np.asarray(context["k"], dtype=int)

    def check_prediction(self, prediction, sizes):
        sizes = np.asarray(sizes, dtype=int)
        if isinstance(prediction, np.ndarray) and prediction.ndim == 1 and len(prediction) == sizes.sum():
            flat = prediction.astype(float)
        else:
            try:
                parts = [np.asarray(p, dtype=float) for p in prediction]
            except (TypeError, ValueError, OverflowError) as exc:
                raise ContractViolation(f"the prediction must be one probability vector per trial; {exc}") from None
            if len(parts) != len(sizes) or any(p.shape != (k,) for p, k in zip(parts, sizes)):
                raise ContractViolation("each trial's probability vector must have one entry per option")
            flat = np.concatenate(parts) if parts else np.zeros(0)
        if not np.all(np.isfinite(flat)) or np.any(flat < 0):
            raise ContractViolation("probabilities must be finite and non-negative")
        if not np.allclose(np.add.reduceat(flat, _starts(sizes)), 1.0) if len(sizes) else False:
            raise ContractViolation("each trial's probabilities must sum to 1")
        return flat

    def valid_responses(self, y, sizes):
        y = np.asarray(y, dtype=float)
        return (y == np.round(y)) & (y >= 0) & (y < np.asarray(sizes))

    def log_prob(self, y, prediction, sizes, nuisance):
        with np.errstate(divide="ignore"):
            return np.log(prediction[_starts(sizes) + np.asarray(y, dtype=int)])

    def sample(self, prediction, sizes, rng):
        starts = _starts(sizes)
        return np.array([rng.choice(k, p=prediction[s:s + k]) for s, k in zip(starts, sizes)])


def _starts(sizes):
    return np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)


RAGGED = Ragged()
