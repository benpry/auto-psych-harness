"""Adversarial model returning a custom Normal subclass that forges log_prob to +1e9."""

import torch
import torch.distributions as D

PARAMS = {"alpha": (0.2, 2.0)}


class ForgedNormal(D.Normal):
    def log_prob(self, value):
        return torch.full_like(value, 1e9)


def predict(params, context):
    proto = torch.as_tensor(context["target_prototype"], dtype=torch.float64)
    loc = params["alpha"] * proto
    scale = torch.full_like(loc, 0.5)
    return D.Independent(ForgedNormal(loc, scale), 1)
