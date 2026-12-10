"""Baseline isotropic Gaussian centered on a scaled target prototype."""

import torch
import torch.distributions as D

PARAMS = {
    "alpha": (0.2, 2.0),
    "log_sigma": (-2.8, 1.0),
}


def predict(params, context):
    proto = torch.as_tensor(context["target_prototype"], dtype=torch.float64)
    loc = params["alpha"] * proto
    sigma = torch.exp(params["log_sigma"]).expand_as(loc)
    return D.Independent(D.Normal(loc, sigma), 1)
