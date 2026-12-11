"""Conceptual pacts: once an image has been described in this game, the
describer often reuses that description, word for word or nearly. The
utterance embedding is a mixture of a tight Gaussian around the last
utterance about the same target in this game (weight from logit_repeat)
and a broader Gaussian around the target's population mean. An image not
yet described in the game gets the population component alone.

Brennan & Clark (1996), Journal of Experimental Psychology: Learning,
Memory, and Cognition 22:1482-1493 (conceptual pacts); Clark & Wilkes-Gibbs
(1986), Cognition 22:1-39; Hawkins, Frank & Goodman (2020), Cognitive
Science 44:e12845 (descriptions stabilize across repetitions)."""

import numpy as np
import torch
import torch.distributions as D

PARAMS = {
    "logit_repeat": (-6.0, 6.0),
    "log_sigma_repeat": (-4.6, 0.0),
    "log_sigma_population": (-4.6, 0.0),
}


def predict(params, context):
    population = np.asarray(context["population_mean"], dtype=np.float64)
    n, d = population.shape
    last, seen = population.copy(), np.zeros(n, dtype=bool)
    for i, (target, history) in enumerate(zip(context["target"], context["history"])):
        for h in reversed(history):
            if h["target"] == target and h["utterance_embedding"] is not None:
                last[i], seen[i] = h["utterance_embedding"], True
                break
    locs = torch.stack([torch.as_tensor(last), torch.as_tensor(population)], dim=1)   # (n, 2, d)
    scales = torch.stack([torch.exp(params["log_sigma_repeat"]).expand(n, d),
                          torch.exp(params["log_sigma_population"]).expand(n, d)], dim=1)
    logit = torch.where(torch.as_tensor(seen), params["logit_repeat"].expand(n),
                        torch.full((n,), -30.0, dtype=torch.float64))
    logits = torch.stack([logit, torch.zeros(n, dtype=torch.float64)], dim=-1)
    return D.MixtureSameFamily(D.Categorical(logits=logits), D.Independent(D.Normal(locs, scales), 1))
