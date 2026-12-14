"""Describers say what people usually say about an image, whatever happened
earlier in the game: the utterance embedding is Gaussian around the target's
population mean (its mean over the visible or reference games), with one scale shared
by every dimension and trial.

A baseline without memory of the game. Descriptions of the same tangram
across different pairs share content (Hawkins, Frank & Goodman, 2020,
Cognitive Science 44:e12845; Ji et al., 2022, KiloGram, EMNLP), so the
population mean is the natural prediction before a pair has a convention."""

import torch
import torch.distributions as D

PARAMS = {"log_sigma": (-4.6, 0.0)}


def predict(params, context):
    loc = torch.as_tensor(context["population_mean"], dtype=torch.float64)
    return D.Independent(D.Normal(loc, torch.exp(params["log_sigma"]).expand_as(loc)), 1)
