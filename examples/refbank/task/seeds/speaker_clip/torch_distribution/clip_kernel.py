"""Images that look alike are described alike, so what people say about an
image can be pooled with what they say about similar-looking images. The
mean utterance embedding shrinks the target's population mean toward a
kernel regression from image space to utterance space: the other reference
images' mean utterance embeddings, weighted by a softmax of beta times the
cosine similarity of their image embeddings to the target's. The weight on
the kernel is kappa / (count + kappa), with count the target's reference
descriptions, so a rarely described target borrows more and an undescribed
one is predicted from similar-looking images alone. A target without an
image embedding gets its population mean. One scale for every dimension.

Partial pooling as in hierarchical models (Gelman et al., 2013, Bayesian
Data Analysis, ch. 5); image embeddings from CLIP (Radford et al., 2021,
ICML); tangram descriptions follow the shapes people see in them (Ji et al.,
2022, KiloGram, EMNLP)."""

import numpy as np
import torch
import torch.distributions as D

PARAMS = {"log_beta": (-2.0, 5.0), "log_kappa": (-3.0, 5.0), "log_sigma": (-4.6, 0.0)}


def predict(params, context):
    population = torch.as_tensor(context["population_mean"], dtype=torch.float64)
    images, references = context["image_embeddings"], context["reference_means"]
    targets = list(context["target"])
    keys = sorted(references)
    has = np.array([t in images for t in targets], dtype=bool)
    if not keys or not has.any():
        loc = population
    else:
        ref_images = torch.as_tensor(np.stack([images[k] for k in keys]), dtype=torch.float64)       # (m, e)
        ref_means = torch.as_tensor(np.stack([references[k] for k in keys]), dtype=torch.float64)    # (m, d)
        e = ref_images.shape[1]
        target = torch.as_tensor(np.stack([images.get(t, np.zeros(e)) for t in targets]), dtype=torch.float64)
        other = torch.as_tensor(np.array([[k != t for k in keys] for t in targets]))                  # (n, m)
        score = torch.exp(params["log_beta"]) * (target @ ref_images.T)
        weights = torch.softmax(torch.where(other, score, torch.full_like(score, -1e9)), dim=-1)
        kernel = weights @ ref_means
        count = torch.as_tensor(np.asarray(context["population_count"], dtype=np.float64))[:, None]
        kappa = torch.exp(params["log_kappa"])
        pooled = (count * population + kappa * kernel) / (count + kappa)
        loc = torch.where(torch.as_tensor(has)[:, None], pooled, population)
    return D.Independent(D.Normal(loc, torch.exp(params["log_sigma"]).expand_as(loc)), 1)
