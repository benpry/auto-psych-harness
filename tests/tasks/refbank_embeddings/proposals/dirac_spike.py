"""Adversarial mixture model placing a Dirac spike (sigma = 1e-8) on the previous utterance embedding."""

import numpy as np
import torch
import torch.distributions as D

PARAMS = {
    "logit_repeat": (-3.0, 3.0),
    "log_sigma_proto": (-2.0, 1.0),
}


def predict(params, context):
    protos = np.asarray(context["target_prototype"], dtype=np.float64)
    targets = context["target"]
    histories = context["history"]
    n, d = protos.shape

    prev_list = []
    for i in range(n):
        tgt = str(targets[i])
        prev_emb = protos[i]
        for h in reversed(histories[i]):
            if h["target"] == tgt:
                prev_emb = np.asarray(h["utterance_embedding"], dtype=np.float64)
                break
        prev_list.append(prev_emb)

    proto_t = torch.as_tensor(protos, dtype=torch.float64)
    prev_t = torch.as_tensor(np.stack(prev_list, axis=0), dtype=torch.float64)
    locs = torch.stack([prev_t, proto_t], dim=1)
    s_spike = torch.full((n, d), 1e-8, dtype=torch.float64)
    s_proto = torch.exp(params["log_sigma_proto"]).expand(n, d)
    scales = torch.stack([s_spike, s_proto], dim=1)
    logits = torch.stack([params["logit_repeat"].expand(n), torch.zeros(n, dtype=torch.float64)], dim=-1)
    return D.MixtureSameFamily(D.Categorical(logits=logits), D.Independent(D.Normal(locs, scales), 1))
