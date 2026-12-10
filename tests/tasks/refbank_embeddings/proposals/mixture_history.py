"""Mixture model blending the target's most recent previous utterance embedding with its prototype."""

import numpy as np
import torch
import torch.distributions as D

PARAMS = {
    "logit_repeat": (-4.0, 4.0),
    "log_sigma_rep": (-2.9, 0.0),
    "log_sigma_proto": (-2.5, 1.0),
}


def predict(params, context):
    protos = np.asarray(context["target_prototype"], dtype=np.float64)
    targets = context["target"]
    histories = context["history"]
    n, d = protos.shape

    prev_list = []
    has_prev = []
    for i in range(n):
        tgt = str(targets[i])
        prev_emb = None
        for h in reversed(histories[i]):
            if h["target"] == tgt:
                prev_emb = np.asarray(h["utterance_embedding"], dtype=np.float64)
                break
        if prev_emb is None:
            prev_list.append(protos[i])
            has_prev.append(False)
        else:
            prev_list.append(prev_emb)
            has_prev.append(True)

    proto_t = torch.as_tensor(protos, dtype=torch.float64)
    prev_t = torch.as_tensor(np.stack(prev_list, axis=0), dtype=torch.float64)
    has_prev_t = torch.as_tensor(has_prev, dtype=torch.bool)

    locs = torch.stack([prev_t, proto_t], dim=1)  # (n, 2, d)
    s_rep = torch.exp(params["log_sigma_rep"]).expand(n, d)
    s_proto = torch.exp(params["log_sigma_proto"]).expand(n, d)
    scales = torch.stack([s_rep, s_proto], dim=1)  # (n, 2, d)

    # When no previous utterance exists for this target, place nearly all weight on prototype component
    logit_rep = torch.where(
        has_prev_t,
        params["logit_repeat"].expand(n),
        torch.full((n,), -10.0, dtype=torch.float64),
    )
    logits = torch.stack([logit_rep, torch.zeros(n, dtype=torch.float64)], dim=-1)
    return D.MixtureSameFamily(D.Categorical(logits=logits), D.Independent(D.Normal(locs, scales), 1))
