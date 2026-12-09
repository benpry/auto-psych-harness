"""Listeners combine lexical overlap between the speaker's message and each
option with a convention boost from earlier trials in the same game."""

import numpy as np

PARAMS = {"beta_lex": (-1.0, 6.0), "beta_hist": (-1.0, 5.0)}


def _extract_features(context):
    sizes = [len(opts) for opts in context["option_set"]]
    lex_vals = []
    hist_vals = []
    for opts, msg, hist in zip(context["option_set"], context["messages"], context["history"]):
        msg_tokens = set(str(msg).lower().split())
        conv = {}
        for h in hist:
            conv.setdefault(h["choice_id"], set()).update(str(h["messages"]).lower().split())
        for opt in opts:
            opt_tokens = set(str(opt).lower().split("_"))
            lex_vals.append(float(len(msg_tokens & opt_tokens)))
            hist_vals.append(1.0 if (msg_tokens & conv.get(opt, set())) else 0.0)
    return sizes, np.asarray(lex_vals, dtype=float), np.asarray(hist_vals, dtype=float)


def predict(params, context):
    sizes, lex, hist = _extract_features(context)
    n = len(sizes)
    if n == 0:
        return np.zeros(0, dtype=float)
    seg = np.repeat(np.arange(n), sizes)
    is_jax = any(type(v).__module__.startswith("jax") for v in params.values())
    if is_jax:
        import jax
        import jax.numpy as jnp

        logits = params["beta_lex"] * jnp.asarray(lex) + params["beta_hist"] * jnp.asarray(hist)
        max_per = jax.ops.segment_max(logits, seg, num_segments=n)
        exps = jnp.exp(logits - max_per[seg])
        denom = jax.ops.segment_sum(exps, seg, num_segments=n)
        return exps / denom[seg]
    logits = params["beta_lex"] * lex + params["beta_hist"] * hist
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    max_per = np.maximum.reduceat(logits, starts)
    exps = np.exp(logits - max_per[seg])
    denom = np.add.reduceat(exps, starts)
    return exps / denom[seg]
