"""A stub proposal for the fixture run: accuracy that rises with log(rep_num)
on the target, plus lexical entrainment (Jaccard overlap of the current
describer words with the earlier describer words for each option)."""

import re

import numpy as np

PARAMS = {"a": (-5.0, 8.0), "b": (-5.0, 8.0), "beta": (-5.0, 20.0)}
STOPWORDS = {"the", "a", "an", "one", "it", "its", "it's", "is", "that", "this", "of", "like", "looks",
             "kind", "and", "with", "to", "on", "in", "ok", "okay", "yes", "no"}
_cache = [None, None]


def _words(messages):
    text = " ".join(m["text"] for m in messages if m["role"] == "describer").lower()
    return {w for w in re.findall(r"[a-z']+", text) if w not in STOPWORDS}


def _overlap(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def _features(context):
    if _cache[0] is context:
        return _cache[1]
    features = []
    for options, target, messages, history in zip(context["option_set"], context["target"],
                                                  context["messages"], context["history"]):
        current = _words(messages)
        said = {}
        for trial in history:
            said.setdefault(trial["target"], set()).update(_words(trial["messages"]))
        overlap = np.array([_overlap(current, said.get(o, set())) for o in options])
        features.append((overlap, np.array([o == target for o in options], dtype=float)))
    _cache[0], _cache[1] = context, features
    return features


def predict(params, context):
    out = []
    for (overlap, is_target), rep in zip(_features(context), context["rep_num"]):
        logits = (params["a"] + params["b"] * np.log(rep)) * is_target + params["beta"] * overlap
        w = np.exp(logits - logits.max())
        out.append(w / w.sum())
    return out
