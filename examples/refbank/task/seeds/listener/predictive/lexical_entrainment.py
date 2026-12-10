"""Lexical entrainment: the listener favours options whose earlier
descriptions in this game share words with the current describer's
messages. Option o's log-weight is beta times the Jaccard overlap between the
content words of the current describer messages and those of every earlier
describer message whose target was o. With no history (the first
repetition) choices are uniform.

Based on conceptual pacts: partners reuse and recognise the terms they
established earlier for a referent (Brennan & Clark, 1996, JEP:LMC
22:1482-1493; Hawkins, Frank & Goodman, 2020, Cognitive Science 44:e12845).
It does not read the current target."""

import re

import numpy as np

PARAMS = {"beta": (-5.0, 20.0)}
STOPWORDS = {"the", "a", "an", "one", "it", "its", "it's", "is", "that", "this", "of", "like", "looks",
             "kind", "and", "with", "to", "on", "in", "ok", "okay", "yes", "no"}

_cache = [None, None]   # the last context and its features: fitting calls predict on one context many times


def _words(messages):
    text = " ".join(m["text"] for m in messages if m["role"] == "describer").lower()
    return {w for w in re.findall(r"[a-z']+", text) if w not in STOPWORDS}


def _overlap(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def _features(context):
    if _cache[0] is context:
        return _cache[1]
    features = []
    for options, messages, history in zip(context["option_set"], context["messages"], context["history"]):
        current = _words(messages)
        said = {}
        for trial in history:
            said.setdefault(trial["target"], set()).update(_words(trial["messages"]))
        features.append(np.array([_overlap(current, said.get(o, set())) for o in options]))
    _cache[0], _cache[1] = context, features
    return features


def predict(params, context):
    out = []
    for x in _features(context):
        logits = params["beta"] * x
        w = np.exp(logits - logits.max())
        out.append(w / w.sum())
    return out
