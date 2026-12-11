"""A stub proposal for the fixture run: lexical entrainment (Jaccard overlap
of the current describer words with the earlier describer words for each
option) plus elimination: options already a target earlier in the same
repetition, in the same room, get less weight, since each image is the target
once per repetition. It reads no current-trial target."""

import re

import numpy as np

PARAMS = {"beta": (-5.0, 20.0), "delta": (-5.0, 10.0)}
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
    for options, messages, history, rep, room in zip(context["option_set"], context["messages"],
                                                      context["history"], context["rep_num"], context["room_num"]):
        current = _words(messages)
        said, done = {}, set()
        for trial in history:
            said.setdefault(trial["target"], set()).update(_words(trial["messages"]))
            if trial["rep_num"] == rep and trial["room_num"] == room:
                done.add(trial["target"])
        overlap = np.array([_overlap(current, said.get(o, set())) for o in options])
        features.append((overlap, np.array([o in done for o in options], dtype=float)))
    _cache[0], _cache[1] = context, features
    return features


def predict(params, context):
    out = []
    for overlap, done in _features(context):
        logits = params["beta"] * overlap - params["delta"] * done
        w = np.exp(logits - logits.max())
        out.append(w / w.sum())
    return out
