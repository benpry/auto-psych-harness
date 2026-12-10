"""Accuracy rises with repetition: the listener picks the target with a
probability whose log-odds grow linearly in log(rep_num), and otherwise picks
uniformly among the other options.

A descriptive baseline for convention formation: across repetitions of the
same referents, pairs become more accurate (Krauss & Weinheimer, 1964,
Psychonomic Science 1:113-114; Clark & Wilkes-Gibbs, 1986, Cognition 22:1-39;
Hawkins, Frank & Goodman, 2020, Cognitive Science 44:e12845, who report
accuracy curves over repetition blocks in iterated reference games). It reads
the target and rep_num only, never the text."""

import numpy as np

PARAMS = {"a": (-5.0, 8.0), "b": (-5.0, 8.0)}


def predict(params, context):
    out = []
    for options, target, rep in zip(context["option_set"], context["target"], context["rep_num"]):
        k = len(options)
        p_target = 1.0 / (1.0 + np.exp(-(params["a"] + params["b"] * np.log(rep))))
        p = np.full(k, (1.0 - p_target) / (k - 1)) if k > 1 else np.ones(1)
        if k > 1:
            p[options.index(target)] = p_target
        out.append(p)
    return out
