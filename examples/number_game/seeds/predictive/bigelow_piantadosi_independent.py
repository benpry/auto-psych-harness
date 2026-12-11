"""Bayesian concept learning over rules and intervals, with a prior weight
inferred for every rule: the Independent model of Bigelow & Piantadosi (2016).

"Inferring priors in compositional cognitive models" (CogSci 2016). A learner
who sees the example set D considers 45 rule concepts (odd, even, primes,
squares, cubes, powers of 2-10, powers of 2 without 32, powers of 2 with 37,
multiples of 3-9, 11 and 12, numbers ending in 0-9, numbers containing the
digit 0-9) and the 5,050 intervals [m, n] of 1..100. The grammar's first
choice is a rule, with probability lambda_0, or an interval; a rule is then
drawn with its own weight, and an interval as two numbers of 1..100, so each
interval has prior (1 - lambda_0) / 100^2 (a pair with m > n is the empty set
and no concept). Each example is drawn from the concept with probability 0.9
(uniformly: the size principle) and from 1..100 otherwise. The probability of
answering "yes" to a target is the posterior probability that the concept
contains it. Every grammar weight has a Gamma(2, 1) prior; normalised, the
rule weights are Dirichlet(2, ..., 2) and lambda_0 is Beta(2, 2).

"ends in 0" and "contains digit 0" are one set, {10, 20, ..., 100}, so only
the sum of their weights matters; they are one concept here, "tens", whose
weight is the sum of two Gamma(2, 1) weights, Gamma(4, 1). That leaves 44
concepts, and the same predictions as all 45.

The harness puts a uniform prior on each parameter in PARAMS, so the
parameters are prior quantiles: lambda_0 = F^-1(q_lambda_0) for the Beta(2, 2)
CDF F, and each concept's weight is the Gamma(2, 1) (for "tens", Gamma(4, 1))
inverse CDF at its q_<concept>, normalised over the concepts. This makes the
prior on lambda_0 and the rule weights exactly the model's.

The concepts are those of the paper's implementation, LOTlib's
`independent_grammar`, except that odd numbers include 1 and primes exclude it.
Ported from auto-psych's PyMC seed of the same name.
"""

from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaincinv
from jax.scipy.special import logsumexp as jlogsumexp
from scipy.special import logsumexp

PARAMS = {
    "q_lambda_0": (0.0, 1.0),
    "q_odd": (0.0, 1.0),
    "q_primes": (0.0, 1.0),
    "q_squares": (0.0, 1.0),
    "q_cubes": (0.0, 1.0),
    "q_powers_of_2_not_32": (0.0, 1.0),
    "q_powers_of_2_or_37": (0.0, 1.0),
    "q_even": (0.0, 1.0),
    "q_multiples_of_3": (0.0, 1.0),
    "q_multiples_of_4": (0.0, 1.0),
    "q_multiples_of_5": (0.0, 1.0),
    "q_multiples_of_6": (0.0, 1.0),
    "q_multiples_of_7": (0.0, 1.0),
    "q_multiples_of_8": (0.0, 1.0),
    "q_multiples_of_9": (0.0, 1.0),
    "q_multiples_of_11": (0.0, 1.0),
    "q_multiples_of_12": (0.0, 1.0),
    "q_powers_of_2": (0.0, 1.0),
    "q_powers_of_3": (0.0, 1.0),
    "q_powers_of_4": (0.0, 1.0),
    "q_powers_of_5": (0.0, 1.0),
    "q_powers_of_6": (0.0, 1.0),
    "q_powers_of_7": (0.0, 1.0),
    "q_powers_of_8": (0.0, 1.0),
    "q_powers_of_9": (0.0, 1.0),
    "q_powers_of_10": (0.0, 1.0),
    "q_tens": (0.0, 1.0),
    "q_ends_in_1": (0.0, 1.0),
    "q_ends_in_2": (0.0, 1.0),
    "q_ends_in_3": (0.0, 1.0),
    "q_ends_in_4": (0.0, 1.0),
    "q_ends_in_5": (0.0, 1.0),
    "q_ends_in_6": (0.0, 1.0),
    "q_ends_in_7": (0.0, 1.0),
    "q_ends_in_8": (0.0, 1.0),
    "q_ends_in_9": (0.0, 1.0),
    "q_contains_digit_1": (0.0, 1.0),
    "q_contains_digit_2": (0.0, 1.0),
    "q_contains_digit_3": (0.0, 1.0),
    "q_contains_digit_4": (0.0, 1.0),
    "q_contains_digit_5": (0.0, 1.0),
    "q_contains_digit_6": (0.0, 1.0),
    "q_contains_digit_7": (0.0, 1.0),
    "q_contains_digit_8": (0.0, 1.0),
    "q_contains_digit_9": (0.0, 1.0),
}

ALPHA = 0.9
NUMBERS = np.arange(1, 101)


def concepts():
    """The 44 rule concepts, by the name their parameter carries after "q_"."""
    rules = {
        "odd": [n for n in NUMBERS if n % 2 == 1],
        "primes": [n for n in NUMBERS if n > 1 and all(n % a for a in range(2, int(n**0.5) + 1))],
        "squares": [n * n for n in range(1, 11)],
        "cubes": [n**3 for n in range(1, 5)],
        "powers_of_2_not_32": [2, 4, 8, 16, 64],
        "powers_of_2_or_37": [2, 4, 8, 16, 32, 37, 64],
        "even": list(range(2, 101, 2)),
    }
    rules.update({f"multiples_of_{m}": list(range(m, 101, m)) for m in [3, 4, 5, 6, 7, 8, 9, 11, 12]})
    rules.update({f"powers_of_{m}": [m**k for k in range(1, 8) if m**k <= 100] for m in range(2, 11)})
    rules["tens"] = list(range(10, 101, 10))  # "ends in 0" and "contains digit 0"
    rules.update({f"ends_in_{d}": [n for n in NUMBERS if n % 10 == d] for d in range(1, 10)})
    rules.update({f"contains_digit_{d}": [n for n in NUMBERS if str(d) in str(n)] for d in range(1, 10)})
    return rules


CONCEPTS = concepts()
NAMES, RULES = list(CONCEPTS), list(CONCEPTS.values())
N_RULES = len(RULES)
WEIGHT_SHAPE = np.array([4.0 if name == "tens" else 2.0 for name in NAMES])  # Gamma shapes
INTERVALS = [list(range(m, n + 1)) for m in NUMBERS for n in range(m, 101)]
MEMBERSHIP = np.array([np.isin(NUMBERS, c) for c in RULES + INTERVALS], dtype="float64")
# log P(x | h) of one example x (column x - 1) under each hypothesis.
EXAMPLE_LOG_LIK = np.log(ALPHA * MEMBERSHIP / MEMBERSHIP.sum(axis=1, keepdims=True) + (1 - ALPHA) / 100)
RULE_MEMBERSHIP = MEMBERSHIP[:N_RULES]


def beta22_quantile(q):
    """The Beta(2, 2) inverse CDF: F(x) = 3x^2 - 2x^3 solved for x."""
    return 0.5 + jnp.sin(jnp.arcsin(2 * q - 1) / 3)


@lru_cache(maxsize=4)
def set_tables(sets):
    """Per example set ("16,8"), what no parameter changes: log P(D | rule)
    for each rule, and, since every interval has the same prior, the 5,050
    intervals as one hypothesis: their total evidence sum_j P(D | interval j)
    and, for each target, the share of that evidence from intervals that
    contain it. The posterior is then exactly the one over all hypotheses."""
    log_lik = np.stack([EXAMPLE_LOG_LIK[:, np.array([int(x) for x in s.split(",")]) - 1].sum(axis=1) for s in sets])
    interval_log_lik = log_lik[:, N_RULES:]
    log_evidence = logsumexp(interval_log_lik, axis=1)
    in_concept = np.exp(interval_log_lik - log_evidence[:, None]) @ MEMBERSHIP[N_RULES:]
    return log_lik[:, :N_RULES], log_evidence, in_concept


def predict(params, context):
    sets, set_index = np.unique(np.asarray(context["number_set"], dtype=str), return_inverse=True)
    cell = set_index * 100 + np.asarray(context["target"], dtype=int) - 1
    rule_log_lik, interval_log_evidence, interval_in_concept = set_tables(tuple(sets))
    lambda_0 = beta22_quantile(params["q_lambda_0"])
    weights = gammaincinv(WEIGHT_SHAPE, jnp.stack([params["q_" + name] for name in NAMES]))
    log_rules = jnp.log(lambda_0) + jnp.log(weights / jnp.sum(weights))[None, :] + rule_log_lik
    log_intervals = jnp.log1p(-lambda_0) - 2 * np.log(100) + interval_log_evidence
    log_joint = jnp.concatenate([log_rules, log_intervals[:, None]], axis=1)
    posterior = jnp.exp(log_joint - jlogsumexp(log_joint, axis=1, keepdims=True))
    in_concept = posterior[:, :N_RULES] @ RULE_MEMBERSHIP + posterior[:, N_RULES:] * interval_in_concept
    # Rounding can put a sure membership a few ulps above 1.
    return jnp.clip(in_concept.reshape(-1)[cell], 0.0, 1.0)
