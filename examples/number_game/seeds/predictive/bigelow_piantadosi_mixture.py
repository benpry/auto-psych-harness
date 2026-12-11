"""Bayesian concept learning over rules and intervals, rules equally likely:
the Mixture Model of Bigelow & Piantadosi (2016).

"Inferring priors in compositional cognitive models" (CogSci 2016), after
Tenenbaum (2000). A learner who sees the example set D considers 45 rule
concepts (odd, even, primes, squares, cubes, powers of 2-10, powers of 2
without 32, powers of 2 with 37, multiples of 3-9, 11 and 12, numbers ending
in 0-9, numbers containing the digit 0-9) and the 5,050 intervals [m, n] of
1..100. The grammar's first choice is a rule, with probability lambda_0, or an
interval; a rule is then drawn uniformly, and an interval as two numbers of
1..100, so each interval has prior (1 - lambda_0) / 100^2 (a pair with m > n
is the empty set and no concept). Each example is drawn from the concept with
probability 0.9 (uniformly: the size principle) and from 1..100 otherwise.
The probability of answering "yes" to a target is the posterior probability
that the concept contains it.

lambda_0 has a Beta(2, 2) prior (the normalised Gamma(2, 1) priors on the two
grammar weights). The harness puts a uniform prior on each parameter in
PARAMS, so the parameter is lambda_0's prior quantile q_lambda_0:
lambda_0 = F^-1(q_lambda_0) for the Beta(2, 2) CDF F, which makes the prior
on lambda_0 exactly Beta(2, 2).

The concepts are those of the paper's implementation, LOTlib's
`independent_grammar`, except that odd numbers include 1 and primes exclude it.
Ported from auto-psych's PyMC seed of the same name.
"""

from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp as jlogsumexp
from scipy.special import logsumexp

PARAMS = {"q_lambda_0": (0.0, 1.0)}

ALPHA = 0.9
NUMBERS = np.arange(1, 101)


def rule_concepts():
    rules = {
        "odd": [n for n in NUMBERS if n % 2 == 1],
        "primes": [n for n in NUMBERS if n > 1 and all(n % a for a in range(2, int(n**0.5) + 1))],
        "squares": [n * n for n in range(1, 11)],
        "cubes": [n**3 for n in range(1, 5)],
        "powers of 2, not 32": [2, 4, 8, 16, 64],
        "powers of 2, or 37": [2, 4, 8, 16, 32, 37, 64],
        "even": list(range(2, 101, 2)),
    }
    rules.update({f"multiples of {m}": list(range(m, 101, m)) for m in [3, 4, 5, 6, 7, 8, 9, 11, 12]})
    rules.update({f"powers of {m}": [m**k for k in range(1, 8) if m**k <= 100] for m in range(2, 11)})
    rules.update({f"ends in {d}": [n for n in NUMBERS if n % 10 == d] for d in range(10)})
    rules.update({f"contains digit {d}": [n for n in NUMBERS if str(d) in str(n)] for d in range(10)})
    return rules


RULES = list(rule_concepts().values())
N_RULES = len(RULES)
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
    log_rules = jnp.log(lambda_0) - np.log(N_RULES) + rule_log_lik
    log_intervals = jnp.log1p(-lambda_0) - 2 * np.log(100) + interval_log_evidence
    log_joint = jnp.concatenate([log_rules, log_intervals[:, None]], axis=1)
    posterior = jnp.exp(log_joint - jlogsumexp(log_joint, axis=1, keepdims=True))
    in_concept = posterior[:, :N_RULES] @ RULE_MEMBERSHIP + posterior[:, N_RULES:] * interval_in_concept
    # Rounding can put a sure membership a few ulps above 1.
    return jnp.clip(in_concept.reshape(-1)[cell], 0.0, 1.0)
