"""Tenenbaum's (2000) Bayesian model of the number game: rules and similarity.

"Rules and similarity in concept learning" (NIPS 12). A learner who sees the
example set X considers 5,083 hypotheses about the concept: 33 mathematical
properties (odd, even, squares, cubes, primes, multiples of 3-12, powers of
2-10, numbers ending in 1-9) and the 5,050 intervals [a, b] of 1..100. A
fraction lambda of the prior is spread uniformly over the properties, the rest
over the intervals by an Erlang density on their size,
p(h) ~ (|h| / sigma^2) exp(-|h| / sigma), so intervals of intermediate size
are favoured. Examples are sampled at random from the concept (the size
principle), and the probability of answering "yes" to a target is the
posterior probability that the concept contains it. His fit has lambda = 1/2,
sigma = 10; here both are fitted.

One addition: with pure strong sampling a target that is one of the examples
gets p(yes) = 1, and people answer "no" to such targets about a quarter of the
time (a log likelihood of -inf at every parameter value). So each example is
drawn from the concept with probability 1 - NOISE and uniformly from 1..100
otherwise, NOISE fixed at 0.1.

Priors: lambda ~ Beta(2, 2), sigma ~ LogNormal(log 10, 0.75). The harness puts
a uniform prior on each parameter in PARAMS, so the parameters are prior
quantiles, which makes the priors exactly these: lambda = F^-1(q_lambda) for
the Beta(2, 2) CDF F, and q_sigma is sigma's upper-tail quantile,
sigma = 10 exp(-0.75 Phi^-1(q_sigma)), so a large sigma (where the data push
it) has a small q_sigma, where floats are dense.
Ported from auto-psych's PyMC seed of the same name.
"""

from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp, ndtri

PARAMS = {"q_lambda": (0.0, 1.0), "q_sigma": (0.0, 1.0)}

NUMBERS = np.arange(1, 101)
NOISE = 0.1


def is_prime(n):
    return n > 1 and all(n % a for a in range(2, int(n**0.5) + 1))


def rule_concepts():
    rules = [
        [n for n in NUMBERS if n % 2 == 1],
        [n for n in NUMBERS if n % 2 == 0],
        [n * n for n in range(1, 11)],
        [n**3 for n in range(1, 5)],
        [n for n in NUMBERS if is_prime(n)],
    ]
    rules += [list(range(m, 101, m)) for m in range(3, 13)]
    rules += [[m**k for k in range(1, 8) if m**k <= 100] for m in range(2, 11)]
    rules += [[n for n in NUMBERS if n % 10 == d] for d in range(1, 10)]
    return rules


RULES = rule_concepts()
N_RULES = len(RULES)
RULE_MEMBERSHIP = np.array([np.isin(NUMBERS, r) for r in RULES], dtype="float64")
RULE_SIZES = RULE_MEMBERSHIP.sum(axis=1)
SIZES = np.arange(1, 101, dtype="float64")
N_INTERVALS_OF_SIZE = 101 - SIZES
_STARTS, _ENDS = np.array([(a, b) for a in NUMBERS for b in NUMBERS if a <= b]).T
INTERVAL_MEMBERSHIP = ((NUMBERS >= _STARTS[:, None]) & (NUMBERS <= _ENDS[:, None])).astype("float64")  # (5050, 100)
INTERVAL_SIZE_ONEHOT = (_ENDS - _STARTS == np.arange(100)[:, None]).astype("float64")  # (100 sizes, 5050)
LOG_NOISE = np.log(NOISE / 100)
LOG_IN_RULE = np.log((1 - NOISE) / RULE_SIZES + NOISE / 100)
LOG_IN_INTERVAL = np.log((1 - NOISE) / SIZES + NOISE / 100)


def beta22_quantile(q):
    """The Beta(2, 2) inverse CDF: F(x) = 3x^2 - 2x^3 solved for x."""
    return 0.5 + jnp.sin(jnp.arcsin(2 * q - 1) / 3)


def sigma_quantile(q):
    """The LogNormal(log 10, 0.75) value with upper-tail probability q."""
    return 10.0 * jnp.exp(-0.75 * ndtri(q))


@lru_cache(maxsize=4)
def set_tables(sets):
    """Per example set ("16,8"), what no parameter changes. An interval's
    likelihood depends only on its size s and the number k of examples it
    contains, ((1 - NOISE) / s + NOISE / 100)^k (NOISE / 100)^(n - k), and its
    prior only on s. So the intervals of each size act as one hypothesis: the
    log of their summed likelihood, and for each target the share of it from
    intervals that contain the target. The posterior is then exactly the one
    over all 5,050 intervals."""
    examples = [np.array([int(x) for x in s.split(",")]) for s in sets]
    n = np.array([len(e) for e in examples], dtype="float64")
    rule_hits = np.stack([RULE_MEMBERSHIP[:, e - 1].sum(axis=1) for e in examples])
    log_size_lik = np.empty((len(sets), 100))
    share = np.empty((len(sets), 100, 100))
    for u, e in enumerate(examples):
        k = INTERVAL_MEMBERSHIP[:, e - 1].sum(axis=1)
        lik = np.exp(k * LOG_IN_INTERVAL[_ENDS - _STARTS] + (len(e) - k) * LOG_NOISE)  # (5050,)
        size_lik = INTERVAL_SIZE_ONEHOT @ lik
        log_size_lik[u] = np.log(size_lik)
        share[u] = (INTERVAL_SIZE_ONEHOT * lik) @ INTERVAL_MEMBERSHIP / size_lik[:, None]
    return n, rule_hits, log_size_lik, share


def predict(params, context):
    sets, set_index = np.unique(np.asarray(context["number_set"], dtype=str), return_inverse=True)
    cell = set_index * 100 + np.asarray(context["target"], dtype=int) - 1
    n, rule_hits, log_size_lik, share = set_tables(tuple(sets))
    lam = beta22_quantile(params["q_lambda"])
    sigma = sigma_quantile(params["q_sigma"])
    log_rules = jnp.log(lam) - np.log(N_RULES) + rule_hits * LOG_IN_RULE + (n[:, None] - rule_hits) * LOG_NOISE
    log_erlang = jnp.log(SIZES / sigma**2) - SIZES / sigma
    log_size_prior = jnp.log1p(-lam) + log_erlang - logsumexp(np.log(N_INTERVALS_OF_SIZE) + log_erlang)
    log_joint = jnp.concatenate([log_rules, log_size_prior[None, :] + log_size_lik], axis=1)
    posterior = jnp.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
    in_concept = posterior[:, :N_RULES] @ RULE_MEMBERSHIP + jnp.einsum("us,ust->ut", posterior[:, N_RULES:], share)
    # Rounding can put a sure membership a few ulps above 1.
    return jnp.clip(in_concept.reshape(-1)[cell], 0.0, 1.0)
