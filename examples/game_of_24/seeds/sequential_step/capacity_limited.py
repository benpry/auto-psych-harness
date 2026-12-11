"""Capacity-limited search that starts over: the searcher holds only as many states as its memory allows, culling the rest when it overflows, and starts over from the start when the next result would overflow it.

Adapted from Cheyette, Chen, Hofer, Callaway, Bramley & Tenenbaum (2025),
"Decompose, deduce, and dispose: a memory-limited metacognitive model of human
problem solving", Proceedings of the Cognitive Science Society 47 (Minesweeper):

- Their memory buffer of hypotheses is the set of states held, with a
  capacity of 2 + `spare_capacity` states (their L bits): the state worked on
  and a state just made are held in full, and when the load exceeds the
  capacity every other held state is culled by the smallest factor that fits
  it (their dropping probability p_L). The spare capacity is fitted on a log
  scale: the data can want it near 0, where the log of a culled memory moves
  as 1 / spare. The carry holds each slot's probability of being
  remembered: the expected effect of their random culls.
- Their metacognitive planner weighs thinking more, worth the information gain
  less beta_O times the information it would lose, against starting over,
  worth 0, by a softmax. Here the loss is how far the next result would
  overflow the memory, and `gain` stands in for the information gain:
  P(start over) = sigmoid(beta_overflow * overflow - gain).
- Starting over flushes memory to the start, where the searcher works next;
  thinking more works best-first on a held open state, weighted by how well
  it is remembered. Since a move to the start can be either, the memory after
  it mixes the two by the posterior that it started over.
"""

import jax
import jax.numpy as jnp

from g24_library import blended_heuristic
from g24_vectorized import EXPLORE, MOVE, focus_choice, frontier, masked_softmax

PARAM_NAMES = ["spare_capacity", "beta_overflow", "gain", "log10_state_temperature", "log10_op_temperature"]
PARAM_BOUNDS = [(1e-6, 38.0), (0.0, 10.0), (-10.0, 10.0), (-1.5, 2.0), (-1.5, 2.0)]
PARAM_TYPES = ["float"] * 5
INITIAL_PARAMS = [6.0, 1.0, 2.0, 0.0, 0.0]
SEARCH_SPACING = {"spare_capacity": "log"}


def state_features(state, target):
    return [blended_heuristic(tuple(float(x) for x in state), target)]


def carry_init(params, n_slots):
    return jax.nn.one_hot(0, n_slots, dtype=float)   # the start (slot 0) is held


def _branches(step, held, params, tables):
    """The logit of P(start over), and the probability of the step's action
    when thinking more and when starting over (with their normalizer)."""
    active, remaining = frontier(step, tables)
    slots, here = jnp.maximum(step["slots"], 0), step["position_slot"]
    h = tables["features"][:, 0]
    think = masked_softmax(-h[slots] / 10.0 ** params[3] + jnp.log(jnp.maximum(held, 1e-30)), active)
    start = jnp.where(active[0], jax.nn.one_hot(0, active.shape[0]), 0.0)
    op_p = masked_softmax(-h[tables["op_result"][slots[here]]] / 10.0 ** params[4], remaining[here])
    logit = params[1] * jnp.maximum(held.sum() + 1 - (2 + params[0]), 0.0) - params[2]
    restart = jax.nn.sigmoid(logit)
    norm = (1 - restart) * think.sum() + restart * start.sum()
    return logit, focus_choice(step, think, op_p), focus_choice(step, start, op_p), norm


def step_prob(step, values, params, tables):
    logit, think, start, norm = _branches(step, step["carry"], params, tables)
    restart = jax.nn.sigmoid(logit)
    return jnp.where(norm > 0, ((1 - restart) * think + restart * start) / jnp.where(norm > 0, norm, 1.0), 0.0)


def carry_update(carry, step, values, params, tables):
    logit, think, start, _ = _branches(step, carry, params, tables)
    # The posteriors that the action started over and that it thought more, each
    # in logs (never one as 1 minus the other, which cancels when either is
    # near 1; the probabilities reach 1e-300, where a quotient's gradient
    # overflows). An action neither branch takes (a lapse) leaves the prior.
    restart, go_on = jax.nn.log_sigmoid(logit), jax.nn.log_sigmoid(-logit)
    both = jnp.exp(go_on) * think + jnp.exp(restart) * start
    log = lambda x: jnp.log(jnp.where(x > 0, x, 1.0))
    posterior = lambda prior, p: jnp.where(both > 0, jnp.where(p > 0, jnp.exp(prior + log(p) - log(both)), 0.0),
                                           jnp.exp(prior))
    held = posterior(restart, start) * carry_init(params, carry.shape[0]) + posterior(go_on, think) * carry
    lanes = jnp.arange(carry.shape[0])
    worked = jnp.where(step["kind"] == MOVE, step["move_slot"], step["position_slot"])
    made = jnp.where((step["kind"] == EXPLORE) & (step["result_slot"] >= 0), step["result_slot"], worked)
    kept = (lanes == worked) | (lanes == made)
    held = jnp.where(kept, 1.0, held)
    others = jnp.where(kept, 0.0, held).sum()
    cull = jnp.clip(1 - jnp.maximum(held.sum() - (2 + params[0]), 0.0) / jnp.maximum(others, 1e-30), 0.0, 1.0)
    return jnp.where(kept, held, cull * held)
