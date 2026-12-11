# Ported from think-aloud (sc:~/llm-verbal-protocol, commit 62c68ec9b), src/cog_models/library/mechanisms/vectorized.py.
"""Helpers for vectorized (JAX) models: the masked reductions and tree
recursions a model would otherwise write by hand.

Structure — visited, tried, terminal, the target, the position — arrives as
masks and kind codes, so a model rarely branches on a traced value; where it
does, these do it safely (an empty option set gives zeros and a finite
gradient, not NaN). Loops with a fixed bound can stay Python loops: JAX
unrolls them.
"""

import jax
import jax.numpy as jnp

from g24_history import CHILD, EXPLORE, MOVE, OPERATORS, SUBGOAL, TERMINAL, UNVISITED

__all__ = ["BIG", "CHILD", "EXPLORE", "MOVE", "OPERATORS", "SUBGOAL", "TERMINAL", "UNVISITED", "by_kind", "bottom_up",
           "committed", "focus_choice", "frontier", "masked_softmax", "missing_numbers", "path_mass"]

# A finite stand-in for infinity (24 computed: +BIG; a computed dead end: -BIG),
# so masked arithmetic never produces inf - inf.
BIG = 1e30


def masked_softmax(logits, mask, axis=0):
    """Softmax over the entries where `mask` holds (broadcast against
    `logits`); all-false gives zeros."""
    mask = jnp.broadcast_to(mask, logits.shape)
    top = jnp.max(jnp.where(mask, logits, -jnp.inf), axis=axis, keepdims=True)
    exps = jnp.exp(jnp.where(mask, logits - jnp.where(jnp.isfinite(top), top, 0.0), -jnp.inf))
    total = exps.sum(axis=axis, keepdims=True)
    return exps / jnp.where(total > 0, total, 1.0)


def by_kind(kind, *, unvisited, terminal, child):
    """Select per operation by what its result is: not visited, a computed
    single number, or a visited state (with a version)."""
    return jnp.where(kind == TERMINAL, terminal, jnp.where(kind == CHILD, child, unvisited))


def path_mass(probs, path_version, path_op, path_ok):
    """The probability of descending to a step's node: over its paths from
    the start, the product of the chosen edges' probabilities, summed.
    `probs` is (versions, operations, ...)."""
    edges = jnp.where((path_version >= 0)[..., None], probs[jnp.maximum(path_version, 0), jnp.maximum(path_op, 0)], 1.0)
    return jnp.where(path_ok[:, None], edges.prod(axis=1), 0.0).sum(axis=0)


def bottom_up(stage, versions, levels, *, up, init):
    """Evaluate `stage(version, child_up) -> dict` over every version, level by
    level from the smallest states, where `child_up` (operations, ...) is the
    `up` output of each operation's child version (`init` where the result
    has none). Returns the outputs for all versions."""
    outputs, upward = [], None
    for _, lo, hi in levels:
        block = jax.tree.map(lambda x: x[lo:hi], versions)
        child = jnp.maximum(block["child"], 0)
        child_up = (jnp.broadcast_to(init, child.shape + init.shape) if upward is None
                    else jnp.where((block["child"] >= 0).reshape(child.shape + (1,) * init.ndim), upward[child], init))
        out = jax.vmap(stage)(block, child_up)
        outputs.append(out)
        upward = out[up] if upward is None else jnp.concatenate([upward, out[up]])
    return jax.tree.map(lambda *xs: jnp.concatenate(xs), *outputs)


def frontier(step, tables, beam=None):
    """The search frontier at a step: per slot, whether its state is visited,
    has two or more numbers and an operation not yet tried (and, with a
    `beam`, fewer than `beam` explores); and per slot and operation, whether
    the operation is still untried. Slots are in the order states were first
    reached."""
    slots = jnp.maximum(step["slots"], 0)
    remaining = tables["op_valid"][slots] & ~step["tried"]
    active = (step["slots"] >= 0) & step["visited"] & (tables["n_numbers"][slots] > 1) & remaining.any(axis=1)
    if beam is not None:
        active &= step["explored"] < beam
    return active, remaining


def committed(active, *, latest):
    """All focus on one active slot: the latest-created (depth-first) or the
    earliest-created (breadth-first); zeros when none is active."""
    n = active.shape[0]
    focus = n - 1 - jnp.argmax(active[::-1]) if latest else jnp.argmax(active)
    return jnp.where(active.any(), jax.nn.one_hot(focus, n), 0.0)


def focus_choice(step, state_p, op_p):
    """The probability of a step's action for a searcher that works on slot
    s with probability `state_p[s]` (moving there first when it stands
    elsewhere) and there tries operation k with probability `op_p[k]`."""
    here, there = step["position_slot"], step["move_slot"]
    move = jnp.where(there != here, state_p[there], 0.0)
    explore = jnp.where(step["op"] >= 0, state_p[here] * op_p[jnp.maximum(step["op"], 0)], 0.0)
    return jnp.where(step["kind"] == MOVE, move, jnp.where(step["kind"] == EXPLORE, explore, 0.0))


def missing_numbers(tables, states, goal):
    """How many of the numbers of state `goal` (a multiset) each of `states`
    lacks: 0 when a state holds them all."""
    lanes = jnp.arange(4)
    g, g_ok = tables["numbers"][goal], lanes < tables["n_numbers"][goal]
    s, s_ok = tables["numbers"][states], lanes < tables["n_numbers"][states][..., None]
    need = ((g[:, None] == g[None, :]) & g_ok[None, :]).sum(axis=1)                    # each goal number's count
    have = ((s[..., None, :] == g[:, None]) & s_ok[..., None, :]).sum(axis=-1)       # ... and the state's
    return jnp.where(g_ok, jnp.maximum(need - have, 0) / jnp.maximum(need, 1), 0.0).sum(axis=-1)
