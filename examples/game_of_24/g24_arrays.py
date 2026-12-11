"""A model's view of a Game-of-24 `History`, as the arrays the `sequential_step` contract scores.

Ported from think-aloud (sc:~/llm-verbal-protocol, commit 62c68ec9b),
`src/cog_models/library/_vectorized.py` (`_build_arrays`). Its contract and field reference
follow, as think-aloud wrote them; the harness (`auto_psych_harness.contracts.sequential_step`)
now owns the lapse mixture, the latent filter and the batching.

A model is a module with `PARAM_NAMES` / `PARAM_BOUNDS` / `PARAM_TYPES` / `INITIAL_PARAMS` and
array functions over a `History` — the parameter-free structure of the traces. A model owns only
what the next action's probability is. Everything but `step_prob` is optional:

- `state_features(state, target) -> 1-D array`: plain Python, parameter-free,
  evaluated once per state into `tables["features"]` (states x features).
- `prepare_versions(history, tables) -> {name: (versions, ...)}`:
  parameter-free per-version arrays (numpy), merged into `versions`.
- `version_values(versions, params, tables, levels) -> {name: (versions, ...)}`:
  per-version quantities (values, option probabilities), batched over all
  node versions; `levels` are `History.levels`, smallest states first.
- `step_prob(step, values, params, tables) -> (L,)` or a scalar: the
  probability of one step's action under each of L latent components, written
  for a single step and batched over all of them by the harness.
- `latent_prior(params) -> (L,)`: the prior of a per-trial latent, updated by
  Bayes' rule on each step's probabilities; without it there is one component.
- `carry_init(params, n_slots) -> pytree` and `carry_update(carry, step,
  values, params, tables) -> pytree` (both or neither): state the model
  carries along a trace and that may depend on the parameters — a fading
  memory, values learned online, a strategy that switches. `carry_init` gives
  the state before the first action, its array shapes depending only on
  `n_slots` (an axis of that length indexes the trace's slots, which keep
  their indices as the trace grows); `carry_update` the state after `step`'s
  action. `step_prob` reads the state before its step's action as
  `step["carry"]`.
- `SEARCH_SPACING = {name: "log" | "linear"}`: how the fitter spaces a float
  parameter's search (default: log for a positive range spanning 10x or more).

What a step's action can be: a move to a visited state other than the
position, an operation of the position (an explore), or the declaration of a
subgoal — a state one operation from a goal, the goal being the target or the
current subgoal (the last declared); the probabilities a model gives these
must sum to 1 at every step (or to 0: it predicts nothing more). Actions
outside these (a person's slip, a subgoal of some other goal) get probability
0 from the model and are scored by the lapse alone. Every parameter must be
differentiable: the fit follows exact gradients, so a hard threshold on a
parameter stalls it (integer parameters are enumerated instead).

A `step` (one step's arrays, before its action):
- `kind`: `MOVE`, `EXPLORE` or `SUBGOAL`; `op`: the explored operation's index
  among the position's operations (-1 if it is not one); `move_to`: the state
  moved to; `result_slot`: the slot an explore's result occupies after the
  action (its own, or the next new one; -1 when no state results);
  `subgoal_to`, `subgoal_of`: the subgoal declared and its goal,
  and `subgoal_legal`, whether it is one operation from that goal; `position`,
  `moved` (the state just moved to, -1 if the last action was not a move),
  `reached` (the state the last action reached: an explore's result, a move's
  destination), `subgoal` (the last declared, -1 if none): state ids.
- the frontier view, over `slots` (the trace's states in the order first
  reached, -1 padding): `visited`, `tried` (slots x operations), `explored`
  (explores from each slot, repeats included); `position_slot`, `move_slot`,
  `moved_slot`, `reached_slot`.
- the tree view, over node versions (a visited state with what was tried from
  it and its visited children's versions): `root_v` (the start's), `position_v`,
  `moved_v`, `action_v` (the action's node: the position's for an explore, the
  destination's for a move), and `path_version` / `path_op` / `path_ok`, every
  path of tried edges from the start's version to the action's node.
- `n_legal`, `trace`, `t`, `real`: the harness's bookkeeping.
`tables` holds per state `n_numbers`, `numbers` (padded with zeros to 4),
`is_target`, `n_subgoals` (for a goal — the target, and every state a step
declares a subgoal of — how many subgoals it has), `op_result` (the state id
of each operation's result), `op_operator` (its operator's index in
`OPERATORS`, "+-*/"), `op_valid`, and `features`; `versions` holds
`state`, `tried`, `child` (the child's version, -1), `kind` (`UNVISITED`,
`TERMINAL` or `CHILD` per operation), and each version's state's `result` and
`valid`. Indices of -1 mean none: clamp with `jnp.maximum(i, 0)` and mask.

Changes in the port, none of which changes a value: the trace's `slots` sit under
`arrays["traces"]` (the contract hands each step its trace's entries), and `steps["real"]` marks
the steps that are not padding.
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from auto_psych_harness.contracts.sequential_step import StepArrays
from g24_history import History


@lru_cache(maxsize=None)
def _state_features(model, state: tuple, target: int) -> np.ndarray:
    return np.asarray(model.state_features(state, target), float)


def build_arrays(model, history: History) -> StepArrays:
    """The model's view of `history` as device arrays (parameter-free), with its levels."""
    features = (np.array([_state_features(model, s, history.target) for s in history.states])
                if hasattr(model, "state_features") else np.zeros((len(history.states), 0)))
    tables = dict(n_numbers=history.n_numbers, numbers=history.numbers, is_target=history.is_target,
                  n_subgoals=history.n_subgoals, op_result=history.op_result, op_valid=history.op_valid,
                  op_operator=history.op_operator, features=features)
    versions = dict(state=history.version_state, tried=history.version_tried, child=history.version_child,
                    kind=history.version_kind, result=history.op_result[history.version_state],
                    valid=history.op_valid[history.version_state])
    if hasattr(model, "prepare_versions"):
        versions |= model.prepare_versions(history, tables)
    steps = {name[len("step_"):]: getattr(history, name) for name in vars(history) if name.startswith("step_")}
    steps |= dict(path_version=history.path_version, path_op=history.path_op, path_ok=history.path_ok,
                  real=history.step_kind > 0)
    contexts = dict(visited=history.context_visited, tried=history.context_tried, explored=history.context_explored)
    shape = (len(history.trace_length), history.max_length)
    arrays = jax.tree.map(jnp.asarray, dict(tables=tables, versions=versions, steps=steps, contexts=contexts,
                                            traces=dict(slots=history.trace_slots), shape=np.zeros(shape)))
    return StepArrays(arrays, history.levels)
