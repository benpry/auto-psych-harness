"""The Game-of-24 model library: what a model file imports.

Ported from think-aloud (sc:~/llm-verbal-protocol, commit 62c68ec9b),
`src/cog_models/library/__init__.py`. Layered by how fixed each part is:

**Frozen** (the objective): `g24_policy` defines the action grammar (`ExploreAction` /
`MoveAction` / `SetSubgoalAction`); `g24_history` compiles what each step knows, once per
dataset; `g24_arrays` turns a `History` into the arrays a model reads (its docstring is the full
reference of the model functions and of every field of `step`, `tables` and `versions`);
`g24_task` defines the transition function the actions range over; `g24_params` how declared
parameters are canonicalized. The harness's `sequential_step` contract scores the arrays with a
fixed lapse and the latent filter. Change any of these and scores stop being comparable.

**The vocabulary hypotheses are written in:** `g24_vectorized` holds the array helpers models
are written with (masked softmaxes, the search frontier, focus-then-operation choices, path
products, bottom-up recursions over the search tree); `g24_heuristics` and `g24_subgoals` the
parameter-free state values and subgoal trees models precompute in `state_features`.

Everything a model needs from the frozen layer and the heuristics is re-exported here, so a model
file opens with

    from g24_library import blended_heuristic, state_op_signatures
    from g24_vectorized import focus_choice, frontier, masked_softmax

The seed models (`seeds/sequential_step/` in the task directory; agents see them in the zoo) are
complete examples.
"""

from g24_history import History
from g24_policy import (
    ExploreAction,
    MoveAction,
    OtherAction,
    SetSubgoalAction,
    legal_actions,
    legal_subgoal_states,
    op_signature,
    realize_explore,
    state_op_signatures,
)
from g24_heuristics import (
    blended_heuristic,
    lookahead_distance,
    max_minus_rest,
    mult_heuristic,
    sum_heuristic,
)
from g24_subgoals import sensible_actions
from g24_params import canonicalize_params
from g24_task import generate_predecessors, generate_successors

__all__ = [
    "canonicalize_params",
    # Parameter-free structure of traces (frozen).
    "History",
    # Action grammar (frozen).
    "ExploreAction",
    "MoveAction",
    "SetSubgoalAction",
    "OtherAction",
    "legal_actions",
    "legal_subgoal_states",
    "op_signature",
    "realize_explore",
    "state_op_signatures",
    # Task semantics (frozen).
    "generate_successors",
    "generate_predecessors",
    # State-value components (vary these to hypothesize about value).
    "blended_heuristic",
    "lookahead_distance",
    "sensible_actions",
    "sum_heuristic",
    "mult_heuristic",
    "max_minus_rest",
]
