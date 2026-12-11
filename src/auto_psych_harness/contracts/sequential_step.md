## The model contract (`sequential_step`)

Write your model as one self-contained Python file, `model.py`, in your workspace. It gives the
probability of each step's action in a sequential task. It must define:

- a **module docstring** whose first line states your hypothesis in one sentence; the rest gives
  the rationale: how it differs from the models tried so far, and a one-line mechanistic
  justification for each parameter;
- `PARAM_NAMES`: a list literal of unique parameter names (write the names out: the harness reads
  them from the file), `PARAM_BOUNDS`: finite `(low, high)` pairs, `INITIAL_PARAMS`: a value
  within each, and `PARAM_TYPES`: `"int"` or `"float"` for each;
- `step_prob(step, values, params, tables)`: the probability of one step's action, written in
  JAX for a single step (the harness batches it over every step). `params` is the parameter
  vector, in `PARAM_NAMES` order. Optional: `state_features`, `prepare_versions`,
  `version_values` (bottom-up values for tree search), `latent_prior` (a per-trace latent, such
  as an attention mask, which the harness filters by Bayes' rule), `carry_init` / `carry_update`
  (state carried from step to step that depends on the parameters), and `SEARCH_SPACING`.

The task's code in `task_code/` is your library: its docstrings describe every function above and
every field of `step`, `tables` and `versions`, and the models in the zoo are complete examples to
start from. Import from it, the standard library, `numpy` and `jax` only.

Rules:

- At every step the probabilities your model gives the task's possible actions sum to 1, or to 0
  when it predicts nothing more. Actions outside your model's support (a person's slip) must get
  0 without an error. The harness checks normalization on every step it predicts.
- The harness mixes your distribution with a fixed lapse of $lapse over the legal actions, the
  same for every model: do not implement a lapse yourself.
- Write array code: `jnp` operations and masks (`jnp.where`), not Python `if`/`for` over values
  that depend on the parameters or the step (loops with a fixed bound are fine). Index with
  `jnp.maximum(i, 0)` where an index can be -1, and mask the result.
- What a step knows is everything the person did before it, which does not depend on the
  parameters; precompute anything parameter-free in `state_features` or `prepare_versions`.
  When you need a running quantity whose update involves a parameter, carry it.
- Every float parameter must change the likelihood smoothly: the fit follows exact gradients, so
  a hard threshold on a parameter stalls it; use a softmax or sigmoid. Declare discrete
  parameters (a beam size) `"int"` with integer bounds: the fit is repeated for every
  combination of integer levels, so keep their ranges small (at most 64 combinations).

The harness fits the parameters by maximum likelihood on the visible traces and scores each
model on held-out traces, revealed one step at a time.

Before you finish, run the self-check from your workspace:

    auto-psych-harness check-model --workspace .

It runs the admission checks (normalized distributions, in-range indexing without NaNs, a finite
gradient), then a short fit on a few visible groups, and reports the fitted parameters and how
long the fit took. A parameter at its bound is worth a second look; if the short fit takes more
than a minute, make the model cheaper.
