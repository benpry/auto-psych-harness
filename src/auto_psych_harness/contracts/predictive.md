## The model contract (`predictive`)

Write your model as one self-contained Python file, `model.py`, in your workspace. It must define:

- a **module docstring** that states your hypothesis in plain words (what people do and why);
- `PARAMS`: a dict literal mapping each free parameter's name (an identifier) to finite
  `(low, high)` bounds, for example `PARAMS = {"beta": (0.0, 10.0)}`. It may be empty. Write the
  names out in the literal: the harness reads them from the file;
- `predict(params, context)`: return the model's prediction for **every** trial in `context`, as a
  NumPy array. `params` maps each name in `PARAMS` to a float. For a binary response the prediction
  is P(response = 1) on each trial, a number in [0, 1].

`predict` may be called with any set of trials: all visible trials at once, but held-out trials a
few at a time (each group's next trial, in order). Compute each trial's prediction from its own
entry in `context` only, never from other trials in the same call.

The harness owns the likelihood: it scores your predictions against the responses and fits `PARAMS`
by maximum likelihood. Do not read the responses, data files, or anything outside `context` in
`predict`. The prediction must be valid (finite, in range) at every parameter value within the
bounds. Use `numpy` and `scipy` only.

Before you finish, run the self-check from your workspace:

    auto-psych-harness check-model --workspace .

It runs the same checks the harness's admission gate runs, then fits your model on the visible data
and reports the fitted parameters. A parameter at its bound is worth a second look.
