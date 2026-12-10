## The model contract (`torch_distribution`)

Write your model as one self-contained Python file, `model.py`, in your workspace. It must define:

- a **module docstring** that states your hypothesis in plain words (what people do and why);
- `PARAMS`: a dict literal mapping each free parameter's name (an identifier) to finite
  `(low, high)` bounds, for example `PARAMS = {"weight": (0.0, 1.0), "log_sigma": (-2.0, 1.0)}`.
  It may be empty. Write the names out in the literal: the harness reads them from the file;
- `predict(params, context)`: return a `torch.distributions.Distribution` covering **every**
  trial in `context` with `batch_shape == (n,)`. `params` maps each name in `PARAMS` to a scalar
  `float64` PyTorch tensor. Keep calculations in PyTorch tensors (do not call `.item()`, `.detach()`,
  or convert to NumPy) so `torch_mle` can compute exact autograd gradients. $prediction

$event_shape_clause $min_scale_clause

Only exact allowlisted `torch.distributions` classes are accepted (custom subclasses are forbidden):

- **Continuous:** `Normal`, `MultivariateNormal`, `LowRankMultivariateNormal`, `StudentT`,
  `Laplace`, `Cauchy`, `LogNormal`, `Exponential`, `Gamma`, `Beta`, `Dirichlet`, `Uniform`
- **Discrete:** `Bernoulli`, `Categorical`, `Poisson`, `NegativeBinomial`, `Geometric`
- **Compositions (recursive, max depth 8):** `Independent`, `MixtureSameFamily` (with a
  `Categorical` mixture distribution)

`predict` may be called with any set of trials: all visible trials at once, but held-out trials a
few at a time (each group's next trial, in order). Compute each trial's distribution from its own
entry in `context` only, never from other trials in the same call.

The harness reconstructs your returned distribution and evaluates `log_prob` itself against the
responses. Do not read responses, data files, or anything outside `context` in `predict`.

Before you finish, run the self-check from your workspace:

    auto-psych-harness check-model --workspace .

It runs the same checks the harness's admission gate runs, then fits your model on the visible data
and reports the distribution type, in-sample log-likelihood, and fitted parameters. A parameter at
its bound is worth a second look.
