"""The ``sequential_step`` contract: the agent writes the probability of each step's action in a
sequential task, think-aloud's ``step_prob`` contract; the harness owns the lapse, the latent
filter and the batching.

A model file defines

- a module docstring stating the hypothesis;
- ``PARAM_NAMES`` (a list literal of unique strings, read without running the file),
  ``PARAM_BOUNDS`` (finite ``(low, high)`` pairs), ``INITIAL_PARAMS`` (within the bounds) and
  optionally ``PARAM_TYPES`` (``"int"`` or ``"float"`` per parameter; ints need integer bounds,
  and span at most ``fitting.MAX_INT_COMBINATIONS`` combinations of levels)
  and ``SEARCH_SPACING`` (``{name: "log" | "linear"}``);
- ``step_prob(step, values, params, tables)``: in JAX, for one step, the probability of the step's
  action under each of L latent components (``params`` is the canonical parameter vector);
- optionally ``state_features``, ``prepare_versions``, ``version_values``, ``latent_prior`` and
  ``carry_init`` / ``carry_update`` (both or neither). The task's code documents what each
  receives (for the Game of 24, ``g24_arrays.py``).

**What the task provides.** The context of a split is a mapping with ``n_options`` (the number
of candidate actions at each trial, a step) and ``sequence``, an object with

- ``restrict(groups) -> context``: the context of those groups' trials only;
- ``fit_arrays(model, groups=None) -> (StepArrays, n_steps)``: the observed steps of the
  context's whole traces (visible contexts only), and how many steps the fit averages over;
- ``prediction_plan(model, filtered) -> (prefix, batches)``: the observed steps of each trial's
  trace known to the context (for the filter; ``None`` unless ``filtered``, or if no trace has a
  known step, when every trial starts from the latent's prior and a fresh carried state), and batches
  ``(trials, prefix_trace, prefix_pos, candidates)``: trial positions in the context, each
  trial's trace in ``prefix`` and its position there, and the arrays of every candidate action of
  every trial (trace j holding trial j's candidates, in the order of the task's options).

``StepArrays.arrays`` holds ``tables`` and ``versions`` (passed to the model), ``steps`` (one
entry per step: ``trace``, ``t``, ``context``, ``real`` (not padding) and, in observed arrays,
``n_legal``, the step's lapse denominator, plus the task's own fields), ``contexts`` and
``traces`` (fields each step takes from its context and its trace) and ``shape`` (traces x
longest trace).

**The objective** is think-aloud's (``_vectorized.py`` at commit 62c68ec9b, ported here):

- *Fitting* (visible data, ``StepModel.objective``): the probability of every observed step,
  mixed over the latent's posterior given the trace so far (Bayes' rule on each step's
  probabilities) or along the carried state, then ``log((1 - lapse) * p + lapse / n_legal)``,
  summed. The model sees the observed actions here; visible responses may reach it.
- *Predicting* (``StepModel.predict``, every split): for each trial, the filter state after the
  earlier steps of its trace and the probability of each candidate action at its snapshot, mixed
  over that state: a distribution over the candidates that the family checks (it sums to 1 or to
  0) and scores. Held-out trials arrive step by step, so a prediction never sees its own action.
  An action outside the candidates gets probability 0 (think-aloud scored whatever ``step_prob``
  gave it, which its contract also required to be 0).

The lapse is the family's (``sequential_step``, 0.01 by default, as in think-aloud).
"""

from __future__ import annotations

import ast
import math
import time
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from string import Template
from typing import Any, Mapping

import numpy as np

from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import ContractViolation, ModelFailure

_STEP_BATCH = 4096     # steps evaluated together (think-aloud's)
PROBE_GROUPS = 2       # groups whose trials validate a model
SELF_CHECK_GROUPS = 8  # groups check-model fits (think-aloud's check uses 8 problems)
NORMALIZED_TOLERANCE = 1e-6


@dataclass(frozen=True)
class StepArrays:
    """A task's arrays for some steps (see the module docstring), and the static ``levels`` its
    models' ``version_values`` receive."""

    arrays: dict
    levels: tuple


def canonicalize_params(params, bounds, types=None) -> list[float]:
    """Each value clipped to its bounds, ints rounded: think-aloud's ``canonicalize_params``,
    so the optimizer and the model agree on which vectors are the same."""
    if len(params) != len(bounds):
        raise ValueError(f"params length {len(params)} != bounds length {len(bounds)}")
    types = types or ["float"] * len(params)
    out = []
    for value, (lo, hi), kind in zip(params, bounds, types):
        value = min(float(hi), max(float(lo), float(value)))
        out.append(float(round(value)) if kind == "int" else value)
    return out


# ---------------------------------------------------------------------------
# The engine (think-aloud's `_vectorized.py`, generic over the task's arrays)
# ---------------------------------------------------------------------------


def _jax():
    import jax
    import jax.numpy as jnp

    return jax, jnp


def _with_context(step, arrays):
    """A step's own arrays with the fields of its context and of its trace."""
    step = step | {name: table[step["context"]] for name, table in arrays["contexts"].items()}
    return step | {name: table[step["trace"]] for name, table in arrays["traces"].items()}


def _recurrent(model) -> bool:
    return hasattr(model, "carry_update")


def _values(params, arrays, model, levels):
    return model.version_values(arrays["versions"], params, arrays["tables"], levels) \
        if hasattr(model, "version_values") else {}


def _grid_trace(arrays):
    """Each step's trace, or one past the last for padding (dropped from grids)."""
    _, jnp = _jax()
    steps = arrays["steps"]
    return jnp.where(steps["real"], steps["trace"], arrays["shape"].shape[0])


def _step_probs(params, arrays, model, levels, batched=True, carries=None):
    """Every step's probability under each latent component: (steps, L); given a recurrent
    model's ``carries`` (one state per trace), also the state after each step."""
    jax, jnp = _jax()
    tables = arrays["tables"]
    values = _values(params, arrays, model, levels)

    def one(step):
        step = _with_context(step, arrays)
        if carries is None:
            return jnp.reshape(model.step_prob(step, values, params, tables), (-1,))
        step = step | {"carry": jax.tree.map(lambda c: c[step["trace"]], carries)}
        p = jnp.reshape(model.step_prob(step, values, params, tables), (-1,))
        return p, model.carry_update(step["carry"], step, values, params, tables)
    return jax.lax.map(one, arrays["steps"], batch_size=_STEP_BATCH if batched else None)


def _recurrent_probs(params, arrays, model, levels, batched=True, with_carries=False):
    """A recurrent model's step probabilities on the (traces, t) grid, by a scan along each
    trace, and which entries are steps; ``with_carries``, also the state before each entry and
    each trace's state after its last step."""
    jax, jnp = _jax()
    tables, steps = arrays["tables"], arrays["steps"]
    values = _values(params, arrays, model, levels)
    n_traces, n_t = arrays["shape"].shape
    index = jnp.full((n_traces, n_t), -1).at[_grid_trace(arrays), steps["t"]].set(
        jnp.arange(steps["trace"].shape[0]), mode="drop")
    start = jax.tree.map(jnp.asarray, model.carry_init(params, arrays["traces"]["slots"].shape[1]
                                                       if "slots" in arrays["traces"] else 0))

    def one(carry, i):
        step = _with_context(jax.tree.map(lambda x: x[jnp.maximum(i, 0)], steps), arrays) | {"carry": carry}
        p = jnp.reshape(model.step_prob(step, values, params, tables), (-1,))
        after = model.carry_update(carry, step, values, params, tables)
        new = jax.tree.map(lambda a, b: jnp.where(i >= 0, a, b), after, carry)
        return new, ((jnp.where(i >= 0, p, 0.0), carry) if with_carries else jnp.where(i >= 0, p, 0.0))

    def along(row):
        final, out = jax.lax.scan(one, start, row)
        return (out, final) if with_carries else out
    result = (jax.vmap(along) if batched else (lambda rows: jax.lax.map(along, rows)))(index)
    if with_carries:
        (p, before), final = result
        return p, index >= 0, before, final
    return result, index >= 0


def _grid_probs(params, arrays, model, levels):
    """Every step's per-component probability on the (traces, t) grid, and which entries are steps."""
    _, jnp = _jax()
    if _recurrent(model):
        return _recurrent_probs(params, arrays, model, levels)
    steps = arrays["steps"]
    p = _step_probs(params, arrays, model, levels)
    n_traces, n_t = arrays["shape"].shape
    rows = _grid_trace(arrays)
    grid = lambda x, fill: jnp.full((n_traces, n_t) + x.shape[1:], fill, x.dtype).at[rows, steps["t"]].set(
        x, mode="drop")
    return grid(p, 0.0), grid(jnp.ones(p.shape[0], bool), False)


def _safe_log(x):
    _, jnp = _jax()
    return jnp.log(jnp.where(x > 0, x, 1.0))


def _update(w, p_m):
    """Bayes' rule on one step: the posterior over the latent, and the step's mixed probability.
    The ratio is taken in logs: probabilities near 1e-200 occur, and the plain quotient's gradient
    squares its denominator."""
    _, jnp = _jax()
    mixed = w @ p_m
    ratio = jnp.where(p_m > 0, jnp.exp(_safe_log(p_m) - _safe_log(mixed)), 0.0)
    return jnp.where(mixed > 0, w * ratio, w), mixed


def _prior(params, model):
    _, jnp = _jax()
    return model.latent_prior(params) if hasattr(model, "latent_prior") else jnp.ones(1)


def _mixed(params, arrays, model, levels):
    """Each step's model probability, mixed over the latent's posterior given the trace so far,
    on a (traces, t) grid, and which entries are steps."""
    jax, jnp = _jax()
    prior = _prior(params, model)
    p, scored = _grid_probs(params, arrays, model, levels)
    if prior.shape[0] == 1:   # no latent: the posterior update is the identity
        return p[..., 0], scored
    n_traces = arrays["shape"].shape[0]
    init = jnp.broadcast_to(prior / prior.sum(), (n_traces, prior.shape[0]))
    _, mixed = jax.lax.scan(jax.vmap(_update), init, jnp.swapaxes(p, 0, 1))
    return mixed.T, scored


def _per_trace(params, lapse, arrays, model, levels):
    """Each trace's log-likelihood: the mixed probability of every step with the lapse."""
    _, jnp = _jax()
    steps = arrays["steps"]
    mixed, scored = _mixed(params, arrays, model, levels)
    n_traces, n_t = arrays["shape"].shape
    n_legal = jnp.ones((n_traces, n_t)).at[_grid_trace(arrays), steps["t"]].set(steps["n_legal"], mode="drop")
    return jnp.where(scored, jnp.log((1 - lapse) * mixed + lapse / n_legal), 0.0).sum(axis=1)


def _filter_states(params, arrays, model, levels):
    """The latent's posterior before every position of every trace and after its last step,
    (positions + 1, traces, L), and for a recurrent model its state there (traces, positions + 1,
    ...); ``None`` without one."""
    jax, jnp = _jax()
    prior = _prior(params, model)
    n_traces, n_t = arrays["shape"].shape
    carries = None
    if _recurrent(model):
        p, _, before, final = _recurrent_probs(params, arrays, model, levels, with_carries=True)
        carries = jax.tree.map(lambda b, f: jnp.concatenate([b, f[:, None]], axis=1), before, final)
    else:
        p, _ = _grid_probs(params, arrays, model, levels)
    init = jnp.broadcast_to(prior / prior.sum(), (n_traces, prior.shape[0]))
    if prior.shape[0] == 1:
        return jnp.ones((n_t + 1, n_traces, 1)), carries

    def step(w, p_m):
        new, _ = jax.vmap(_update)(w, p_m)
        return new, w
    final, before = jax.lax.scan(step, init, jnp.swapaxes(p, 0, 1))
    return jnp.concatenate([before, final[None]], axis=0), carries


def _corner(carry, fresh):
    """A trace's state in the shapes of ``fresh`` (a fresh state for the candidates' slots):
    ``fresh`` with the trace's own state over the leading entries they share."""
    def pad(c, s):
        s, c = np.array(s), np.asarray(c)
        overlap = tuple(slice(0, min(a, b)) for a, b in zip(c.shape, s.shape))
        s[overlap] = c[overlap]
        return s
    jax, _ = _jax()
    return jax.tree.map(pad, carry, fresh)


_JIT: dict = {}


def _jitted(name: str):
    """The engine's compiled functions, made on first use (jax is optional)."""
    if not _JIT:
        jax, _ = _jax()
        _JIT["step_probs"] = jax.jit(_step_probs, static_argnums=(2, 3, 4))
        _JIT["per_trace"] = jax.jit(_per_trace, static_argnums=(3, 4))
        _JIT["value_and_grad"] = jax.jit(jax.value_and_grad(lambda *a: _per_trace(*a).sum()), static_argnums=(3, 4))
        _JIT["filter_states"] = jax.jit(_filter_states, static_argnums=(2, 3))
    return _JIT[name]


# ---------------------------------------------------------------------------
# The loaded model
# ---------------------------------------------------------------------------


class StepObjective:
    """A model's log-likelihood over the observed steps of some traces (``fit_arrays``)."""

    def __init__(self, model: "StepModel", step_arrays: StepArrays, n_steps: float) -> None:
        self.model, self.step_arrays, self.n_steps = model, step_arrays, n_steps

    def value_and_grad(self, params) -> tuple[float, np.ndarray]:
        """The summed log-likelihood at ``params`` (a parameter vector) and its exact gradient."""
        jax, jnp = _jax()
        with jax.enable_x64():
            value, grad = _jitted("value_and_grad")(self.model.vector(params), self.model.family.lapse,
                                                    self.step_arrays.arrays, self.model.module,
                                                    self.step_arrays.levels)
            return float(value), np.asarray(grad)

    def per_trace(self, params) -> np.ndarray:
        """Each trace's log-likelihood at ``params``."""
        jax, _ = _jax()
        with jax.enable_x64():
            return np.asarray(_jitted("per_trace")(self.model.vector(params), self.model.family.lapse,
                                                   self.step_arrays.arrays, self.model.module,
                                                   self.step_arrays.levels))


@dataclass
class StepModel:
    """A loaded ``sequential_step`` model file."""

    path: Path
    hypothesis: str
    module: Any
    family: Any
    param_names: list[str]
    param_bounds: list[tuple[float, float]]
    param_types: list[str]

    @property
    def all_param_bounds(self) -> dict[str, tuple[float, float]]:
        return dict(zip(self.param_names, self.param_bounds))

    @property
    def search_spacing(self) -> list[str | None]:
        """The declared spacing of each float parameter (``None``: the fitter's default)."""
        declared = getattr(self.module, "SEARCH_SPACING", {})
        return [declared.get(n) for n, t in zip(self.param_names, self.param_types) if t == "float"]

    def canonicalize(self, values) -> list[float]:
        return canonicalize_params(list(values), self.param_bounds, self.param_types)

    def vector(self, params):
        """The canonical parameter vector (``params``: a mapping by name, or values in order)."""
        _, jnp = _jax()
        values = [params[n] for n in self.param_names] if isinstance(params, Mapping) else list(params)
        return jnp.asarray(self.canonicalize(values), float)

    def objective(self, train: ModelData, groups=None) -> StepObjective:
        """The fit's objective over the visible traces (of ``groups`` only, if given)."""
        jax, _ = _jax()
        with jax.enable_x64():
            step_arrays, n_steps = train.context["sequence"].fit_arrays(self.module, groups)
        return StepObjective(self, step_arrays, n_steps)

    def predict(self, params: Mapping[str, float], context: Any, n: int) -> np.ndarray:
        """Each trial's distribution over its candidate actions, flat in trial order (the
        ``sequential_step`` family's prediction)."""
        jax, jnp = _jax()
        sizes = np.asarray(context["n_options"], dtype=int)
        if len(sizes) != n:
            raise ValueError(f"the context has {len(sizes)} trials, not {n}")
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]) if n else np.zeros(0, int)
        out = np.zeros(int(sizes.sum()))
        model = self.module
        filtered = hasattr(model, "latent_prior") or _recurrent(model)
        with jax.enable_x64():
            vector = self.vector(params)
            prefix, batches = context["sequence"].prediction_plan(model, filtered)
            weights = carries = None
            if filtered and prefix is not None:
                weights, carries = _jitted("filter_states")(vector, prefix.arrays, model, prefix.levels)
                weights = np.asarray(weights)
            prior = np.asarray(_prior(vector, model), float)
            for trials, prefix_trace, prefix_pos, cand in batches:
                steps = cand.arrays["steps"]
                n_cand_traces = cand.arrays["shape"].shape[0]
                if _recurrent(model):
                    n_slots = cand.arrays["traces"]["slots"].shape[1] if "slots" in cand.arrays["traces"] else 0
                    fresh = jax.tree.map(np.asarray, model.carry_init(vector, n_slots))
                    own = [fresh if carries is None else
                           _corner(jax.tree.map(lambda c: np.asarray(c[k, pos]), carries), fresh)
                           for k, pos in zip(prefix_trace, prefix_pos)]
                    own += own[:1] * (n_cand_traces - len(own))
                    stacked = jax.tree.map(lambda *xs: np.stack(xs), *own)
                    probs, _ = _jitted("step_probs")(vector, cand.arrays, model, cand.levels, True, stacked)
                else:
                    probs = _jitted("step_probs")(vector, cand.arrays, model, cand.levels)
                probs = np.asarray(probs)
                real = np.asarray(steps["real"])
                owner = np.asarray(steps["trace"])[real]
                w = None if not filtered else weights[prefix_pos, prefix_trace] if weights is not None else \
                    np.broadcast_to(prior / prior.sum(), (len(trials), len(prior)))
                mixed = np.einsum("nl,nl->n", probs[real], w[owner]) if filtered else probs[real][:, 0]
                counts = np.bincount(owner, minlength=len(trials))
                if not np.array_equal(counts, sizes[trials]) or np.any(np.diff(owner) < 0):
                    raise RuntimeError("the task's candidate arrays disagree with its n_options")
                where = np.repeat(starts[trials], sizes[trials]) + (
                    np.arange(int(sizes[trials].sum())) - np.repeat(np.cumsum(sizes[trials]) - sizes[trials],
                                                                    sizes[trials]))
                out[where] = mixed
        return out


# ---------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------


def _list_literal(tree: ast.Module, name: str):
    value = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            value = node.value
    return value


PARAM_NAMES_LITERAL = 'PARAM_NAMES must be a list literal of strings, e.g. PARAM_NAMES = ["beta", "gamma"]'


class SequentialStepContract:
    """See the module docstring."""

    name = "sequential_step"
    model_filename = "model.py"
    fitters = ("jax_mle_screened",)

    @staticmethod
    def declared_params(tree: ast.Module, filename: str) -> tuple[str, ...]:
        """The names in the file's last top-level ``PARAM_NAMES = [...]`` list literal."""
        value = _list_literal(tree, "PARAM_NAMES")
        if value is None:
            raise ContractViolation(f"{filename} must define PARAM_NAMES; {PARAM_NAMES_LITERAL}")
        if not isinstance(value, ast.List) or not all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in value.elts):
            raise ContractViolation(f"in {filename}, {PARAM_NAMES_LITERAL}")
        return tuple(e.value for e in value.elts)

    def prompt_fragment(self, family: Any) -> str:
        """``sequential_step.md``, with the family's lapse."""
        text = files("auto_psych_harness.contracts").joinpath("sequential_step.md").read_text(encoding="utf-8")
        return Template(text).substitute(lapse=f"{getattr(family, 'lapse', 0.0):g}")

    def load(self, path: Path, family: Any) -> StepModel:
        """The model file, checked without data (think-aloud's ``validate_module`` rules)."""
        from auto_psych_harness.contracts.predictive import load_module

        path = Path(path).resolve()
        if not hasattr(family, "lapse") or getattr(family, "name", None) != "sequential_step":
            raise ValueError(f"the sequential_step contract needs the sequential_step family, not {family!r}")
        module, docstring = load_module(path)
        if not docstring.strip():
            raise ContractViolation(f"{path.name} must start with a docstring stating the hypothesis")
        declared = self.declared_params(ast.parse(path.read_bytes()), path.name)
        if not callable(getattr(module, "step_prob", None)):
            raise ContractViolation(f"{path.name} must define step_prob(step, values, params, tables)")
        for name in ("PARAM_NAMES", "PARAM_BOUNDS", "INITIAL_PARAMS"):
            if not isinstance(getattr(module, name, None), list):
                raise ContractViolation(f"{path.name} must define {name} as a list")
        names, bounds, initial = module.PARAM_NAMES, module.PARAM_BOUNDS, module.INITIAL_PARAMS
        if list(names) != list(declared):
            raise ContractViolation(f"PARAM_NAMES must not change after its list literal: the file declares "
                                    f"{list(declared)}, but PARAM_NAMES holds {list(names)} when it runs")
        if not len(names) == len(bounds) == len(initial):
            raise ContractViolation("PARAM_NAMES, PARAM_BOUNDS and INITIAL_PARAMS must have equal lengths")
        if len(set(names)) != len(names):
            raise ContractViolation("PARAM_NAMES must be unique strings")
        clean = []
        for name, bound, value in zip(names, bounds, initial):
            try:
                lo, hi = (float(v) for v in bound)
            except (TypeError, ValueError):
                raise ContractViolation(f"{name} bounds {bound!r} must be two finite numbers") from None
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                raise ContractViolation(f"{name} bounds {bound!r} must be two finite numbers, low <= high")
            if not (isinstance(value, (int, float)) and math.isfinite(value) and lo <= value <= hi):
                raise ContractViolation(f"initial {name}={value!r} must be finite and within ({lo}, {hi})")
            clean.append((lo, hi))
        types = list(getattr(module, "PARAM_TYPES", None) or ["float"] * len(names))
        if len(types) != len(names) or any(t not in ("int", "float") for t in types):
            raise ContractViolation('PARAM_TYPES must give "int" or "float" for each parameter')
        for name, (lo, hi), kind in zip(names, clean, types):
            if kind == "int" and not (lo.is_integer() and hi.is_integer()):
                raise ContractViolation(f"{name} is an int parameter, so its bounds must be integers")
        from auto_psych_harness.fitting import check_int_grid

        check_int_grid(clean, types)
        spacing = getattr(module, "SEARCH_SPACING", {})
        if not isinstance(spacing, Mapping) or any(v not in ("log", "linear") for v in spacing.values()):
            raise ContractViolation('SEARCH_SPACING must map parameter names to "log" or "linear"')
        for name, kind in spacing.items():
            lo = clean[list(names).index(name)][0] if name in names else None
            if name not in names:
                raise ContractViolation(f"SEARCH_SPACING names {name!r}, which is not in PARAM_NAMES")
            if kind == "log" and lo <= 0:
                raise ContractViolation(f"log spacing of {name} needs a positive lower bound")
        if hasattr(module, "carry_init") != hasattr(module, "carry_update"):
            raise ContractViolation("a model carrying state defines both carry_init and carry_update")
        return StepModel(path, docstring.strip(), module, family, list(names), clean, types)

    def validate(self, path: Path, data: ModelData, family: Any) -> StepModel:
        """``load``, then on the trials of a few groups of ``data`` (visible) at the initial
        parameters: every candidate distribution sums to 1 or 0, the observed steps index in range
        and make no NaN (``checkify``), and the fit's objective and gradient are finite."""
        jax, _ = _jax()
        from jax.experimental import checkify

        model = self.load(path, family)
        groups = sorted(set(np.asarray(data.groups).tolist()))[:PROBE_GROUPS]
        probe = data.context["sequence"].restrict(groups)
        initial = model.canonicalize(model.module.INITIAL_PARAMS)
        params = dict(zip(model.param_names, initial))
        try:
            family.check_prediction(model.predict(params, probe, len(probe["n_options"])), probe["n_options"])
        except ContractViolation as exc:
            raise ContractViolation(f"at the initial parameters, {exc}") from None
        with jax.enable_x64():
            step_arrays, n_steps = probe["sequence"].fit_arrays(model.module)
            probs_of = _recurrent_probs if _recurrent(model.module) else _step_probs
            checked = checkify.checkify(
                lambda p, a: probs_of(p, a, model.module, step_arrays.levels, batched=False),
                errors=checkify.index_checks | checkify.nan_checks)
            error, _ = jax.jit(checked)(model.vector(initial), step_arrays.arrays)
            if error.get() is not None:
                raise ContractViolation(f"the model's step_prob failed a check: {error.get()}")
        value, grad = StepObjective(model, step_arrays, n_steps).value_and_grad(initial)
        if not np.isfinite(value) or not np.all(np.isfinite(grad)):
            raise ContractViolation(f"at the initial parameters the log-likelihood or its gradient is not finite "
                                    f"(value {value}, gradient {grad.tolist()})")
        return model

    def check_model(self, path: Path, data: ModelData, family: Any, fitter: Any) -> str:
        """Validate, then fit on the trials of up to ``SELF_CHECK_GROUPS`` visible groups (a short
        fit, as think-aloud's self-check). Returns a report; raises ``ModelFailure``."""
        model = self.validate(path, data, family)
        groups = sorted(set(np.asarray(data.groups).tolist()))[:SELF_CHECK_GROUPS]
        keep = np.isin(np.asarray(data.groups), groups)
        sub = ModelData(data.context["sequence"].restrict(groups), np.asarray(data.y)[keep],
                        np.asarray(data.groups)[keep])
        started = time.perf_counter()
        fit = fitter.fit(model, sub, seed=0)
        took = time.perf_counter() - started
        if not np.isfinite(fit.train_loglik):
            raise ModelFailure("the fit is not trusted: the in-sample log-likelihood is not finite")
        if not fit.converged:
            raise ModelFailure(f"the fit is not trusted: {fit.note}")
        lines = [f"check-model passed: {Path(path).name}",
                 f"a fit to the {len(sub)} steps of {len(groups)} of the visible groups took {took:.1f} s "
                 f"(the harness fits all {len(data)}); in-sample log-likelihood {fit.train_loglik:.3f}",
                 "parameters:"]
        for name, value in fit.params.items():
            low, high = model.all_param_bounds[name]
            at_bound = " (AT BOUND)" if np.isclose(value, low) or np.isclose(value, high) else ""
            lines.append(f"  {name} = {value:.4g}  in [{low:g}, {high:g}]{at_bound}")
        return "\n".join(lines)
