"""The ``predictive`` contract: the agent writes a prediction, the harness owns the likelihood.

A model file defines

- a module docstring stating the hypothesis (recorded in the ledger and shown
  to later agents);
- ``PARAMS``: a dict literal mapping each free parameter's name (an
  identifier) to finite ``(low, high)`` bounds (it may be empty). The
  harness reads the names from the file without running it
  (``declared_params``), and a fit must report exactly those names;
- ``predict(params, context)``: the response family's prediction for every
  trial in ``context`` (for ``bernoulli``, P(y = 1) per trial), where
  ``params`` maps each name in ``PARAMS`` to a float.

``validate`` executes the file and calls ``predict`` at the bounds' midpoint
and at random draws within them; every prediction must pass the family's
``check_prediction``. Errors raised by the model's own code propagate with
the model file in their traceback, which is how the harness attributes them
to the model (``auto_psych_harness.attribution``). Loading and fitting run in
the model worker (``worker.py``), never in the harness process.
"""

from __future__ import annotations

from string import Template
import ast
import hashlib
import math
import sys
import types
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import ContractViolation, ModelFailure
from auto_psych_harness.families import nuisance

N_RANDOM_DRAWS = 3


@dataclass
class PredictiveModel:
    """A loaded ``predictive`` model file."""

    path: Path
    hypothesis: str
    param_bounds: dict[str, tuple[float, float]]
    module: types.ModuleType
    family: Any

    @property
    def all_param_bounds(self) -> dict[str, tuple[float, float]]:
        """Model parameter bounds combined with the response family's nuisance parameter bounds."""
        return {**self.param_bounds, **getattr(self.family, "nuisance_param_bounds", {})}

    def model_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Only the model's own declared ``PARAMS`` (excluding family nuisance parameters)."""
        return {k: params[k] for k in self.param_bounds}

    def predict_raw(self, params: Mapping[str, Any], context: Any) -> Any:
        """Unchecked prediction from ``module.predict``; preserves JAX tracers for autodiff."""
        return self.module.predict(self.model_params(params), context)

    def predict(self, params: Mapping[str, float], context: Any, n: int) -> np.ndarray:
        """The checked prediction for ``n`` trials: a flat float array (see ``families.py``)."""
        sizes = self.family.prediction_sizes(context, n)
        return self.family.check_prediction(self.predict_raw(params, context), sizes)

    def pointwise_loglik(self, params: Mapping[str, float], data: ModelData) -> np.ndarray:
        sizes = self.family.prediction_sizes(data.context, len(data))
        return self.family.log_prob(data.y, self.predict(params, data.context, len(data)), sizes,
                                    nuisance(self.family, params))

    def pointwise_loglik_jax(self, params: Mapping[str, Any], data: ModelData) -> Any:
        """Pointwise log-likelihood without NumPy conversion, for JAX autodiff and NumPyro."""
        sizes = self.family.prediction_sizes(data.context, len(data))
        raw = self.predict_raw(params, data.context)
        return self.family.log_prob(data.y, raw, sizes, nuisance(self.family, params))

    def sample(self, params: Mapping[str, float], context: Any, n: int, rng: np.random.Generator) -> np.ndarray:
        """Responses drawn from the model for ``n`` trials."""
        pred = self.predict(params, context, n)
        sizes = self.family.prediction_sizes(context, n)
        if getattr(self.family, "nuisance_params", ()):
            return self.family.sample(pred, sizes, rng, nuisance(self.family, params))
        return self.family.sample(pred, sizes, rng)


def load_module(path: Path) -> tuple[types.ModuleType, str]:
    """Execute a model file as a fresh module; return it and its docstring.
    A file that is not UTF-8 text or does not parse is a
    ``ContractViolation``; errors while executing it propagate (their
    traceback passes through the file)."""
    path = Path(path).resolve()
    try:
        source = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ContractViolation(f"{path.name} is not UTF-8 text: {exc}") from None
    try:
        code = compile(source, str(path), "exec")
        docstring = ast.get_docstring(ast.parse(source)) or ""
    except SyntaxError as exc:
        raise ContractViolation(f"SyntaxError in {path.name}, line {exc.lineno}: {exc.msg}") from None
    name = f"apharness_model_{hashlib.sha256(str(path).encode() + source.encode()).hexdigest()[:16]}"
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(code, module.__dict__)
    return module, docstring


PARAMS_LITERAL = ('PARAMS must be a dict literal whose keys are parameter names (identifiers), '
                  'e.g. PARAMS = {"beta": (0.0, 10.0)}')


def declared_params(tree: ast.Module, filename: str) -> tuple[str, ...]:
    """The parameter names a model file declares: the keys of its last
    top-level ``PARAMS = {...}`` dict literal. Read from the syntax tree, so
    the harness learns them without running model code."""
    value = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PARAMS" for t in node.targets):
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "PARAMS":
            value = node.value
    if value is None:
        raise ContractViolation(f"{filename} must define PARAMS; {PARAMS_LITERAL}")
    if not isinstance(value, ast.Dict) or not all(
            isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value.isidentifier() for k in value.keys):
        raise ContractViolation(f"in {filename}, {PARAMS_LITERAL}")
    return tuple(k.value for k in value.keys)


def _bounds(module: types.ModuleType, filename: str) -> dict[str, tuple[float, float]]:
    params = getattr(module, "PARAMS", None)
    if not isinstance(params, Mapping):
        raise ContractViolation(
            f"{filename} must define PARAMS, a dict mapping each parameter name to (low, high) bounds"
        )
    bounds = {}
    for name, value in params.items():
        try:
            low, high = (float(v) for v in value)
        except (TypeError, ValueError, OverflowError):
            raise ContractViolation(f"PARAMS[{name!r}] must be a (low, high) pair of numbers; got {value!r}") from None
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ContractViolation(f"PARAMS[{name!r}] bounds must be finite; got {value!r}")
        if not low < high:
            raise ContractViolation(f"PARAMS[{name!r}] bounds must satisfy low < high; got {value!r}")
        bounds[str(name)] = (low, high)
    return bounds


class PredictiveContract:
    """See the module docstring."""

    name = "predictive"
    model_filename = "model.py"
    fitters = ("mle", "jax_mle", "numpyro_nuts")

    @staticmethod
    def declared_params(tree: ast.Module, filename: str) -> tuple[str, ...]:
        return declared_params(tree, filename)

    def prompt_fragment(self, family: Any) -> str:
        """``predictive.md``, with the family's ``prediction_description``
        saying what a prediction is."""
        text = files("auto_psych_harness.contracts").joinpath("predictive.md").read_text(encoding="utf-8")
        return Template(text).substitute(prediction=family.prediction_description)

    def validate(self, path: Path, data: ModelData, family: Any) -> PredictiveModel:
        path = Path(path).resolve()
        module, docstring = load_module(path)
        if not docstring.strip():
            raise ContractViolation(f"{path.name} must start with a docstring stating the hypothesis")
        declared = self.declared_params(ast.parse(path.read_bytes()), path.name)
        bounds = _bounds(module, path.name)
        if list(bounds) != list(declared):
            raise ContractViolation(f"PARAMS must not change after its dict literal: the file declares "
                                    f"{list(declared)}, but PARAMS holds {list(bounds)} when it runs")
        collision = sorted(set(bounds) & set(getattr(family, "nuisance_params", ())))
        if collision:
            raise ContractViolation(
                f"PARAMS cannot declare family nuisance parameter(s) {', '.join(collision)}; "
                f"the {family.name!r} family fits them automatically"
            )
        if not callable(getattr(module, "predict", None)):
            raise ContractViolation(f"{path.name} must define predict(params, context)")
        model = PredictiveModel(path, docstring.strip(), bounds, module, family)
        rng = np.random.default_rng(0)
        draws = [{k: (lo + hi) / 2 for k, (lo, hi) in bounds.items()}]
        draws += [{k: rng.uniform(lo, hi) for k, (lo, hi) in bounds.items()} for _ in range(N_RANDOM_DRAWS)]
        for params in draws:
            try:
                model.predict(params, data.context, len(data))
            except ContractViolation as exc:
                raise ContractViolation(f"at params {params}: {exc}") from None
        return model

    def check_model(self, path: Path, data: ModelData, family: Any, fitter: Any) -> str:
        """Validate, then fit on ``data`` (the visible split). Returns a short
        report; raises ``ModelFailure`` if the model fails. Runs in the
        agent's own process, which holds visible data only."""
        model = self.validate(path, data, family)
        fit = fitter.fit(model, data, seed=0)
        if not np.isfinite(fit.train_loglik):
            raise ModelFailure("the fit is not trusted: the in-sample log-likelihood is not finite at any start")
        if not fit.converged:
            raise ModelFailure(f"the fit is not trusted: {fit.note}")
        lines = [
            f"check-model passed: {Path(path).name}",
            f"in-sample log-likelihood: {fit.train_loglik:.3f} over {len(data)} trials",
            "parameters:",
        ]
        for name, value in fit.params.items():
            low, high = model.all_param_bounds[name]
            at_bound = " (AT BOUND)" if np.isclose(value, low) or np.isclose(value, high) else ""
            lines.append(f"  {name} = {value:.4g}  in [{low:g}, {high:g}]{at_bound}")
        return "\n".join(lines)
