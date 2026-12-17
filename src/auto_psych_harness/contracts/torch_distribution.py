"""The ``torch_distribution`` contract: models return an allowlisted PyTorch distribution.

A model file defines

- a module docstring stating the hypothesis;
- ``PARAMS``: a dict literal mapping each free parameter's name (an identifier)
  to finite ``(low, high)`` bounds (it may be empty);
- ``predict(params, context) -> torch.distributions.Distribution``: receives
  ``params`` mapping each name in ``PARAMS`` to a scalar ``float64`` PyTorch
  tensor and returns an allowlisted ``torch.distributions.Distribution`` with
  ``batch_shape == (n,)`` (and ``event_shape`` matching ``family.event_shape``
  when configured).

Security & wire protocol:
- Only exact allowlisted ``torch.distributions`` classes are accepted
  (``type(dist) is cls``, never ``isinstance``), so custom subclasses cannot
  forge ``.log_prob()``: ``Normal``, ``Categorical``, ``Poisson``,
  ``NegativeBinomial``, ``Independent`` and ``MixtureSameFamily`` (with a
  ``Categorical`` mixture). Any other class fails closed.
- Distributions cross the worker/harness boundary as a compact JSON schema tree
  (depth <= ``MAX_DIST_DEPTH``) plus one contiguous little-endian ``float64``
  binary buffer—never pickled and never executing model code in the harness.
- The harness reconstructs genuine ``torch.distributions`` objects with
  ``validate_args=True``, enforces ``min_scale`` recursively on continuous
  distributions, and evaluates ``dist.log_prob(y)`` itself.
- A reply's size is capped: its ``float64`` values by ``dist_binary_cap``, its
  broadcast elements by ``max_dist_elements``. ``SizeCapExceeded`` states the
  model's size and the cap, per trial and in all.

Core imports stay free of PyTorch via lazy ``_require_torch(...)`` calls.
"""

from __future__ import annotations

import ast
import math
import types
from dataclasses import dataclass
from importlib.resources import files
from string import Template
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import logsumexp

from auto_psych_harness.contracts.predictive import (
    N_RANDOM_DRAWS,
    _bounds,
    declared_params,
    load_module,
)
from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import ContractViolation, ModelFailure, TaskError

MAX_DIST_DEPTH = 8
MAX_TENSOR_NDIM = 8
# Default for the contract's ``max_dist_elements`` option: the most elements the
# broadcast parameters of one call's distributions may span (2**22 float64
# values, 32 MiB; log_prob's temporaries are a few times that), checked from the
# wire shapes before any distribution is built, so a small payload cannot
# inflate in the harness. Phase 2 caps all its steps together.
MAX_DIST_ELEMENTS = 2**22
DIST_BINARY_MIN_CAP = 64 * 2**20      # 64 MiB minimum binary distribution buffer cap
DIST_BINARY_MAX_CAP = 512 * 2**20     # 512 MiB hard ceiling on binary distribution buffers
_MAX_WIRE_DIM = 2**31 - 1
_MIN_SCALE_REL_TOL = 1e-12

# Parameter lists for fixed-parameter leaf distributions. The allowlist is
# deliberately short: every continuous class needs a density bound under
# ``min_scale``, and Gamma, Beta, Dirichlet and LogNormal (removed, with the
# other unused classes) have unbounded density however their scale is bounded.
# Add a class back only when a task needs it and it has a density bound.
_CONTINUOUS_LEAF_PARAMS: dict[str, tuple[str, ...]] = {
    "Normal": ("loc", "scale"),
}

_DISCRETE_LEAF_NAMES = frozenset({
    "Categorical",
    "Poisson",
    "NegativeBinomial",
})

_PROBS_OR_LOGITS_NAMES = frozenset({
    "Categorical",
    "NegativeBinomial",
})

ALL_ALLOWLISTED_NAMES = (
    tuple(sorted(_CONTINUOUS_LEAF_PARAMS))
    + tuple(sorted(_DISCRETE_LEAF_NAMES))
    + ("Independent", "MixtureSameFamily")
)


class SizeCapExceeded(ContractViolation):
    """Distributions over the run's size cap: the worker's byte cap on their
    parameter values (``dist_binary_cap``) or the contract's
    ``max_dist_elements``. The message (``_over_size_cap``) states both sizes,
    per trial and in all."""


def dist_binary_cap(n_draws: int, n_trials: int) -> int:
    """Byte cap on one reply's serialized ``float64`` parameter buffer:
    4,096 values per trial and draw, but at least ``DIST_BINARY_MIN_CAP`` and at
    most ``DIST_BINARY_MAX_CAP``."""
    return min(DIST_BINARY_MAX_CAP, max(DIST_BINARY_MIN_CAP, 8 * n_draws * max(n_trials, 1) * 4096))


def budget_per_trial(n_trials: int, n_draws: int, max_elements: int) -> tuple[int, int]:
    """``(float64 parameter values, broadcast elements)`` one trial's
    distribution may use, per draw, in a reply over ``n_trials`` trials: the
    byte cap and ``max_elements`` spread evenly over the trials and draws."""
    per = n_draws * max(n_trials, 1)
    return dist_binary_cap(n_draws, n_trials) // (8 * per), max_elements // per


def per_trial_unit(n_draws: int) -> str:
    """How a per-trial budget is counted: per trial, or per trial and draw."""
    return "per trial" if n_draws == 1 else "per trial and draw"


def _over_size_cap(verb: str, noun: str, size: int, cap: int, *, n_trials: int, n_draws: int) -> str:
    """The reason for a reply over a size cap: the model's ``size`` (counting
    ``noun``) against ``cap``, per trial and in all."""
    per = n_draws * max(n_trials, 1)
    unit = per_trial_unit(n_draws)
    over = f"{n_trials:,} trials" + ("" if n_draws == 1 else f" x {n_draws} draws")
    return (f"its distributions exceed the run's size cap: they {verb} {size:,} {noun} "
            f"({size / per:,.0f} {unit}, over {over}), but the cap is {cap:,} ({cap // per:,} {unit}). "
            f"Use fewer mixture components or dimensions per trial.")



def check_value_cap(n_values: int, *, n_trials: int, n_draws: int) -> None:
    """``SizeCapExceeded`` if ``n_values`` float64 parameter values (one reply
    of ``n_draws`` draws over ``n_trials`` trials) exceed ``dist_binary_cap``."""
    cap = dist_binary_cap(n_draws, n_trials) // 8
    if n_values > cap:
        raise SizeCapExceeded(_over_size_cap("hold", "float64 parameter values", n_values, cap,
                                             n_trials=n_trials, n_draws=n_draws))


def _require_torch(who: str) -> Any:
    try:
        import torch
    except ImportError:
        raise ImportError(
            f"{who} requires the optional 'torch' extra (torch>=2.2); "
            f"install with `uv sync --extra torch` or `pip install 'auto-psych-harness[torch]'`"
        ) from None
    return torch


def _allowlisted_classes(torch: Any) -> tuple[dict[type, str], dict[str, type]]:
    D = torch.distributions
    name_to_cls: dict[str, type] = {name: getattr(D, name) for name in ALL_ALLOWLISTED_NAMES}
    cls_to_name: dict[type, str] = {cls: name for name, cls in name_to_cls.items()}
    return cls_to_name, name_to_cls


def _validate_min_scale_arg(value: Any) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"min_scale must be a positive finite float; got {value!r}")
    return float(value)


def _validate_max_dist_elements_arg(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"max_dist_elements must be a positive integer; got {value!r}")
    return value


def resolve_min_scale(contract_min_scale: float | None, family_min_scale: float | None) -> float | None:
    """Effective ``min_scale``: the stricter (larger) of contract and family bounds."""
    if contract_min_scale is not None and family_min_scale is not None:
        return max(contract_min_scale, family_min_scale)
    return contract_min_scale if contract_min_scale is not None else family_min_scale


def _stack_y(family: Any, y: Any) -> np.ndarray:
    if hasattr(family, "stack_responses"):
        return family.stack_responses(y)
    return np.ascontiguousarray(np.asarray(y, dtype=np.float64), dtype=np.float64)


def _leaf_tensors_from_dist(name: str, dist: Any) -> dict[str, Any]:
    """Extract parameter tensors from an exact allowlisted leaf distribution."""
    if name in _CONTINUOUS_LEAF_PARAMS:
        return {field: getattr(dist, field) for field in _CONTINUOUS_LEAF_PARAMS[name]}
    if name == "Poisson":
        return {"rate": dist.rate}
    if name in _PROBS_OR_LOGITS_NAMES:
        use_logits = "logits" in dist.__dict__
        param_key = "logits" if use_logits else "probs"
        tensors: dict[str, Any] = {}
        if name == "NegativeBinomial":
            tensors["total_count"] = dist.total_count
        tensors[param_key] = getattr(dist, param_key)
        return tensors
    raise ContractViolation(f"unsupported distribution class {name!r}")


def _check_min_scale_recursive(dist: Any, min_scale: float, cls_to_name: Mapping[type, str]) -> None:
    name = cls_to_name.get(type(dist))
    if name is None:
        raise ContractViolation(f"distribution type {type(dist).__name__!r} is not on the exact-class allowlist")
    tol = min_scale * (1.0 - _MIN_SCALE_REL_TOL)
    if name == "Independent":
        _check_min_scale_recursive(dist.base_dist, min_scale, cls_to_name)
        return
    if name == "MixtureSameFamily":
        _check_min_scale_recursive(dist.component_distribution, min_scale, cls_to_name)
        return
    if name in _DISCRETE_LEAF_NAMES:
        return
    if name == "Normal":
        scale = dist.scale
        if scale.numel() > 0:
            worst = float(scale.detach().min().cpu().item())
            if not math.isfinite(worst) or worst < tol:
                raise ContractViolation(
                    f"{name} violates min_scale ({min_scale:g}): minimum scale {worst:.4g}"
                )
        return
    raise ContractViolation(f"cannot enforce min_scale on unsupported continuous distribution {name!r}")


def _check_dist_tree(
    dist: Any,
    *,
    torch: Any,
    cls_to_name: Mapping[type, str],
    depth: int,
    max_depth: int,
) -> bool:
    """Validate exact-class allowlist, depth, and finite parameter tensors; return ``is_discrete``."""
    if depth > max_depth:
        raise ContractViolation(f"distribution nesting depth exceeds maximum of {max_depth}")
    name = cls_to_name.get(type(dist))
    if name is None:
        raise ContractViolation(
            f"distribution type {type(dist).__name__!r} is not on the exact-class allowlist "
            f"(custom subclasses are forbidden)"
        )
    if name == "Independent":
        reinterp = dist.reinterpreted_batch_ndims
        if isinstance(reinterp, bool) or not isinstance(reinterp, int) or reinterp < 0:
            raise ContractViolation(f"Independent.reinterpreted_batch_ndims must be a non-negative int; got {reinterp!r}")
        return _check_dist_tree(
            dist.base_dist, torch=torch, cls_to_name=cls_to_name, depth=depth + 1, max_depth=max_depth
        )
    if name == "MixtureSameFamily":
        mix_name = cls_to_name.get(type(dist.mixture_distribution))
        if mix_name != "Categorical":
            raise ContractViolation(
                f"MixtureSameFamily requires exact torch.distributions.Categorical mixture_distribution; "
                f"got {type(dist.mixture_distribution).__name__!r}"
            )
        _check_dist_tree(
            dist.mixture_distribution, torch=torch, cls_to_name=cls_to_name, depth=depth + 1, max_depth=max_depth
        )
        return _check_dist_tree(
            dist.component_distribution, torch=torch, cls_to_name=cls_to_name, depth=depth + 1, max_depth=max_depth
        )
    tensors = _leaf_tensors_from_dist(name, dist)
    for field, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise ContractViolation(f"{name}.{field} must be a torch.Tensor; got {type(tensor).__name__}")
        if not bool(torch.all(torch.isfinite(tensor.detach()))):
            raise ContractViolation(f"{name}.{field} contains non-finite values")
    return name in _DISCRETE_LEAF_NAMES


def validate_distribution(
    dist: Any,
    *,
    expected_batch: int,
    expected_event_shape: tuple[int, ...] | None,
    min_scale: float | None,
    expected_is_discrete: bool | None = None,
    max_depth: int = MAX_DIST_DEPTH,
) -> bool:
    """Validate an allowlisted ``torch.distributions.Distribution`` in-process; return ``is_discrete``."""
    torch = _require_torch("torch_distribution")
    cls_to_name, _ = _allowlisted_classes(torch)
    is_discrete = _check_dist_tree(dist, torch=torch, cls_to_name=cls_to_name, depth=0, max_depth=max_depth)
    if expected_is_discrete is not None and is_discrete != expected_is_discrete:
        want = "discrete" if expected_is_discrete else "continuous"
        got = "discrete" if is_discrete else "continuous"
        raise ContractViolation(f"expected a {want} distribution for this family; got {got} ({describe_distribution(dist)})")
    if tuple(dist.batch_shape) != (expected_batch,):
        raise ContractViolation(
            f"expected distribution batch_shape ({expected_batch},); got {tuple(dist.batch_shape)}"
        )
    if expected_event_shape is not None and tuple(dist.event_shape) != tuple(expected_event_shape):
        raise ContractViolation(
            f"expected distribution event_shape {tuple(expected_event_shape)}; got {tuple(dist.event_shape)}"
        )
    if min_scale is not None:
        try:
            _check_min_scale_recursive(dist, min_scale, cls_to_name)
        except ContractViolation:
            raise
        except (ValueError, RuntimeError, OverflowError, TypeError) as exc:
            raise ContractViolation(f"could not verify min_scale on {describe_distribution(dist)}: {exc}") from None
    return is_discrete


def describe_distribution(dist: Any) -> str:
    """Short human-readable description of a distribution tree (for ``check-model``)."""
    name = type(dist).__name__
    if name == "Independent":
        return f"Independent({describe_distribution(dist.base_dist)}, {dist.reinterpreted_batch_ndims})"
    if name == "MixtureSameFamily":
        return (
            f"MixtureSameFamily({describe_distribution(dist.mixture_distribution)}, "
            f"{describe_distribution(dist.component_distribution)})"
        )
    return name


# -- Wire protocol: serialize / deserialize --------------------------------


def _serialize_one(
    dist: Any,
    *,
    torch: Any,
    cls_to_name: Mapping[type, str],
    chunks: list[np.ndarray],
    cursor: list[int],
    depth: int,
    max_depth: int,
) -> dict[str, Any]:
    if depth > max_depth:
        raise ContractViolation(f"distribution nesting depth exceeds maximum of {max_depth}")
    name = cls_to_name.get(type(dist))
    if name is None:
        raise ContractViolation(
            f"distribution type {type(dist).__name__!r} is not on the exact-class allowlist "
            f"(custom subclasses are forbidden)"
        )
    if name == "Independent":
        reinterp = dist.reinterpreted_batch_ndims
        if isinstance(reinterp, bool) or not isinstance(reinterp, int) or reinterp < 0:
            raise ContractViolation(f"Independent.reinterpreted_batch_ndims must be a non-negative int; got {reinterp!r}")
        return {
            "type": "Independent",
            "base_distribution": _serialize_one(
                dist.base_dist,
                torch=torch,
                cls_to_name=cls_to_name,
                chunks=chunks,
                cursor=cursor,
                depth=depth + 1,
                max_depth=max_depth,
            ),
            "reinterpreted_batch_ndims": reinterp,
        }
    if name == "MixtureSameFamily":
        if cls_to_name.get(type(dist.mixture_distribution)) != "Categorical":
            raise ContractViolation(
                f"MixtureSameFamily requires exact torch.distributions.Categorical mixture_distribution; "
                f"got {type(dist.mixture_distribution).__name__!r}"
            )
        return {
            "type": "MixtureSameFamily",
            "mixture_distribution": _serialize_one(
                dist.mixture_distribution,
                torch=torch,
                cls_to_name=cls_to_name,
                chunks=chunks,
                cursor=cursor,
                depth=depth + 1,
                max_depth=max_depth,
            ),
            "component_distribution": _serialize_one(
                dist.component_distribution,
                torch=torch,
                cls_to_name=cls_to_name,
                chunks=chunks,
                cursor=cursor,
                depth=depth + 1,
                max_depth=max_depth,
            ),
        }

    tensors = _leaf_tensors_from_dist(name, dist)
    refs: dict[str, dict[str, Any]] = {}
    for field, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise ContractViolation(f"{name}.{field} must be a torch.Tensor")
        arr = np.ascontiguousarray(
            tensor.detach().to(dtype=torch.float64, device="cpu").numpy(),
            dtype="<f8",
        )
        if arr.ndim > MAX_TENSOR_NDIM:
            raise ContractViolation(f"{name}.{field} tensor rank {arr.ndim} exceeds maximum of {MAX_TENSOR_NDIM}")
        if not bool(np.all(np.isfinite(arr))):
            raise ContractViolation(f"{name}.{field} contains non-finite values")
        length = int(arr.size)
        offset = cursor[0]
        cursor[0] = offset + length
        chunks.append(arr.ravel())
        refs[field] = {"shape": list(arr.shape), "offset": offset, "length": length}
    return {"type": name, "tensors": refs}


def serialize_distributions(
    dists: Sequence[Any],
    *,
    max_depth: int = MAX_DIST_DEPTH,
) -> tuple[list[dict[str, Any]], bytes]:
    """Serialize one or more allowlisted distributions into JSON specs plus one
    contiguous little-endian ``float64`` binary buffer (zero pickle)."""
    torch = _require_torch("torch_distribution")
    cls_to_name, _ = _allowlisted_classes(torch)
    chunks: list[np.ndarray] = []
    cursor = [0]
    specs = [
        _serialize_one(d, torch=torch, cls_to_name=cls_to_name, chunks=chunks, cursor=cursor, depth=0, max_depth=max_depth)
        for d in dists
    ]
    raw = np.concatenate(chunks).astype("<f8", copy=False).tobytes() if chunks else b""
    return specs, raw


def serialize_distribution(dist: Any, *, max_depth: int = MAX_DIST_DEPTH) -> tuple[dict[str, Any], bytes]:
    """Serialize a single allowlisted distribution into ``(spec, raw_bytes)``."""
    specs, raw = serialize_distributions([dist], max_depth=max_depth)
    return specs[0], raw


def _count_spec_floats(spec: Any, *, depth: int, max_depth: int, cursor: list[int]) -> None:
    """Validate a JSON distribution spec's structure and sequential offsets without importing torch."""
    if depth > max_depth:
        raise ContractViolation(f"distribution nesting depth exceeds maximum of {max_depth}")
    if not isinstance(spec, dict):
        raise ContractViolation("distribution spec must be a JSON object")
    dist_type = spec.get("type")
    if not isinstance(dist_type, str) or dist_type not in ALL_ALLOWLISTED_NAMES:
        raise ContractViolation(f"distribution type {dist_type!r} is not on the allowlist")
    if dist_type == "Independent":
        if set(spec) != {"type", "base_distribution", "reinterpreted_batch_ndims"}:
            raise ContractViolation("Independent spec has unexpected keys")
        reinterp = spec["reinterpreted_batch_ndims"]
        if isinstance(reinterp, bool) or not isinstance(reinterp, int) or reinterp < 0:
            raise ContractViolation("Independent.reinterpreted_batch_ndims must be a non-negative integer")
        _count_spec_floats(spec["base_distribution"], depth=depth + 1, max_depth=max_depth, cursor=cursor)
        return
    if dist_type == "MixtureSameFamily":
        if set(spec) != {"type", "mixture_distribution", "component_distribution"}:
            raise ContractViolation("MixtureSameFamily spec has unexpected keys")
        mix = spec["mixture_distribution"]
        if not isinstance(mix, dict) or mix.get("type") != "Categorical":
            raise ContractViolation("MixtureSameFamily.mixture_distribution must be a Categorical spec")
        _count_spec_floats(mix, depth=depth + 1, max_depth=max_depth, cursor=cursor)
        _count_spec_floats(spec["component_distribution"], depth=depth + 1, max_depth=max_depth, cursor=cursor)
        return

    if set(spec) != {"type", "tensors"} or not isinstance(spec["tensors"], dict):
        raise ContractViolation(f"{dist_type} spec must have exact keys {{'type', 'tensors'}}")
    tensors = spec["tensors"]
    expected_keys = _expected_tensor_keys(dist_type, set(tensors))
    if set(tensors) != expected_keys:
        raise ContractViolation(f"{dist_type} spec tensor keys {sorted(tensors)} do not match expected {sorted(expected_keys)}")
    for field in _ordered_tensor_keys(dist_type, tensors):
        ref = tensors[field]
        if not isinstance(ref, dict) or set(ref) != {"shape", "offset", "length"}:
            raise ContractViolation(f"{dist_type}.{field} tensor ref must have exact keys shape, offset, length")
        shape = ref["shape"]
        offset = ref["offset"]
        length = ref["length"]
        if not isinstance(shape, list):
            raise ContractViolation(f"{dist_type}.{field} has invalid shape {shape!r}")
        if len(shape) > MAX_TENSOR_NDIM:
            raise ContractViolation(
                f"{dist_type}.{field} tensor rank {len(shape)} exceeds maximum of {MAX_TENSOR_NDIM}"
            )
        if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 or d > _MAX_WIRE_DIM for d in shape):
            raise ContractViolation(f"{dist_type}.{field} has invalid shape {shape!r}")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0 or offset > _MAX_WIRE_DIM:
            raise ContractViolation(f"{dist_type}.{field} has invalid offset {offset!r}")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0 or length > _MAX_WIRE_DIM:
            raise ContractViolation(f"{dist_type}.{field} has invalid length {length!r}")
        prod = 1
        for d in shape:
            prod *= d
            if prod > _MAX_WIRE_DIM:
                raise ContractViolation(f"{dist_type}.{field} shape product overflows wire limit")
        if prod != length:
            raise ContractViolation(f"{dist_type}.{field} length {length} does not match shape {shape}")
        if offset != cursor[0]:
            raise ContractViolation(f"{dist_type}.{field} offset {offset} does not match expected {cursor[0]}")
        cursor[0] = offset + length


def _expected_tensor_keys(dist_type: str, actual: set[str]) -> set[str]:
    if dist_type in _CONTINUOUS_LEAF_PARAMS:
        return set(_CONTINUOUS_LEAF_PARAMS[dist_type])
    if dist_type == "Poisson":
        return {"rate"}
    if dist_type in _PROBS_OR_LOGITS_NAMES:
        base = {"total_count"} if dist_type == "NegativeBinomial" else set()
        if "logits" in actual and "probs" not in actual:
            return base | {"logits"}
        if "probs" in actual and "logits" not in actual:
            return base | {"probs"}
        raise ContractViolation(f"{dist_type} spec must specify exactly one of 'probs' or 'logits'")
    raise ContractViolation(f"unsupported distribution type {dist_type!r}")


def _ordered_tensor_keys(dist_type: str, tensors: Mapping[str, Any]) -> tuple[str, ...]:
    if dist_type in _CONTINUOUS_LEAF_PARAMS:
        return _CONTINUOUS_LEAF_PARAMS[dist_type]
    if dist_type == "Poisson":
        return ("rate",)
    if dist_type == "NegativeBinomial":
        return ("total_count", "logits" if "logits" in tensors else "probs")
    return ("logits" if "logits" in tensors else "probs",)


def validate_specs_and_float_count(specs: Any, *, n_draws: int, max_depth: int = MAX_DIST_DEPTH) -> int:
    """Validate a list of ``n_draws`` wire specs without importing PyTorch and
    return the exact total number of ``float64`` values expected in the binary
    buffer."""
    if not isinstance(specs, list) or len(specs) != n_draws:
        raise ContractViolation(f"expected a list of {n_draws} distribution spec(s)")
    cursor = [0]
    for spec in specs:
        _count_spec_floats(spec, depth=0, max_depth=max_depth, cursor=cursor)
    return cursor[0]


def _broadcast(dist_type: str, *shapes: tuple[int, ...]) -> tuple[int, ...]:
    try:
        return tuple(np.broadcast_shapes(*shapes))
    except ValueError:
        raise ContractViolation(f"{dist_type} parameter shapes {list(shapes)} do not broadcast") from None


def _spec_shapes(spec: Mapping[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """``(batch_shape, event_shape, elements)`` of a structurally valid spec,
    computed from its tensor shapes alone, as PyTorch would broadcast them.
    ``elements`` bounds the size of the broadcast tensors that constructing
    the distribution and evaluating ``log_prob`` materialize."""
    dist_type = spec["type"]
    if dist_type == "Independent":
        batch, event, elements = _spec_shapes(spec["base_distribution"])
        k = spec["reinterpreted_batch_ndims"]
        if k > len(batch):
            raise ContractViolation(
                f"Independent.reinterpreted_batch_ndims {k} exceeds the base batch rank {len(batch)}"
            )
        return batch[: len(batch) - k], batch[len(batch) - k :] + event, elements
    if dist_type == "MixtureSameFamily":
        mix_batch, _, mix_elements = _spec_shapes(spec["mixture_distribution"])
        comp_batch, event, comp_elements = _spec_shapes(spec["component_distribution"])
        (mix_ref,) = spec["mixture_distribution"]["tensors"].values()
        k = mix_ref["shape"][-1]
        if not comp_batch or comp_batch[-1] != k:
            raise ContractViolation(
                f"MixtureSameFamily has {k} mixture components but component batch_shape {comp_batch}"
            )
        batch = comp_batch[:-1]
        if _broadcast(dist_type, mix_batch, batch) != batch:
            raise ContractViolation(
                f"MixtureSameFamily mixture batch_shape {mix_batch} does not match component batch_shape {batch}"
            )
        return batch, event, mix_elements + comp_elements
    shapes = {field: tuple(ref["shape"]) for field, ref in spec["tensors"].items()}
    if dist_type == "Categorical":
        (shape,) = shapes.values()
        if not shape:
            raise ContractViolation("Categorical probs/logits need at least one dimension")
        return shape[:-1], (), math.prod(shape)
    batch = _broadcast(dist_type, *shapes.values())
    return batch, (), math.prod(batch)


def spec_elements(specs: Sequence[Mapping[str, Any]]) -> int:
    """The broadcast size of specs that ``deserialize_distributions`` accepted."""
    return sum(_spec_shapes(spec)[2] for spec in specs)


def _reconstruct_one(
    spec: Mapping[str, Any],
    buf: np.ndarray,
    *,
    torch: Any,
    name_to_cls: Mapping[str, type],
) -> tuple[Any, bool]:
    dist_type = spec["type"]
    if dist_type == "Independent":
        base, is_disc = _reconstruct_one(spec["base_distribution"], buf, torch=torch, name_to_cls=name_to_cls)
        try:
            dist = name_to_cls["Independent"](base, spec["reinterpreted_batch_ndims"], validate_args=True)
        except (ValueError, RuntimeError) as exc:
            raise ContractViolation(f"invalid Independent distribution: {exc}") from None
        return dist, is_disc
    if dist_type == "MixtureSameFamily":
        mix, _ = _reconstruct_one(spec["mixture_distribution"], buf, torch=torch, name_to_cls=name_to_cls)
        comp, is_disc = _reconstruct_one(spec["component_distribution"], buf, torch=torch, name_to_cls=name_to_cls)
        try:
            dist = name_to_cls["MixtureSameFamily"](mix, comp, validate_args=True)
        except (ValueError, RuntimeError) as exc:
            raise ContractViolation(f"invalid MixtureSameFamily distribution: {exc}") from None
        return dist, is_disc

    kwargs: dict[str, Any] = {}
    for field, ref in spec["tensors"].items():
        offset = ref["offset"]
        length = ref["length"]
        shape = tuple(ref["shape"])
        try:
            arr = np.array(buf[offset : offset + length].reshape(shape), dtype=np.float64, copy=True)
            kwargs[field] = torch.from_numpy(arr)
        except (ValueError, RuntimeError, OverflowError, TypeError) as exc:
            raise ContractViolation(f"invalid tensor for {dist_type}.{field}: {exc}") from None
    cls = name_to_cls[dist_type]
    try:
        dist = cls(**kwargs, validate_args=True)
    except (ValueError, RuntimeError, OverflowError, TypeError) as exc:
        raise ContractViolation(f"invalid {dist_type} parameters: {exc}") from None
    return dist, (dist_type in _DISCRETE_LEAF_NAMES)


def deserialize_distributions(
    specs: Sequence[Mapping[str, Any]],
    raw_bytes: bytes,
    *,
    expected_batch: int,
    expected_event_shape: tuple[int, ...] | None,
    min_scale: float | None,
    expected_is_discrete: bool | None = None,
    max_depth: int = MAX_DIST_DEPTH,
    max_elements: int = MAX_DIST_ELEMENTS,
) -> tuple[list[Any], bool]:
    """Validate JSON wire specs and raw ``float64`` bytes, reconstruct genuine
    allowlisted ``torch.distributions.Distribution`` objects with
    ``validate_args=True``, enforce shapes, discreteness, and ``min_scale``,
    and return ``(dists, is_discrete)``.

    Every spec's batch and event shapes are computed from its tensor shapes
    and checked, and the broadcast size of all specs together is capped at
    ``max_elements`` (``SizeCapExceeded``, with the sizes per trial), before
    any distribution is constructed."""
    torch = _require_torch("torch_distribution")
    if not isinstance(specs, (list, tuple)) or len(specs) < 1:
        raise ContractViolation("expected at least one distribution spec")
    total_floats = validate_specs_and_float_count(list(specs), n_draws=len(specs), max_depth=max_depth)
    if len(raw_bytes) != 8 * total_floats:
        raise ContractViolation(
            f"distribution buffer has {len(raw_bytes)} bytes; expected {8 * total_floats} for {total_floats} float64 values"
        )
    buf = np.frombuffer(raw_bytes, dtype="<f8") if total_floats else np.zeros(0, dtype="<f8")
    if total_floats and not bool(np.all(np.isfinite(buf))):
        raise ContractViolation("distribution buffer contains non-finite values")
    elements = 0
    event_shape_seen: tuple[int, ...] | None = expected_event_shape
    for spec in specs:
        batch, event, spec_elements = _spec_shapes(spec)
        if batch != (expected_batch,):
            raise ContractViolation(f"expected distribution batch_shape ({expected_batch},); got {batch}")
        if event_shape_seen is None:
            event_shape_seen = event
        elif event != tuple(event_shape_seen):
            raise ContractViolation(f"expected distribution event_shape {tuple(event_shape_seen)}; got {event}")
        elements += spec_elements
    if elements > max_elements:
        raise SizeCapExceeded(_over_size_cap("span", "broadcast elements", elements, max_elements,
                                             n_trials=expected_batch, n_draws=len(specs)))
    cls_to_name, name_to_cls = _allowlisted_classes(torch)
    dists: list[Any] = []
    is_discrete_seen: bool | None = expected_is_discrete
    for spec in specs:
        dist, is_disc = _reconstruct_one(spec, buf, torch=torch, name_to_cls=name_to_cls)
        if tuple(dist.batch_shape) != (expected_batch,):
            raise ContractViolation(
                f"expected distribution batch_shape ({expected_batch},); got {tuple(dist.batch_shape)}"
            )
        actual_event = tuple(dist.event_shape)
        if event_shape_seen is None:
            event_shape_seen = actual_event
        elif actual_event != event_shape_seen:
            raise ContractViolation(
                f"expected distribution event_shape {event_shape_seen}; got {actual_event}"
            )
        if is_discrete_seen is None:
            is_discrete_seen = is_disc
        elif is_disc != is_discrete_seen:
            want = "discrete" if is_discrete_seen else "continuous"
            got = "discrete" if is_disc else "continuous"
            raise ContractViolation(f"expected a {want} distribution; got {got} ({describe_distribution(dist)})")
        if min_scale is not None:
            try:
                _check_min_scale_recursive(dist, min_scale, cls_to_name)
            except (ValueError, RuntimeError, OverflowError, TypeError) as exc:
                raise ContractViolation(f"min_scale check failed: {exc}") from None
        dists.append(dist)
    assert is_discrete_seen is not None
    return dists, is_discrete_seen


def deserialize_distribution(
    spec: Mapping[str, Any],
    raw_bytes: bytes,
    *,
    expected_batch: int,
    expected_event_shape: tuple[int, ...] | None,
    min_scale: float | None,
    expected_is_discrete: bool | None = None,
    max_depth: int = MAX_DIST_DEPTH,
    max_elements: int = MAX_DIST_ELEMENTS,
) -> tuple[Any, bool]:
    """Deserialize a single allowlisted distribution from ``(spec, raw_bytes)``,
    capped at ``max_elements`` broadcast elements."""
    dists, is_discrete = deserialize_distributions(
        [spec],
        raw_bytes,
        expected_batch=expected_batch,
        expected_event_shape=expected_event_shape,
        min_scale=min_scale,
        expected_is_discrete=expected_is_discrete,
        max_depth=max_depth,
        max_elements=max_elements,
    )
    return dists[0], is_discrete


def log_posterior_predictive_torch(dists: Sequence[Any], y: np.ndarray) -> np.ndarray:
    """Pointwise log posterior predictive ``log mean_s p(y | theta_s)`` for
    reconstructed PyTorch distributions (evaluated in the harness process)."""
    torch = _require_torch("torch_distribution")
    if not dists:
        raise ContractViolation("expected at least one distribution draw")
    y_tensor = torch.as_tensor(np.ascontiguousarray(y, dtype=np.float64), dtype=torch.float64)
    expected_batch = (len(y_tensor),)
    expected_event = tuple(y_tensor.shape[1:])
    terms: list[np.ndarray] = []
    with torch.no_grad():
        for dist in dists:
            if tuple(dist.batch_shape) != expected_batch:
                raise ContractViolation(
                    f"expected distribution batch_shape {expected_batch}; got {tuple(dist.batch_shape)}"
                )
            if tuple(dist.event_shape) != expected_event:
                raise ContractViolation(
                    f"expected distribution event_shape {expected_event}; got {tuple(dist.event_shape)}"
                )
            try:
                lp = dist.log_prob(y_tensor)
            except (ValueError, RuntimeError) as exc:
                raise ContractViolation(f"log_prob failed on responses: {exc}") from None
            lp_np = np.asarray(lp.detach().cpu().numpy(), dtype=np.float64)
            if lp_np.shape != expected_batch:
                raise ContractViolation(f"expected pointwise log_prob of shape {expected_batch}; got {lp_np.shape}")
            terms.append(lp_np)
    if len(terms) == 1:
        return terms[0]
    with np.errstate(divide="ignore"):
        return logsumexp(np.stack(terms), axis=0) - np.log(len(terms))


# -- Loaded model & contract -----------------------------------------------


@dataclass
class TorchDistributionModel:
    """A loaded ``torch_distribution`` model file."""

    path: Path
    hypothesis: str
    param_bounds: dict[str, tuple[float, float]]
    module: types.ModuleType
    family: Any
    min_scale: float | None = None
    is_discrete: bool | None = None  # the run's discreteness (``None``: not checked)

    @property
    def all_param_bounds(self) -> dict[str, tuple[float, float]]:
        return {**self.param_bounds, **getattr(self.family, "nuisance_param_bounds", {})}

    def model_params_torch(self, params: Mapping[str, Any]) -> dict[str, Any]:
        torch = _require_torch("torch_distribution")
        out: dict[str, Any] = {}
        for k in self.param_bounds:
            v = params[k]
            if isinstance(v, torch.Tensor):
                out[k] = v.to(dtype=torch.float64)
            else:
                out[k] = torch.tensor(float(v), dtype=torch.float64)
        return out

    def predict_dist(self, params: Mapping[str, Any], context: Any, n: int) -> Any:
        """Call ``module.predict`` and validate allowlist, shapes, and ``min_scale``."""
        try:
            dist = self.module.predict(self.model_params_torch(params), context)
        except ContractViolation:
            raise
        except (ValueError, RuntimeError) as exc:
            raise ContractViolation(f"predict failed: {exc}") from None
        validate_distribution(
            dist,
            expected_batch=n,
            expected_event_shape=getattr(self.family, "event_shape", None),
            min_scale=self.min_scale,
            expected_is_discrete=self.is_discrete,
        )
        return dist

    def predict(self, params: Mapping[str, float], context: Any, n: int) -> Any:
        """Evaluate ``predict_dist`` without gradients (for prediction and serialization)."""
        torch = _require_torch("torch_distribution")
        with torch.no_grad():
            return self.predict_dist(params, context, n)

    def pointwise_loglik_torch(self, params: Mapping[str, Any], data: ModelData) -> Any:
        """Pointwise ``dist.log_prob(y)`` preserving PyTorch autograd graph."""
        torch = _require_torch("torch_distribution")
        dist = self.predict_dist(params, data.context, len(data))
        y_tensor = torch.as_tensor(_stack_y(self.family, data.y), dtype=torch.float64)
        expected_batch = (len(y_tensor),)
        expected_event = tuple(y_tensor.shape[1:])
        if tuple(dist.batch_shape) != expected_batch:
            raise ContractViolation(
                f"expected distribution batch_shape {expected_batch}; got {tuple(dist.batch_shape)}"
            )
        if tuple(dist.event_shape) != expected_event:
            raise ContractViolation(
                f"expected distribution event_shape {expected_event}; got {tuple(dist.event_shape)}"
            )
        try:
            lp = dist.log_prob(y_tensor)
        except (ValueError, RuntimeError) as exc:
            raise ContractViolation(f"log_prob failed on responses: {exc}") from None
        if tuple(lp.shape) != expected_batch:
            raise ContractViolation(f"expected pointwise log_prob of shape {expected_batch}; got {tuple(lp.shape)}")
        return lp

    def pointwise_loglik(self, params: Mapping[str, float], data: ModelData) -> np.ndarray:
        """Pointwise log-likelihood as a ``float64`` NumPy array."""
        torch = _require_torch("torch_distribution")
        with torch.no_grad():
            lp = self.pointwise_loglik_torch(params, data)
            return np.asarray(lp.detach().cpu().numpy(), dtype=np.float64)


class TorchDistributionContract:
    """Contract whose models return allowlisted ``torch.distributions.Distribution`` objects.

    The run config fixes the run's discreteness (``is_discrete``, required):
    every model must return a discrete distribution, or every model a
    continuous one, so pmf and density scores never rank in one zoo. A
    continuous run also needs ``min_scale`` or an explicit
    ``allow_unbounded_density: true``. ``max_dist_elements`` (default
    ``MAX_DIST_ELEMENTS``, 2**22) caps the broadcast elements one reply's
    distributions may span (phase 2: all its steps together), in ``validate``,
    ``check_model`` and both worker phases; ``validate`` also applies the
    worker's byte cap (``dist_binary_cap``), and either raises
    ``SizeCapExceeded`` with the sizes per trial. ``check_dist_elements``
    refuses a run whose data no reply could fit, and ``size_budget`` states
    the per-trial budget for the agent prompt. All are contract options, so
    ``run.json`` records them.
    """

    name = "torch_distribution"
    model_filename = "model.py"
    fitters = ("torch_mle",)

    def __init__(
        self,
        *,
        is_discrete: bool | None = None,
        min_scale: float | None = None,
        allow_unbounded_density: bool = False,
        max_dist_elements: int = MAX_DIST_ELEMENTS,
    ) -> None:
        if not isinstance(is_discrete, bool):
            raise ValueError(f"the torch_distribution contract needs is_discrete: true or false; got {is_discrete!r}")
        if not isinstance(allow_unbounded_density, bool):
            raise ValueError(f"allow_unbounded_density must be true or false; got {allow_unbounded_density!r}")
        self.is_discrete = is_discrete
        self.min_scale = _validate_min_scale_arg(min_scale)
        self.allow_unbounded_density = allow_unbounded_density
        self.max_dist_elements = _validate_max_dist_elements_arg(max_dist_elements)
        if allow_unbounded_density and self.min_scale is not None:
            raise ValueError("set min_scale or allow_unbounded_density, not both")
        if not is_discrete and self.min_scale is None and not allow_unbounded_density:
            raise ValueError(
                "a continuous torch_distribution run needs min_scale (or allow_unbounded_density: true)"
            )

    def run_is_discrete(self, family: Any) -> bool:
        """The run's discreteness; ``TaskError`` if ``family`` declares the opposite."""
        declared = getattr(family, "is_discrete", None)
        if declared is not None and declared != self.is_discrete:
            raise TaskError(
                f"the run's is_discrete ({self.is_discrete}) contradicts the {family.name!r} family's ({declared})"
            )
        return self.is_discrete

    def check_dist_elements(self, family: Any, data: Mapping[str, ModelData], n_draws: int) -> None:
        """``TaskError`` unless the smallest reply each worker job could send
        fits ``max_dist_elements``, so a dataset too big for the cap fails when
        the run opens instead of rejecting every model.

        ``data`` maps ``"visible"`` (phase 1, the fit) and each held-out split
        (one phase-2 job each, its steps capped together) to its trials. A
        reply holds one distribution per draw, each with batch shape ``(n,)``
        and the run's event shape (the family's, or the responses'), and no
        allowlisted distribution spans fewer than ``n * prod(event_shape)``
        broadcast elements, so the smallest reply spans
        ``n_draws * n * prod(event_shape)``."""
        event_shape = getattr(family, "event_shape", None)
        if event_shape is None:
            event_shape = _stack_y(family, data["visible"].y).shape[1:]
        per_trial = n_draws * math.prod(event_shape)
        split, n = max(((s, len(d)) for s, d in data.items()), key=lambda item: item[1])
        need = per_trial * n
        if need > self.max_dist_elements:
            raise TaskError(
                f"the torch_distribution contract's max_dist_elements ({self.max_dist_elements}) is too small "
                f"for this run: one reply for the {split} split spans at least {need} broadcast elements "
                f"({n_draws} draw(s) x {n} trials x {math.prod(event_shape)} values per response); add "
                f"max_dist_elements: {need} (or more) to the run's contract options (about "
                f"{8 * need / 2**20:.0f} MiB of float64 per parameter tensor, and log_prob's temporaries "
                f"a few times that)"
            )

    @staticmethod
    def declared_params(tree: ast.Module, filename: str) -> tuple[str, ...]:
        return declared_params(tree, filename)

    def prompt_fragment(self, family: Any) -> str:
        """The contract for the agent prompt, stating the run's discreteness and ``min_scale``."""
        text = files("auto_psych_harness.contracts").joinpath("torch_distribution.md").read_text(encoding="utf-8")
        eff_min_scale = resolve_min_scale(self.min_scale, getattr(family, "min_scale", None))
        if self.is_discrete:
            run_clause = (
                "This run is discrete: every model must return a discrete distribution "
                "(`Categorical`, `Poisson` or `NegativeBinomial`, alone or composed)."
            )
        else:
            run_clause = (
                "This run is continuous: every model must return a continuous distribution "
                "(`Normal`, alone or composed), and "
                + (f"every `Normal` scale must be at least `{eff_min_scale:g}`." if eff_min_scale is not None
                   else "there is no minimum scale.")
            )
        event_shape = getattr(family, "event_shape", None)
        event_shape_clause = (
            f"The distribution's `event_shape` must be `{event_shape}`."
            if event_shape is not None
            else "The distribution's `event_shape` must match the response shape on every trial."
        )
        return Template(text).substitute(
            prediction=family.prediction_description,
            run_clause=run_clause,
            event_shape_clause=event_shape_clause,
        )

    def size_budget(self, n_trials: int, n_draws: int) -> str:
        """The agent prompt's section on the run's size caps, per trial at the
        visible split's size (``n_trials``), for ``n_draws`` predictive draws.
        It names no held-out split or its size."""
        values, elements = budget_per_trial(n_trials, n_draws, self.max_dist_elements)
        cap_bytes = dist_binary_cap(n_draws, n_trials)
        return (
            "## Size budget\n\n"
            f"The harness caps the size of the distributions `predict` returns. For this run's {n_trials:,} "
            f"visible trials, each trial's distribution may hold at most **{values:,} float64 parameter values** "
            f"and span at most **{elements:,} broadcast elements** {per_trial_unit(n_draws)} (in all, "
            f"{cap_bytes // 8:,} values ({cap_bytes / 2**20:,.0f} MiB) and {self.max_dist_elements:,} elements). "
            "Parameter values are the numbers in the distributions' tensors after PyTorch broadcasts them (a "
            "`Normal`'s `loc` and `scale` both count in full); broadcast elements count each leaf distribution's "
            "trials, components and dimensions. A `K`-component mixture of `D`-dimensional `Normal`s holds "
            "2·K·D + K values and spans K·D + K elements per trial. A model over either cap is rejected, and "
            "`check-model` reports it."
        )

    def validate(self, path: Path, data: ModelData, family: Any) -> TorchDistributionModel:
        torch = _require_torch("torch_distribution")
        path = Path(path).resolve()
        module, docstring = load_module(path)
        if not docstring.strip():
            raise ContractViolation(f"{path.name} must start with a docstring stating the hypothesis")
        declared = self.declared_params(ast.parse(path.read_bytes()), path.name)
        bounds = _bounds(module, path.name)
        if list(bounds) != list(declared):
            raise ContractViolation(
                f"PARAMS must not change after its dict literal: the file declares "
                f"{list(declared)}, but PARAMS holds {list(bounds)} when it runs"
            )
        collision = sorted(set(bounds) & set(getattr(family, "nuisance_params", ())))
        if collision:
            raise ContractViolation(
                f"PARAMS cannot declare family nuisance parameter(s) {', '.join(collision)}; "
                f"the {family.name!r} family fits them automatically"
            )
        if not callable(getattr(module, "predict", None)):
            raise ContractViolation(f"{path.name} must define predict(params, context)")

        eff_min_scale = resolve_min_scale(self.min_scale, getattr(family, "min_scale", None))
        expected_is_discrete = self.run_is_discrete(family)
        model = TorchDistributionModel(
            path, docstring.strip(), bounds, module, family, min_scale=eff_min_scale, is_discrete=expected_is_discrete
        )

        y_np = _stack_y(family, data.y)
        y_tensor = torch.as_tensor(y_np, dtype=torch.float64)
        expected_event = getattr(family, "event_shape", None)
        if expected_event is None:
            expected_event = tuple(y_tensor.shape[1:])

        rng = np.random.default_rng(0)
        draws = [{k: (lo + hi) / 2.0 for k, (lo, hi) in bounds.items()}]
        draws += [{k: float(rng.uniform(lo, hi)) for k, (lo, hi) in bounds.items()} for _ in range(N_RANDOM_DRAWS)]

        for params in draws:
            t_params = {
                k: torch.tensor(val, dtype=torch.float64, requires_grad=True)
                for k, val in params.items()
            }
            try:
                dist = model.predict_dist(t_params, data.context, len(data))
                if tuple(dist.event_shape) != expected_event:
                    raise ContractViolation(
                        f"expected distribution event_shape {expected_event}; got {tuple(dist.event_shape)}"
                    )
                # Round-trip through the wire protocol with validate_args=True for exact harness parity.
                spec, raw = serialize_distribution(dist)
                check_value_cap(len(raw) // 8, n_trials=len(data), n_draws=1)
                rebuilt, _ = deserialize_distribution(
                    spec,
                    raw,
                    expected_batch=len(data),
                    expected_event_shape=expected_event,
                    min_scale=eff_min_scale,
                    expected_is_discrete=expected_is_discrete,
                    max_elements=self.max_dist_elements,
                )
                rebuilt_lp = log_posterior_predictive_torch([rebuilt], y_np)
                if not bool(np.all(np.isfinite(rebuilt_lp))):
                    n_bad = int(np.sum(~np.isfinite(rebuilt_lp)))
                    raise ContractViolation(f"log_prob has {n_bad} non-finite values on visible data")
                try:
                    lp = dist.log_prob(y_tensor)
                except (ValueError, RuntimeError) as exc:
                    raise ContractViolation(f"log_prob failed on visible responses: {exc}") from None
                if tuple(lp.shape) != (len(data),):
                    raise ContractViolation(f"expected log_prob shape ({len(data)},); got {tuple(lp.shape)}")
                if not bool(torch.all(torch.isfinite(lp.detach()))):
                    n_bad = int((~torch.isfinite(lp.detach())).sum().item())
                    raise ContractViolation(f"log_prob has {n_bad} non-finite values on visible data")
                if t_params:
                    total = lp.sum()
                    if not total.requires_grad:
                        raise ContractViolation(
                            "log_prob must be differentiable with respect to PARAMS "
                            "(keep calculations in PyTorch tensors; do not detach or call .item())"
                        )
                    try:
                        grads = torch.autograd.grad(total, list(t_params.values()), allow_unused=True)
                    except (ValueError, RuntimeError) as exc:
                        raise ContractViolation(f"autograd gradient computation failed: {exc}") from None
                    for name_k, g in zip(t_params, grads):
                        if g is not None and not bool(torch.all(torch.isfinite(g.detach()))):
                            raise ContractViolation(f"autograd gradient for parameter {name_k!r} is not finite")
            except ContractViolation as exc:
                raise type(exc)(f"at params {params}: {exc}") from None
        return model

    def check_model(self, path: Path, data: ModelData, family: Any, fitter: Any) -> str:
        """Validate, then fit on ``data`` (the visible split). Returns a concise
        report including distribution type, log-likelihood, and parameters.

        Like the worker's phase 1, it predicts at each of the fitter's
        ``predictive_draws`` draws and applies the byte cap and
        ``max_dist_elements`` to all draws together. (``validate`` applies
        them to one draw: looser for S > 1, so it never refuses what the
        worker would accept.)"""
        model = self.validate(path, data, family)
        fit = fitter.fit(model, data, seed=0)
        if not np.isfinite(fit.train_loglik):
            raise ModelFailure("the fit is not trusted: the in-sample log-likelihood is not finite at any start")
        if not fit.converged:
            raise ModelFailure(f"the fit is not trusted: {fit.note}")
        n_draws = fitter.predictive_draws
        draws = fit.draws if fit.draws is not None else {k: [v] for k, v in fit.params.items()}
        dists = [model.predict({k: float(v[s]) for k, v in draws.items()}, data.context, len(data))
                 for s in range(n_draws)]
        dist = dists[0]
        y_np = _stack_y(family, data.y)
        expected_event = getattr(family, "event_shape", None)
        if expected_event is None:
            expected_event = tuple(y_np.shape[1:])
        specs, raw = serialize_distributions(dists)
        check_value_cap(len(raw) // 8, n_trials=len(data), n_draws=n_draws)
        rebuilt, _ = deserialize_distributions(
            specs,
            raw,
            expected_batch=len(data),
            expected_event_shape=expected_event,
            min_scale=model.min_scale,
            expected_is_discrete=model.is_discrete,
            max_elements=self.max_dist_elements,
        )
        rebuilt_lp = log_posterior_predictive_torch(rebuilt, y_np)
        if not bool(np.all(np.isfinite(rebuilt_lp))):
            raise ModelFailure("the fit is not trusted: log_prob is not finite at the fitted parameters")
        lines = [
            f"check-model passed: {Path(path).name}",
            f"distribution: {describe_distribution(dist)}",
            f"in-sample log-likelihood: {fit.train_loglik:.3f} over {len(data)} trials",
            "parameters:",
        ]
        for name, value in fit.params.items():
            low, high = model.all_param_bounds[name]
            at_bound = " (AT BOUND)" if np.isclose(value, low) or np.isclose(value, high) else ""
            lines.append(f"  {name} = {value:.4g}  in [{low:g}, {high:g}]{at_bound}")
        return "\n".join(lines)
