# Ported from think-aloud (sc:~/llm-verbal-protocol, commit 62c68ec9b), src/cog_models/library/params.py.
"""Parameter-space contract: how a model's declared parameters are interpreted.

A model declares `PARAM_NAMES` / `PARAM_BOUNDS` / `PARAM_TYPES` /
`INITIAL_PARAMS`, and the optimizer proposes raw vectors.
`canonicalize_params` is the single place that turns raw into meaningful —
clipping to bounds and rounding the dims declared `"int"` — so the model, the
optimizer, and the sampling caches all agree on which vectors are the same
vector.

Frozen, like `_policy` and `task`: the optimizer relies on canonicalization
being idempotent and on int dims collapsing, so a model that canonicalized
differently would be fitted on a different parameter space than the one it is
compared against.
"""

_VALID_PARAM_TYPES = ("int", "float")


def _validate_param_types(
    param_types: list[str], param_bounds: list[tuple[float, float]]
) -> None:
    if len(param_types) != len(param_bounds):
        raise ValueError(
            f"param_types length {len(param_types)} != "
            f"param_bounds length {len(param_bounds)}"
        )
    for dim, (param_type, (lo, hi)) in enumerate(zip(param_types, param_bounds)):
        if param_type not in _VALID_PARAM_TYPES:
            raise ValueError(
                f"param_types[{dim}] is {param_type!r}; "
                f"entries must be one of {_VALID_PARAM_TYPES}"
            )
        if param_type == "int" and not (
            float(lo).is_integer() and float(hi).is_integer()
        ):
            raise ValueError(
                f"param_types[{dim}] is 'int' but its bounds ({lo}, {hi}) are "
                "not integers; int dims require integer bounds"
            )


def canonicalize_params(
    params: list[float],
    param_bounds: list[tuple[float, float]],
    param_types: list[str] | None = None,
) -> list[float]:
    """Map a raw parameter vector to its canonical (behaviorally unique) form.

    Clips each value to its bounds, then rounds dims declared "int" in
    `param_types` to the nearest integer. Two vectors that a model would
    treat identically (after its internal clip/round) canonicalize to the
    same vector, which makes sampling caches collide correctly.
    """
    if len(params) != len(param_bounds):
        raise ValueError(
            f"params length {len(params)} != param_bounds length {len(param_bounds)}"
        )
    if param_types is None:
        param_types = ["float"] * len(params)
    _validate_param_types(param_types, param_bounds)
    canonical = []
    for param, (lo, hi), param_type in zip(params, param_bounds, param_types):
        value = min(float(hi), max(float(lo), float(param)))
        if param_type == "int":
            value = float(round(value))
        canonical.append(value)
    return canonical
