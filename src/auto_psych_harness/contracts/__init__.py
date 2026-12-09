"""Model contracts: what a model file must define, chosen per run by name.

A contract has a ``name``, the ``model_filename`` agents write, the
``fitters`` that can fit its models, a ``prompt_fragment(family)`` that explains it
to agents, ``validate(path, data, family)`` which loads a file into a
``LoadedModel`` or raises ``ContractViolation``, and
``check_model(path, data, family, fitter)``, the self-check agents run. See
``docs/design.md``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Protocol

from auto_psych_harness.contracts.predictive import PredictiveContract
from auto_psych_harness.data import ModelData


class LoadedModel(Protocol):
    path: Path
    hypothesis: str


class Contract(Protocol):
    name: str
    model_filename: str
    fitters: tuple[str, ...]

    def prompt_fragment(self, family: Any) -> str: ...

    def declared_params(self, tree: ast.Module, filename: str) -> tuple[str, ...]: ...

    def validate(self, path: Path, data: ModelData, family: Any) -> LoadedModel: ...

    def check_model(self, path: Path, data: ModelData, family: Any, fitter: Any) -> str: ...


CONTRACTS: dict[str, Contract] = {"predictive": PredictiveContract()}


def get_contract(name: str) -> Contract:
    if name not in CONTRACTS:
        raise KeyError(f"no model contract named {name!r}; known: {sorted(CONTRACTS)}")
    return CONTRACTS[name]
