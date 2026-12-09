"""The run config: one YAML file per run.

Relative paths (``run_dir``, ``task``, and the stub backend's proposal files)
resolve against the config file's directory, so a config and its task can be
moved together. ``config_hash`` hashes the parsed YAML (before paths are
resolved), so comments, formatting and moving the directory do not change
it; the run refuses to resume under a different hash. ``to_record`` gives the
resolved config as plain JSON, which the run writes into ``run.json``. See
``docs/design.md`` for the fields.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from auto_psych_harness.contracts import CONTRACTS
from auto_psych_harness.records import SCHEMA_VERSION

LABELS = ("exploratory", "confirmatory")


@dataclass(frozen=True)
class SplitConfig:
    visible: float = 0.6
    hidden: float = 0.2
    lockbox: float = 0.2
    seed: int = 1
    lockbox_seed: int = 0


@dataclass(frozen=True)
class FitterConfig:
    name: str = "mle"
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentConfig:
    backend: str
    model: str | None = None
    timeout_s: float = 1800.0
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    label: str
    run_dir: Path
    task: Path
    contract: str
    fitter: FitterConfig
    agent: AgentConfig
    rounds: int
    slots: int
    split: SplitConfig = field(default_factory=SplitConfig)
    duplicate_tolerance: float = 1e-3
    model_timeout_s: float = 600.0   # wall-clock limit per candidate worker job (seeds have none)
    budget_usd: float | None = None  # optional USD spend ceiling across agent calls
    max_call_usd: float | None = None  # bound on one agent call's cost; needed with a budget and a real agent
    sandbox: bool = True             # run model workers and CLI agents in the OS sandbox
    allow_agent_network_on_macos: bool = False  # let real agents run on macOS, whose sandbox cannot cut their shell's network
    prices: dict[str, dict[str, float]] = field(default_factory=dict)  # USD per 1M tokens, by model (``PRICE_KEYS``)
    config_hash: str = ""
    schema_version: int = SCHEMA_VERSION

    def to_record(self) -> dict:
        """The resolved config as plain JSON (paths as strings, no hash)."""
        def plain(value):
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {k: plain(v) for k, v in value.items()}
            return value

        record = plain(asdict(self))
        record.pop("config_hash")
        return record


REQUIRED_KEYS = ("schema_version", "label", "run_dir", "task", "contract", "agent", "rounds", "slots")
TOP_LEVEL_KEYS = {
    *REQUIRED_KEYS,
    "fitter",
    "split",
    "duplicate_tolerance",
    "model_timeout_s",
    "budget_usd",
    "max_call_usd",
    "sandbox",
    "allow_agent_network_on_macos",
    "prices",
}
PRICE_KEYS = ("input_per_m", "output_per_m", "cache_read_per_m", "cache_write_per_m")
REQUIRED_PRICE_KEYS = PRICE_KEYS[:2]


def _prices(path: Path, raw: Any) -> dict[str, dict[str, float]]:
    """Check ``prices``: model name -> {input_per_m, output_per_m[, cache_read_per_m, cache_write_per_m]},
    each a non-negative finite number."""
    if not isinstance(raw, dict) or not all(isinstance(m, str) and isinstance(p, dict) for m, p in raw.items()):
        raise ValueError(f"{path}: prices must map model names to mappings of {PRICE_KEYS}")
    out: dict[str, dict[str, float]] = {}
    for model, price in raw.items():
        unknown = set(price) - set(PRICE_KEYS)
        if unknown:
            raise ValueError(f"{path}: prices[{model!r}] has unknown keys {sorted(unknown)}; known: {PRICE_KEYS}")
        missing = [k for k in REQUIRED_PRICE_KEYS if k not in price]
        if missing:
            raise ValueError(f"{path}: prices[{model!r}] is missing {missing}")
        for key, value in price.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{path}: prices[{model!r}].{key} must be a non-negative finite number")
        out[model] = {k: float(v) for k, v in price.items()}
    return out


def load_config(path: Path) -> RunConfig:
    """Read and check a run config; raises ``ValueError`` naming the problem."""
    path = Path(path).resolve()
    text = path.read_text(encoding="utf-8")
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: config must be a YAML mapping, got {type(raw).__name__}")
    root = path.parent
    unknown = set(raw) - TOP_LEVEL_KEYS
    if unknown:
        raise ValueError(f"{path}: unknown config keys {sorted(unknown)}")
    if raw.get("schema_version") != SCHEMA_VERSION or isinstance(raw.get("schema_version"), bool):
        raise ValueError(f"{path}: schema_version must be {SCHEMA_VERSION}")
    if not isinstance(raw.get("label"), str) or raw.get("label") not in LABELS:
        raise ValueError(f"{path}: label must be one of {LABELS}; got {raw.get('label')!r}")
    missing = [k for k in REQUIRED_KEYS if k not in raw or raw[k] is None]
    if missing:
        raise ValueError(f"{path}: missing required config keys {missing}")
    if not isinstance(raw["contract"], str) or raw["contract"] not in CONTRACTS:
        raise ValueError(f"{path}: unknown contract {raw['contract']!r}; known: {sorted(CONTRACTS)}")
    fitter_raw = raw.get("fitter")
    if fitter_raw is not None and not isinstance(fitter_raw, dict):
        raise ValueError(f"{path}: fitter must be a mapping")
    fitter_dict = dict(fitter_raw or {})
    fitter = FitterConfig(name=fitter_dict.pop("name", "mle"), options=fitter_dict)
    allowed = CONTRACTS[raw["contract"]].fitters
    if not isinstance(fitter.name, str) or fitter.name not in allowed:
        raise ValueError(f"{path}: fitter {fitter.name!r} cannot fit {raw['contract']!r} models; use one of {allowed}")
    if not isinstance(raw["agent"], dict):
        raise ValueError(f"{path}: agent must be a mapping")
    agent_raw = dict(raw["agent"])
    if not agent_raw.get("backend") or not isinstance(agent_raw["backend"], str):
        raise ValueError(f"{path}: agent.backend is required and must be a string")
    options = dict(agent_raw.pop("options", None) or {})
    if agent_raw["backend"] == "stub":
        options["proposals"] = {k: root / v for k, v in (options.get("proposals") or {}).items()}
    for key in ("rounds", "slots"):
        val = raw.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{path}: {key} must be a positive integer")
    sandbox = raw.get("sandbox", True)
    if not isinstance(sandbox, bool):
        raise ValueError(f"{path}: sandbox must be a boolean")
    allow_agent_network_on_macos = raw.get("allow_agent_network_on_macos", False)
    if not isinstance(allow_agent_network_on_macos, bool):
        raise ValueError(f"{path}: allow_agent_network_on_macos must be a boolean")
    prices = _prices(path, raw.get("prices") or {})
    budget_raw = raw.get("budget_usd")
    budget_usd: float | None
    if budget_raw is None:
        budget_usd = None
    else:
        if isinstance(budget_raw, bool) or not isinstance(budget_raw, (int, float)):
            raise ValueError(f"{path}: budget_usd must be a positive finite number")
        budget_usd = float(budget_raw)
        if not math.isfinite(budget_usd) or budget_usd <= 0:
            raise ValueError(f"{path}: budget_usd must be a positive finite number")
    max_call_raw = raw.get("max_call_usd")
    max_call_usd: float | None = None
    if max_call_raw is not None:
        if isinstance(max_call_raw, bool) or not isinstance(max_call_raw, (int, float)) \
                or not math.isfinite(max_call_raw) or max_call_raw <= 0:
            raise ValueError(f"{path}: max_call_usd must be a positive finite number")
        max_call_usd = float(max_call_raw)
    return RunConfig(
        label=raw["label"],
        run_dir=root / raw["run_dir"],
        task=root / raw["task"],
        contract=raw["contract"],
        fitter=fitter,
        agent=AgentConfig(**agent_raw, options=options),
        rounds=raw["rounds"],
        slots=raw["slots"],
        split=SplitConfig(**(raw.get("split") or {})),
        duplicate_tolerance=float(raw.get("duplicate_tolerance", 1e-3)),
        model_timeout_s=float(raw.get("model_timeout_s", 600.0)),
        budget_usd=budget_usd,
        max_call_usd=max_call_usd,
        sandbox=sandbox,
        allow_agent_network_on_macos=allow_agent_network_on_macos,
        prices=prices,
        config_hash=hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest(),
    )
