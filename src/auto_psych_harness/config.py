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

from auto_psych_harness.contracts import CONTRACTS, get_contract
from auto_psych_harness.critic.evaluator import DEFAULT_PER_STAT_TIMEOUT_S
from auto_psych_harness.critic.scoring import validate_critic_params
from auto_psych_harness.fitting import get_fitter
from auto_psych_harness.gates import ACCEPTANCE_POLICIES, AcceptanceConfig
from auto_psych_harness.ranking import SELECTION_RULES, ComplexityPenaltyConfig
from auto_psych_harness.records import SCHEMA_VERSION
from auto_psych_harness.roles import Role, parse_roles

LABELS = ("exploratory", "confirmatory")
SPLIT_STRATEGIES = ("hash", "column", "values")
HASH_SPLIT_KEYS = {"strategy", "visible", "hidden", "lockbox", "seed", "lockbox_seed", "stratify_by"}
COLUMN_SPLIT_KEYS = {"strategy", "column"}
VALUES_SPLIT_KEYS = {"strategy", "by", "hidden_values", "lockbox_values", "visible_values"}
ALL_SPLIT_KEYS = HASH_SPLIT_KEYS | COLUMN_SPLIT_KEYS | VALUES_SPLIT_KEYS


@dataclass(frozen=True)
class SplitConfig:
    strategy: str = "hash"
    visible: float = 0.6
    hidden: float = 0.2
    lockbox: float = 0.2
    seed: int = 1
    lockbox_seed: int = 0
    stratify_by: str | None = None
    column: str | None = None
    by: str | None = None
    hidden_values: tuple[str, ...] = ()
    lockbox_values: tuple[str, ...] = ()
    visible_values: tuple[str, ...] | None = None


CRITIC_ALPHA = 0.05   # the BH level at which the critic's findings are flagged significant


@dataclass(frozen=True)
class CriticConfig:
    """The critic stage before each round's slots (``loop.Run.critic_stage``); off by default."""

    enabled: bool = False
    n_replicates: int = 200   # datasets simulated from the incumbent's fit to the visible data
    n_bootstrap: int = 200    # whole-group bootstrap resamples of the visible human data
    top_misfits: int = 5      # how many of the largest misfits go into the proposer prompts
    # Wall-clock seconds each statistic gets for all its tables (visible, replicates, bootstraps).
    per_stat_timeout_s: float = DEFAULT_PER_STAT_TIMEOUT_S


CRITIC_KEYS = {"enabled", "n_replicates", "n_bootstrap", "top_misfits", "per_stat_timeout_s"}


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
    allow_api_billing: bool = False  # pass the CLI's API keys (API billing); default: subscription logins only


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
    task_options: dict[str, Any] = field(default_factory=dict)
    contract_options: dict[str, Any] = field(default_factory=dict)
    selection_rule: str = "best"
    parsimony_k: float = 1.0
    complexity_penalty: ComplexityPenaltyConfig = field(default_factory=ComplexityPenaltyConfig)
    acceptance: AcceptanceConfig = field(default_factory=AcceptanceConfig)
    roles: tuple[Role, ...] | None = None
    no_hand_set_numbers: bool = False
    fit_cache: bool = True
    parallel_slots: bool = True
    critic: CriticConfig = field(default_factory=CriticConfig)
    config_hash: str = ""
    config_source_path: Path | None = None
    schema_version: int = SCHEMA_VERSION

    def to_record(self) -> dict:
        """The resolved config as plain JSON (paths as strings, tuples as lists, no hash)."""
        def plain(value):
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {k: plain(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(v) for v in value]
            return value

        record = plain(asdict(self))
        record.pop("config_hash")
        record.pop("config_source_path", None)
        return record


REQUIRED_KEYS = ("schema_version", "label", "run_dir", "task", "contract", "agent", "rounds")
TOP_LEVEL_KEYS = {
    *REQUIRED_KEYS,
    "slots",
    "roles",
    "fitter",
    "split",
    "duplicate_tolerance",
    "model_timeout_s",
    "budget_usd",
    "max_call_usd",
    "sandbox",
    "allow_agent_network_on_macos",
    "prices",
    "selection_rule",
    "parsimony_k",
    "complexity_penalty",
    "acceptance",
    "no_hand_set_numbers",
    "fit_cache",
    "parallel_slots",
    "critic",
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


def _split_values(path: Path, key: str, raw: Any) -> tuple[str, ...]:
    """Validate and normalize a non-empty YAML list of scalar split values to ``tuple[str, ...]``."""
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"{path}: split.{key} must be a non-empty list of scalar values")
    normalized: list[str] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (str, int, float)):
            raise ValueError(f"{path}: split.{key} items must be strings or finite numbers; got {item!r}")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"{path}: split.{key} items must be finite; got {item!r}")
        normalized.append(str(item))
    return tuple(dict.fromkeys(normalized))


def _split(path: Path, raw: Any) -> SplitConfig:
    """Validate and parse the ``split`` mapping."""
    if raw is None:
        return SplitConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: split must be a mapping")
    unknown = [k for k in raw if not isinstance(k, str) or k not in ALL_SPLIT_KEYS]
    if unknown:
        raise ValueError(f"{path}: unknown split keys {unknown}")
    strategy = raw.get("strategy", "hash")
    if not isinstance(strategy, str) or strategy not in SPLIT_STRATEGIES:
        raise ValueError(f"{path}: split.strategy must be one of {SPLIT_STRATEGIES}; got {strategy!r}")
    allowed = {"hash": HASH_SPLIT_KEYS, "column": COLUMN_SPLIT_KEYS, "values": VALUES_SPLIT_KEYS}[strategy]
    disallowed = sorted(set(raw) - allowed)
    if disallowed:
        raise ValueError(f"{path}: split keys {disallowed} are not valid for strategy {strategy!r}")

    if strategy == "hash":
        fracs: dict[str, float] = {}
        for key, default in (("visible", 0.6), ("hidden", 0.2), ("lockbox", 0.2)):
            val = raw.get(key, default)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{path}: split.{key} must be a positive finite number")
            fracs[key] = float(val)
        if not math.isclose(fracs["visible"] + fracs["hidden"] + fracs["lockbox"], 1.0):
            raise ValueError(
                f"{path}: split fractions must sum to 1; got {(fracs['visible'], fracs['hidden'], fracs['lockbox'])}"
            )
        seeds: dict[str, int] = {}
        for key, default in (("seed", 1), ("lockbox_seed", 0)):
            val = raw.get(key, default)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{path}: split.{key} must be an integer")
            seeds[key] = val
        stratify_by = raw.get("stratify_by")
        if stratify_by is not None and (not isinstance(stratify_by, str) or not stratify_by):
            raise ValueError(f"{path}: split.stratify_by must be a non-empty string")
        return SplitConfig(
            strategy="hash",
            visible=fracs["visible"],
            hidden=fracs["hidden"],
            lockbox=fracs["lockbox"],
            seed=seeds["seed"],
            lockbox_seed=seeds["lockbox_seed"],
            stratify_by=stratify_by,
        )

    if strategy == "column":
        column = raw.get("column")
        if not isinstance(column, str) or not column:
            raise ValueError(f"{path}: split.column is required and must be a non-empty string")
        return SplitConfig(strategy="column", column=column)

    by = raw.get("by")
    if not isinstance(by, str) or not by:
        raise ValueError(f"{path}: split.by is required and must be a non-empty string")
    if "hidden_values" not in raw:
        raise ValueError(f"{path}: split.hidden_values is required for strategy 'values'")
    if "lockbox_values" not in raw:
        raise ValueError(f"{path}: split.lockbox_values is required for strategy 'values'")
    hidden_values = _split_values(path, "hidden_values", raw["hidden_values"])
    lockbox_values = _split_values(path, "lockbox_values", raw["lockbox_values"])
    visible_raw = raw.get("visible_values")
    visible_values = None if visible_raw is None else _split_values(path, "visible_values", visible_raw)
    sets = [("hidden_values", set(hidden_values)), ("lockbox_values", set(lockbox_values))]
    if visible_values is not None:
        sets.append(("visible_values", set(visible_values)))
    for i, (name_a, set_a) in enumerate(sets):
        for name_b, set_b in sets[i + 1:]:
            overlap = sorted(set_a & set_b)
            if overlap:
                raise ValueError(f"{path}: split.{name_a} and split.{name_b} overlap on {overlap}")
    return SplitConfig(
        strategy="values",
        by=by,
        hidden_values=hidden_values,
        lockbox_values=lockbox_values,
        visible_values=visible_values,
    )


def _critic(path: Path, raw: Any, contract: str) -> CriticConfig:
    """Check the ``critic`` mapping: its keys, an ``enabled`` boolean, integer counts
    (``n_replicates`` small enough a p-value cannot reach ``CRITIC_ALPHA`` is refused), a
    positive ``top_misfits``, a positive finite ``per_stat_timeout_s``; an enabled critic
    needs the ``predictive`` or ``torch_distribution`` contract."""
    if raw is None:
        return CriticConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: critic must be a mapping")
    unknown = [k for k in raw if k not in CRITIC_KEYS]
    if unknown:
        raise ValueError(f"{path}: unknown critic keys {unknown}; known: {sorted(CRITIC_KEYS)}")
    if "per_stat_timeout_s" in raw:
        raw = {**raw, "per_stat_timeout_s": _finite_number(path, "critic.per_stat_timeout_s",
                                                            raw["per_stat_timeout_s"])}
    critic = CriticConfig(**raw)
    if not isinstance(critic.enabled, bool):
        raise ValueError(f"{path}: critic.enabled must be a boolean")
    try:
        validate_critic_params(critic.n_replicates, CRITIC_ALPHA, critic.n_bootstrap)
    except ValueError as exc:
        raise ValueError(f"{path}: critic: {exc}") from exc
    if isinstance(critic.top_misfits, bool) or not isinstance(critic.top_misfits, int) or critic.top_misfits < 1:
        raise ValueError(f"{path}: critic.top_misfits must be a positive integer")
    if critic.enabled and contract not in ("predictive", "torch_distribution"):
        raise ValueError(
            f"{path}: the critic needs the predictive or torch_distribution contract, not {contract!r}"
        )
    return critic


def _complexity_penalty(path: Path, raw: Any) -> ComplexityPenaltyConfig:
    """Validate and parse the ``complexity_penalty`` mapping."""
    if raw is None:
        return ComplexityPenaltyConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: complexity_penalty must be a mapping")
    keys = {"halstead_weight", "line_weight", "ast_weight", "param_weight"}
    unknown = sorted(set(raw) - keys)
    if unknown:
        raise ValueError(f"{path}: unknown complexity_penalty keys {unknown}; known: {sorted(keys)}")
    try:
        return ComplexityPenaltyConfig(**raw)
    except ValueError as exc:
        raise ValueError(f"{path}: complexity_penalty: {exc}") from exc


def _acceptance(path: Path, raw: Any) -> AcceptanceConfig:
    """Validate and parse the ``acceptance`` mapping."""
    if raw is None:
        return AcceptanceConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: acceptance must be a mapping")
    keys = {"policy", "max_gap_se", "min_improvement_se"}
    unknown = sorted(set(raw) - keys)
    if unknown:
        raise ValueError(f"{path}: unknown acceptance keys {unknown}; known: {sorted(keys)}")
    try:
        return AcceptanceConfig(**raw)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _finite_number(path: Path, name: str, raw: Any, *, allow_zero: bool = False) -> float:
    kind = "non-negative" if allow_zero else "positive"
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raise ValueError(f"{path}: {name} must be a {kind} finite number")
    val = float(raw)
    if (val < 0) if allow_zero else (val <= 0):
        raise ValueError(f"{path}: {name} must be a {kind} finite number")
    return val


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

    task_raw = raw["task"]
    if isinstance(task_raw, str):
        if not task_raw:
            raise ValueError(f"{path}: task path must be a non-empty string")
        task_path = root / task_raw
        task_options: dict[str, Any] = {}
    elif isinstance(task_raw, dict):
        task_dict = dict(task_raw)
        task_file = task_dict.pop("path", None)
        if not isinstance(task_file, str) or not task_file:
            raise ValueError(f"{path}: task.path is required and must be a non-empty string")
        if not all(isinstance(k, str) for k in task_dict):
            raise ValueError(f"{path}: task option keys must be strings")
        task_path = root / task_file
        task_options = task_dict
    else:
        raise ValueError(f"{path}: task must be a path string or mapping; got {type(task_raw).__name__}")

    contract_raw = raw["contract"]
    if isinstance(contract_raw, str):
        contract_name = contract_raw
        contract_options: dict[str, Any] = {}
    elif isinstance(contract_raw, dict):
        contract_dict = dict(contract_raw)
        contract_name = contract_dict.pop("name", None)
        if not isinstance(contract_name, str) or not contract_name:
            raise ValueError(f"{path}: contract.name is required and must be a string")
        contract_options = contract_dict
    else:
        raise ValueError(f"{path}: contract must be a string or mapping; got {type(contract_raw).__name__}")
    if contract_name not in CONTRACTS:
        raise ValueError(f"{path}: unknown contract {contract_name!r}; known: {sorted(CONTRACTS)}")
    try:
        contract_obj = get_contract(contract_name, **contract_options)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"{path}: invalid options for contract {contract_name!r}: {exc}") from exc

    fitter_raw = raw.get("fitter")
    if fitter_raw is not None and not isinstance(fitter_raw, dict):
        raise ValueError(f"{path}: fitter must be a mapping")
    fitter_dict = dict(fitter_raw or {})
    fitter = FitterConfig(name=fitter_dict.pop("name", "mle"), options=fitter_dict)
    allowed = contract_obj.fitters
    if not isinstance(fitter.name, str) or fitter.name not in allowed:
        raise ValueError(f"{path}: fitter {fitter.name!r} cannot fit {contract_name!r} models; use one of {allowed}")
    try:
        get_fitter(fitter.name, **fitter.options)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"{path}: invalid options for fitter {fitter.name!r}: {exc}") from exc

    if not isinstance(raw["agent"], dict):
        raise ValueError(f"{path}: agent must be a mapping")
    agent_raw = dict(raw["agent"])
    if not agent_raw.get("backend") or not isinstance(agent_raw["backend"], str):
        raise ValueError(f"{path}: agent.backend is required and must be a string")
    raw_agent_options = agent_raw.pop("options", None)
    if raw_agent_options is not None and not isinstance(raw_agent_options, dict):
        raise ValueError(f"{path}: agent.options must be a mapping")
    options = dict(raw_agent_options or {})
    unknown_agent = [k for k in agent_raw if not isinstance(k, str) or k not in {"backend", "model", "timeout_s", "allow_api_billing"}]
    if unknown_agent:
        raise ValueError(f"{path}: unknown agent keys {unknown_agent}")
    if "model" in agent_raw and agent_raw["model"] is not None and not isinstance(agent_raw["model"], str):
        raise ValueError(f"{path}: agent.model must be a string or null")
    if "timeout_s" in agent_raw:
        agent_raw["timeout_s"] = _finite_number(path, "agent.timeout_s", agent_raw["timeout_s"])
    if not isinstance(agent_raw.get("allow_api_billing", False), bool):
        raise ValueError(f"{path}: agent.allow_api_billing must be a boolean")
    if agent_raw["backend"] == "stub":
        options["proposals"] = {k: root / v for k, v in (options.get("proposals") or {}).items()}
    rounds_val = raw.get("rounds")
    if isinstance(rounds_val, bool) or not isinstance(rounds_val, int) or rounds_val < 1:
        raise ValueError(f"{path}: rounds must be a positive integer")
    roles_raw = raw.get("roles")
    roles: tuple[Role, ...] | None = None
    if roles_raw is not None or "roles" in raw:
        try:
            roles = parse_roles(roles_raw)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
    slots_raw = raw.get("slots")
    if slots_raw is None:
        if roles is None:
            raise ValueError(f"{path}: missing required config keys ['slots']")
        slots = len(roles)
    else:
        if isinstance(slots_raw, bool) or not isinstance(slots_raw, int) or slots_raw < 1:
            raise ValueError(f"{path}: slots must be a positive integer")
        if roles is not None and len(roles) != slots_raw:
            raise ValueError(f"{path}: len(roles) ({len(roles)}) must match slots ({slots_raw})")
        slots = slots_raw
    sandbox = raw.get("sandbox", True)
    if not isinstance(sandbox, bool):
        raise ValueError(f"{path}: sandbox must be a boolean")
    allow_agent_network_on_macos = raw.get("allow_agent_network_on_macos", False)
    if not isinstance(allow_agent_network_on_macos, bool):
        raise ValueError(f"{path}: allow_agent_network_on_macos must be a boolean")
    prices = _prices(path, raw.get("prices") or {})
    budget_raw = raw.get("budget_usd")
    budget_usd = None if budget_raw is None else _finite_number(path, "budget_usd", budget_raw)
    max_call_raw = raw.get("max_call_usd")
    max_call_usd = None if max_call_raw is None else _finite_number(path, "max_call_usd", max_call_raw)
    duplicate_tolerance = _finite_number(
        path, "duplicate_tolerance", raw.get("duplicate_tolerance", 1e-3), allow_zero=True
    )
    model_timeout_s = _finite_number(path, "model_timeout_s", raw.get("model_timeout_s", 600.0))
    selection_rule = raw.get("selection_rule", "best")
    if not isinstance(selection_rule, str) or selection_rule not in SELECTION_RULES:
        raise ValueError(f"{path}: selection_rule must be one of {SELECTION_RULES}; got {selection_rule!r}")
    parsimony_k = _finite_number(path, "parsimony_k", raw.get("parsimony_k", 1.0))
    complexity_penalty = _complexity_penalty(path, raw.get("complexity_penalty"))
    acceptance = _acceptance(path, raw.get("acceptance"))
    no_hand_set_numbers = raw.get("no_hand_set_numbers", False)
    if not isinstance(no_hand_set_numbers, bool):
        raise ValueError(f"{path}: no_hand_set_numbers must be a boolean")
    fit_cache = raw.get("fit_cache", True)
    if not isinstance(fit_cache, bool):
        raise ValueError(f"{path}: fit_cache must be a boolean")
    parallel_slots = raw.get("parallel_slots", True)
    if not isinstance(parallel_slots, bool):
        raise ValueError(f"{path}: parallel_slots must be a boolean")
    return RunConfig(
        label=raw["label"],
        run_dir=root / raw["run_dir"],
        task=task_path,
        task_options=task_options,
        contract=contract_name,
        contract_options=contract_options,
        fitter=fitter,
        agent=AgentConfig(**agent_raw, options=options),
        rounds=rounds_val,
        slots=slots,
        split=_split(path, raw.get("split")),
        duplicate_tolerance=duplicate_tolerance,
        model_timeout_s=model_timeout_s,
        budget_usd=budget_usd,
        max_call_usd=max_call_usd,
        sandbox=sandbox,
        allow_agent_network_on_macos=allow_agent_network_on_macos,
        prices=prices,
        selection_rule=selection_rule,
        parsimony_k=parsimony_k,
        complexity_penalty=complexity_penalty,
        acceptance=acceptance,
        roles=roles,
        no_hand_set_numbers=no_hand_set_numbers,
        fit_cache=fit_cache,
        parallel_slots=parallel_slots,
        critic=_critic(path, raw.get("critic"), contract_name),
        config_hash=hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest(),
        config_source_path=path,
    )
