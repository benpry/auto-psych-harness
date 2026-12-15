"""Initialize a new task directory (deterministic scaffold + optional agent onboarding)."""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from auto_psych_harness.agents import AgentBackend, AgentCall, get_backend
from auto_psych_harness.contracts import CONTRACTS, get_contract
from auto_psych_harness.errors import InfrastructureError
from auto_psych_harness.families import FAMILIES
from auto_psych_harness.prompts import init_prompt
from auto_psych_harness.runtime.cli_agents import CLI_BACKENDS
from auto_psych_harness.runtime.sandbox import agent_network_policy, api_billing_policy
from auto_psych_harness.runtime.spend import require_priced_model

DEFAULT_INIT_TIMEOUT_S = 1800.0

_DEFAULT_FITTER = {
    "predictive": "mle",
    "torch_distribution": "torch_mle",
    "sequential_step": "jax_mle_screened",
}

_KNOWN_BACKENDS = frozenset({"stub", *CLI_BACKENDS})


def _sanitize_name(raw: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", raw).strip("_").lower()
    if not slug or slug[0].isdigit():
        slug = f"task_{slug}" if slug else "task"
    return slug


def _to_class_name(slug: str) -> str:
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", slug) if p]
    base = "".join(p[:1].upper() + p[1:] for p in parts) or "Custom"
    if base[0].isdigit():
        base = f"Task{base}"
    return f"{base}Task"


def _resolve_contract_and_fitter(
    contract: str, family: str, fitter: str | None
) -> tuple[Any, dict[str, Any], str]:
    if contract not in CONTRACTS:
        raise ValueError(f"unknown contract {contract!r}; known: {sorted(CONTRACTS)}")
    if ":" not in family and family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; known: {sorted(FAMILIES)}")
    if contract == "sequential_step" and family != "sequential_step":
        raise ValueError(f"contract 'sequential_step' requires family 'sequential_step', got {family!r}")
    if contract == "predictive" and family in {"torch_distribution", "sequential_step"}:
        raise ValueError(f"contract 'predictive' is incompatible with family {family!r}")
    if contract == "torch_distribution" and family in {
        "sequential_step",
        "categorical_varying",
        "sequential_action",
    }:
        raise ValueError(f"contract 'torch_distribution' does not support family {family!r}")

    contract_options: dict[str, Any] = {}
    if contract == "torch_distribution":
        fam_obj = FAMILIES.get(family)
        declared_discrete = getattr(fam_obj, "is_discrete", None)
        is_discrete = bool(declared_discrete) if declared_discrete is not None else False
        contract_options["is_discrete"] = is_discrete
        if not is_discrete:
            contract_options["min_scale"] = 0.05
        contract_obj = get_contract(contract, **contract_options)
    else:
        contract_obj = get_contract(contract)
    chosen_fitter = fitter or _DEFAULT_FITTER.get(contract, contract_obj.fitters[0])
    if chosen_fitter not in contract_obj.fitters:
        raise ValueError(
            f"fitter {chosen_fitter!r} cannot fit {contract!r} models; use one of {contract_obj.fitters}"
        )
    return contract_obj, contract_options, chosen_fitter


def _render_task_py(
    *,
    task_name: str,
    group_column: str,
    response_column: str,
    family: str,
    data_filename: str,
    tabular: bool,
) -> str:
    cls_name = _to_class_name(task_name)
    if tabular:
        return (
            f'"""Task adapter for {task_name}."""\n\n'
            "from __future__ import annotations\n\n"
            "from pathlib import Path\n\n"
            "from auto_psych_harness.task import TabularTask\n\n"
            "HERE = Path(__file__).resolve().parent\n\n\n"
            f"class {cls_name}(TabularTask):\n"
            f"    name = {task_name!r}\n"
            f"    group_column = {group_column!r}\n"
            f"    response_column = {response_column!r}\n"
            f"    family = {family!r}\n"
            f'    data_path = HERE / "data" / {data_filename!r}\n'
            '    description_path = HERE / "description.md"\n'
            '    seeds_dir = HERE / "seeds"\n\n\n'
            f"TASK = {cls_name}()\n"
        )
    return (
        f'"""Task adapter for {task_name}."""\n\n'
        "from __future__ import annotations\n\n"
        "from pathlib import Path\n"
        "from typing import Any\n\n"
        "import pandas as pd\n\n"
        "from auto_psych_harness.task import BaseTask\n\n"
        "HERE = Path(__file__).resolve().parent\n\n\n"
        f"class {cls_name}(BaseTask):\n"
        f"    name = {task_name!r}\n"
        f"    group_column = {group_column!r}\n"
        f"    response_column = {response_column!r}\n"
        f"    family = {family!r}\n"
        '    description_path = HERE / "description.md"\n'
        '    seeds_dir = HERE / "seeds"\n\n'
        "    def load_data(self) -> pd.DataFrame:\n"
        '        raise NotImplementedError("implement load_data() to return one row per trial")\n\n'
        "    def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict[str, Any]:\n"
        '        raise NotImplementedError("implement context(rows, history) for your models")\n\n\n'
        f"TASK = {cls_name}()\n"
    )


def _describe_columns(data_path: Path | None) -> str:
    if data_path is None or not data_path.is_file():
        return ""
    suffix = data_path.suffix.lower()
    try:
        if suffix == ".csv":
            df = pd.read_csv(data_path, nrows=5)
        elif suffix == ".parquet":
            df = pd.read_parquet(data_path).head(5)
        elif suffix in {".jsonl", ".ndjson"}:
            df = pd.read_json(data_path, orient="records", lines=True, dtype=False, nrows=5)
        else:
            return ""
    except Exception:  # noqa: BLE001
        return ""
    cols = ", ".join(f"`{c}`" for c in df.columns)
    return f"\nColumns in `{data_path.name}`: {cols}.\n"


def _render_description_md(
    *,
    task_name: str,
    group_column: str,
    response_column: str,
    family: str,
    data_path: Path | None,
) -> str:
    cols_line = _describe_columns(data_path)
    return (
        f"# {task_name}\n\n"
        f"Participants perform the `{task_name}` task. Each trial produces response "
        f"`{response_column}` (family `{family}`), grouped by `{group_column}`.\n"
        f"{cols_line}"
    )


def _render_baseline_seed(contract: str, family: str) -> str:
    if contract == "predictive":
        if family == "bernoulli":
            return (
                '"""Baseline intercept-only rate model."""\n\n'
                "import numpy as np\n\n"
                'PARAMS = {"rate": (0.001, 0.999)}\n\n\n'
                "def predict(params, context):\n"
                "    n = len(next(iter(context.values()))) if context else 0\n"
                '    return np.full(n, params["rate"], dtype=float)\n'
            )
        if family == "poisson":
            return (
                '"""Baseline constant-rate Poisson model."""\n\n'
                "import numpy as np\n\n"
                'PARAMS = {"rate": (0.01, 100.0)}\n\n\n'
                "def predict(params, context):\n"
                "    n = len(next(iter(context.values()))) if context else 0\n"
                '    return np.full(n, params["rate"], dtype=float)\n'
            )
        if family == "negative_binomial":
            return (
                '"""Baseline constant-mean negative binomial model."""\n\n'
                "import numpy as np\n\n"
                'PARAMS = {"mean": (0.01, 100.0)}\n\n\n'
                "def predict(params, context):\n"
                "    n = len(next(iter(context.values()))) if context else 0\n"
                '    return np.full(n, params["mean"], dtype=float)\n'
            )
        if family in {"categorical_varying", "sequential_action"}:
            return (
                '"""Baseline uniform-choice model over available options."""\n\n'
                "import numpy as np\n\n"
                "PARAMS = {}\n\n\n"
                "def _sizes(context):\n"
                '    for key in ("option_sizes", "n_legal", "legal_sizes"):\n'
                "        if key in context:\n"
                "            return np.asarray(context[key], dtype=int)\n"
                '    for key in ("option_sets", "option_set"):\n'
                "        if key in context:\n"
                "            return np.asarray([len(s) for s in context[key]], dtype=int)\n"
                '    raise KeyError("context must provide option_sizes, n_legal, or option_sets")\n\n\n'
                "def predict(params, context):\n"
                "    sizes = _sizes(context)\n"
                "    if not len(sizes):\n"
                "        return np.zeros(0, dtype=float)\n"
                "    return np.concatenate([np.full(int(k), 1.0 / int(k), dtype=float) for k in sizes])\n"
            )
        return (
            '"""Baseline model stub."""\n\n'
            "import numpy as np\n\n"
            'PARAMS = {"bias": (-5.0, 5.0)}\n\n\n'
            "def predict(params, context):\n"
            "    n = len(next(iter(context.values()))) if context else 0\n"
            '    return np.full(n, 1.0 / (1.0 + np.exp(-params["bias"])), dtype=float)\n'
        )
    if contract == "torch_distribution":
        if family == "bernoulli":
            return (
                '"""Baseline constant categorical-binary distribution."""\n\n'
                "import torch\n\n"
                'PARAMS = {"logit": (-5.0, 5.0)}\n\n\n'
                "def predict(params, context):\n"
                "    n = len(next(iter(context.values()))) if context else 0\n"
                '    p = torch.sigmoid(params["logit"])\n'
                "    probs = torch.stack([1.0 - p, p]).expand(n, 2)\n"
                "    return torch.distributions.Categorical(probs=probs)\n"
            )
        if family == "poisson":
            return (
                '"""Baseline constant-rate Poisson distribution."""\n\n'
                "import torch\n\n"
                'PARAMS = {"log_rate": (-3.0, 5.0)}\n\n\n'
                "def predict(params, context):\n"
                "    n = len(next(iter(context.values()))) if context else 0\n"
                '    rate = torch.exp(params["log_rate"]).expand(n)\n'
                "    return torch.distributions.Poisson(rate=rate)\n"
            )
        if family == "negative_binomial":
            return (
                '"""Baseline constant NegativeBinomial distribution."""\n\n'
                "import torch\n\n"
                'PARAMS = {"log_total_count": (-2.0, 5.0), "logit_p": (-5.0, 5.0)}\n\n\n'
                "def predict(params, context):\n"
                "    n = len(next(iter(context.values()))) if context else 0\n"
                '    total_count = torch.exp(params["log_total_count"]).expand(n)\n'
                '    logits = params["logit_p"].expand(n)\n'
                "    return torch.distributions.NegativeBinomial(total_count=total_count, logits=logits)\n"
            )
        return (
            '"""Baseline constant Normal distribution."""\n\n'
            "import torch\n\n"
            'PARAMS = {"loc": (-10.0, 10.0), "scale": (0.05, 10.0)}\n\n\n'
            "def predict(params, context):\n"
            "    n = len(next(iter(context.values()))) if context else 0\n"
            '    return torch.distributions.Normal(params["loc"].expand(n), params["scale"].expand(n))\n'
        )
    # sequential_step
    return (
        '"""Baseline lapse-only step model (uniform over legal actions via harness lapse)."""\n\n'
        "import jax.numpy as jnp\n\n"
        "PARAM_NAMES = []\n"
        "PARAM_BOUNDS = []\n"
        "INITIAL_PARAMS = []\n\n\n"
        "def step_prob(step, values, params, tables):\n"
        "    return jnp.zeros(())\n"
    )


def _render_config_yaml(
    *,
    task_name: str,
    contract: str,
    contract_options: dict[str, Any],
    fitter: str,
    sandbox: bool,
) -> str:
    contract_entry: Any = {"name": contract, **contract_options} if contract_options else contract
    raw = {
        "schema_version": 1,
        "label": "exploratory",
        "run_dir": f"runs/{task_name}",
        "task": "task.py",
        "contract": contract_entry,
        "fitter": {"name": fitter},
        "agent": {"backend": "stub"},
        "rounds": 2,
        "slots": 3,
        "split": {"visible": 0.6, "hidden": 0.2, "lockbox": 0.2, "seed": 1, "lockbox_seed": 0},
        "sandbox": sandbox,
    }
    return yaml.safe_dump(raw, sort_keys=False)


def _write_scaffold(
    dest: Path,
    *,
    task_name: str,
    data_src: Path | None,
    group_column: str,
    response_column: str,
    family: str,
    contract: str,
    contract_options: dict[str, Any],
    fitter: str,
    tabular: bool,
    sandbox: bool,
) -> Path | None:
    """Write the deterministic scaffold files into ``dest`` and return copied data path if any."""
    dest.mkdir(parents=True, exist_ok=True)
    data_dir = dest / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    copied_data: Path | None = None
    if data_src is not None:
        copied_data = data_dir / data_src.name
        if data_src != copied_data.resolve():
            shutil.copyfile(data_src, copied_data)
        data_filename = data_src.name
    else:
        data_filename = "data.csv"

    (dest / "task.py").write_text(
        _render_task_py(
            task_name=task_name,
            group_column=group_column,
            response_column=response_column,
            family=family,
            data_filename=data_filename,
            tabular=tabular,
        ),
        encoding="utf-8",
    )
    (dest / "description.md").write_text(
        _render_description_md(
            task_name=task_name,
            group_column=group_column,
            response_column=response_column,
            family=family,
            data_path=copied_data,
        ),
        encoding="utf-8",
    )
    seed_dir = dest / "seeds" / contract
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "baseline.py").write_text(
        _render_baseline_seed(contract, family),
        encoding="utf-8",
    )
    (dest / "config.yaml").write_text(
        _render_config_yaml(
            task_name=task_name,
            contract=contract,
            contract_options=contract_options,
            fitter=fitter,
            sandbox=sandbox,
        ),
        encoding="utf-8",
    )
    gitignore = dest / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text("runs/\ndata/\n", encoding="utf-8")
    return copied_data


def init_task(
    target: Path,
    *,
    name: str | None = None,
    data: Path | None = None,
    group_column: str = "subject_id",
    response_column: str = "response",
    family: str = "bernoulli",
    contract: str = "predictive",
    fitter: str | None = None,
    tabular: bool = True,
    agent: str | None = None,
    model: str | None = None,
    allow_api_billing: bool = False,
    allow_agent_network_on_macos: bool = False,
    sandbox: bool = True,
    force: bool = False,
    budget_usd: float | None = None,
    max_call_usd: float | None = None,
    backend: AgentBackend | None = None,
) -> Path:
    """Create a task directory scaffold and optionally run an onboarding agent.

    Validates target emptiness (unless ``force=True``), contract/family/fitter
    compatibility, and agent/billing/network policies before creating any files.
    When ``agent`` is given, the agent runs inside an isolated temporary staging
    workspace so ``CliAgentBackend`` artifacts (``agent.jsonl``, ``.home``)
    never pollute ``target.parent``.
    """
    target = Path(target).resolve()
    task_name = name or _sanitize_name(target.name)

    if target.exists():
        if not target.is_dir():
            raise ValueError(f"target {target} exists and is not a directory")
        if any(target.iterdir()) and not force:
            raise ValueError(f"target directory {target} is not empty; pass --force to overwrite")

    if data is not None:
        data_src = Path(data).resolve()
        if not data_src.is_file():
            raise FileNotFoundError(f"data file not found: {data_src}")
    else:
        data_src = None

    contract_obj, contract_options, chosen_fitter = _resolve_contract_and_fitter(contract, family, fitter)

    if agent is not None:
        if backend is None and agent not in _KNOWN_BACKENDS:
            raise ValueError(f"unknown agent backend {agent!r}; known: {sorted(_KNOWN_BACKENDS)}")
        api_billing_policy(agent, allow_api_billing=allow_api_billing)
        require_priced_model(agent, model, budget_usd, max_call_usd=max_call_usd)
        agent_network_policy(agent, allow_agent_network_on_macos=allow_agent_network_on_macos)

    if agent is None:
        _write_scaffold(
            target,
            task_name=task_name,
            data_src=data_src,
            group_column=group_column,
            response_column=response_column,
            family=family,
            contract=contract,
            contract_options=contract_options,
            fitter=chosen_fitter,
            tabular=tabular,
            sandbox=sandbox,
        )
        return target

    try:
        fam_obj = FAMILIES.get(family)
        contract_fragment = contract_obj.prompt_fragment(fam_obj) if fam_obj is not None else ""
    except Exception:  # noqa: BLE001
        contract_fragment = ""

    with tempfile.TemporaryDirectory(prefix="aph-init-") as staging:
        workspace = Path(staging) / "workspace"
        copied_data = _write_scaffold(
            workspace,
            task_name=task_name,
            data_src=data_src,
            group_column=group_column,
            response_column=response_column,
            family=family,
            contract=contract,
            contract_options=contract_options,
            fitter=chosen_fitter,
            tabular=tabular,
            sandbox=sandbox,
        )
        data_info = (
            f"`data/{copied_data.name}` (copied into workspace)"
            if copied_data is not None
            else "none provided yet; check `data/` or add a dataset"
        )
        prompt = init_prompt(
            task_name=task_name,
            target=str(workspace),
            task_mode="TabularTask" if tabular else "BaseTask",
            group_column=group_column,
            response_column=response_column,
            family=family,
            contract=contract,
            fitter=chosen_fitter,
            data_info=data_info,
            contract_fragment=contract_fragment,
        )
        if backend is None:
            if agent == "stub":
                backend = get_backend("stub")
            else:
                backend = get_backend(agent, sandbox=sandbox, allow_api_billing=allow_api_billing)
        outcome = backend.run(
            AgentCall(
                call_id="init",
                prompt=prompt,
                workspace=workspace,
                model_filename="task.py",
                model=model,
                timeout_s=DEFAULT_INIT_TIMEOUT_S,
            )
        )
        if outcome.status == "limit":
            limit = outcome.limit
            raise InfrastructureError(
                f"init agent hit an account limit (waitable={limit.waitable if limit else None}, "
                f"resets_at={limit.resets_at if limit else None})"
            )
        if outcome.status == "error":
            raise InfrastructureError(f"init agent failed: {outcome.detail}")

        shutil.copytree(workspace, target, dirs_exist_ok=True)

    return target
