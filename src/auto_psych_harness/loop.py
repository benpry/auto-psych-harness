"""The inner loop: seed the zoo, run rounds of agent proposals, score the lockbox once.

``run(config)`` does, in order:

1. **Open the run.** First refuse, before writing anything, a budgeted run whose agent model
   has no price or that sets no ``max_call_usd`` (``require_priced_model``) and, on macOS, a real agent without
   ``allow_agent_network_on_macos`` (``agent_network_policy``), an ``opencode`` agent without
   ``agent.allow_api_billing`` (``api_billing_policy``, which also notes a host API key it will not pass on), and a ``torch_distribution`` run whose ``is_discrete``
   contradicts its family's (``TaskError``). Load the task, split its groups into visible, hidden and
   lockbox (``split.py``), check that every response is one the family can
   score for its trial (else ``TaskError``, before any agent runs), and write ``run.json`` (the resolved config, config
   and data hashes, the agent-network record, the copied task files' hashes) and ``split.json``. An existing run directory is resumed, and refused if its
   config, data, code commit or copied task code changed.
2. **Seed the zoo** with the task's seed models for the run's contract,
   through the same gates as candidates. ``seeding_complete.json`` ends it.
   If every seed fails with the same exception type, the task is blamed
   (``InfrastructureError``).
3. **Rounds.** With ``critic.enabled``, the critic stage runs first
   (``critic_stage``): a critic agent writes test statistics, which the
   harness scores against replicates of the incumbent on the visible data
   only (a critic none of whose statistics computed gets one repair call
   with their errors), and the top misfits go into every proposer prompt of
   the round.
   Each slot gets a role from ``cfg.roles`` or ``roles.default_roles``
   (``explore``, ``refine_best``, ``refine_other``, ``simplify``, or custom
   roles). Its agent is called with a fresh workspace (visible data only)
   and the full prompt, saved to ``prompt.md`` first. The candidate goes
   through composable pre-fit and post-fit gates (``gates.py``:
   ``HandSetNumbersGate``, ``FitTrustGate``, ``DuplicateGate``,
   ``AcceptanceGate``); a rejected one gets one repair call with the reason.
   Admission is in slot order. ``round_complete.json`` (with the ranking)
   makes a round immutable.
4. **Finish.** The model chosen by ``selection_rule`` on the hidden split
   (``best``, ``one_se``, or ``penalized``: ``ranking.select_winner``) is
   written to ``final/selection.json``; then every zoo entry is scored on the
   lockbox, once, into ``final/lockbox.json``. Nothing reads those scores to
   select.

**Resume** reads only boundary files: a completed round is skipped; an
unfinished round's zoo entries and ledger lines are dropped and the round is
redone, except that a call whose ``agent.json`` exists is not made again (its
workspace is gated as it stands).

**Model code never runs here.** Validation, fitting and prediction run in a
model worker (``worker.py``): it fits on the visible rows first, and only
then receives the held-out contexts (without responses), for which it may
return numbers only. This process computes the in-sample log-likelihood and
scores the held-out predictions.

**Failures.** A model's failure rejects the candidate (``attribution.py``).
Anything else, including an agent outcome of ``limit`` or ``error``, raises
``InfrastructureError`` and leaves the round unrecorded.

With ``parallel_slots`` a round's slots run in threads against a
start-of-round snapshot of the zoo and ledger; admission (with zoo-dependent
gates—``DuplicateGate`` and ``AcceptanceGate``—rerun against the live zoo)
stays in slot order.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import shutil
import tempfile
import threading
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

import numpy as np

from auto_psych_harness.agents import AgentBackend, AgentCall, AgentOutcome, get_backend
from auto_psych_harness.cache import FitCache, fit_cache_key
from auto_psych_harness.complexity import CodeComplexity, try_measure_complexity
from auto_psych_harness.config import CRITIC_ALPHA, RunConfig
from auto_psych_harness.contracts import get_contract
from auto_psych_harness.critic import (
    MAX_STATS,
    CriticReport,
    evaluate_statistics,
    prepare_critic_workspace,
    render_critiques_md,
)
from auto_psych_harness.critic.ppc import critic_frames, replicate_responses, replicate_responses_torch
from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import ContractViolation, InfrastructureError, TaskError
from auto_psych_harness.families import get_family, log_posterior_predictive
from auto_psych_harness.fitting import FitResult, assess, get_fitter
from auto_psych_harness.gates import (
    GateContext,
    default_post_fit_gates,
    default_pre_fit_gates,
    run_gates,
    zoo_post_fit_gates,
)
from auto_psych_harness.ledger import Ledger
from auto_psych_harness.modelfile import ModelFile, read_model_file
from auto_psych_harness.prompts import (
    critic_prompt,
    critic_repair_prompt,
    ledger_digest,
    misfit_summary,
    proposer_prompt,
    role_brief,
    zoo_table,
)
from auto_psych_harness.ranking import ComplexityPenaltyConfig, RankRow, rank, select_winner
from auto_psych_harness.records import SCHEMA_VERSION, read_json, write_json, write_table, write_text_atomic
from auto_psych_harness.roles import Role, default_roles
from auto_psych_harness.runlog import RunLog
from auto_psych_harness.runtime.provenance import code_commit
from auto_psych_harness.runtime.sandbox import agent_network_policy, api_billing_policy
from auto_psych_harness.runtime.spend import ModelPrice, SpendTracker, require_priced_model
from auto_psych_harness.split import assign_splits
from auto_psych_harness.task import copy_task_code, load_task, model_data, reveal_steps
from auto_psych_harness.worker import FitJob, run_job
from auto_psych_harness.zoo import Zoo, ZooEntry

SEED_PREFIX = "seed__"
SELECTION_RULE = "highest summed log-likelihood on the hidden split"
UNFINISHED = "the model's evaluation did not finish: the run stopped while gating it"
UNFINISHED_TYPE = "Unfinished"
MAX_ATTEMPTS = 2   # evaluations of one model that may start; after that, an unfinished one is final
LOCKBOX_UNFINISHED = (f"lockbox unscored (model failure): its lockbox job did not finish in "
                      f"{MAX_ATTEMPTS} attempts")


def slot_roles(n_slots: int) -> list[str]:
    """Roles for a round's slots, in slot order: ``explore`` for all but the
    last two, then ``refine_best`` and ``refine_other``; one slot only
    explores, two explore and refine the best."""
    return [role.name for role in default_roles(n_slots)]


def derived_seed(seed: int, entry_id: str) -> int:
    """A fit's seed, from the run's seed and the entry id."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{entry_id}".encode()).digest()[:4], "little")


def _write_replicates_npz(path: Path, incumbent: str, responses: np.ndarray) -> None:
    """Write vector/tensor critic replicates atomically without pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        with partial.open("wb") as f:
            np.savez_compressed(
                f,
                schema_version=np.int64(SCHEMA_VERSION),
                incumbent=np.asarray(incumbent),
                responses=responses,
            )
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _read_replicates_npz(path: Path) -> np.ndarray:
    """Read critic replicates written by :func:`_write_replicates_npz`."""
    with np.load(path, allow_pickle=False) as data:
        if "schema_version" not in data:
            raise ValueError(f"{path}: expected replicates.npz with schema_version {SCHEMA_VERSION}, got none")
        version_found = int(data["schema_version"])
        if version_found != SCHEMA_VERSION:
            raise ValueError(
                f"{path}: expected replicates.npz with schema_version {SCHEMA_VERSION}, got {version_found!r}"
            )
        return np.asarray(data["responses"])


def validate_responses(task: Any, family: Any, rows: dict, visible_data: ModelData, steps: dict) -> None:
    """Raise ``TaskError`` unless every response is one the family can score
    for its trial (``valid_responses``), sized as the scorer sizes it: from the
    visible context, or from each held-out reveal step's."""
    bad, total = [], 0
    for split, part in rows.items():
        if split == "visible":
            sizes = np.asarray(family.prediction_sizes(visible_data.context, len(part)), dtype=int)
        else:
            sizes = np.zeros(len(part), dtype=int)
            for step in steps[split]:
                sizes[step.index] = family.prediction_sizes(step.context, step.n)
        y = part[task.response_column].to_numpy()
        ok = np.asarray(family.valid_responses(y, sizes), dtype=bool)
        bad += list(zip(part[task.group_column].to_numpy()[~ok], y[~ok]))
        total += len(part)
    if bad:
        examples = ", ".join(f"{value!r} in {task.group_column} {group}" for group, value in bad[:5])
        raise TaskError(
            f"{task.name}: {len(bad)} of {total} trials have a {task.response_column} that the "
            f"{family.name} family cannot score for their context (for example {examples}); "
            f"drop such trials in the task's load_data()")


@dataclass(frozen=True)
class Evaluation:
    """A candidate's gate outcome. ``fit`` is set when the fit ran.
    ``reason`` reaches agents (ledger digest, repair prompt) and never
    describes held-out rows; ``detail`` is for the harness only (the ledger
    and ``evaluation.json``, which no agent reads)."""

    admitted: bool
    reason: str
    hypothesis: str
    fit: FitResult | None = None
    detail: str = ""
    error_type: str | None = None   # the exception class, when model code raised
    source: bytes | None = None     # the model file's bytes, as read once and evaluated
    attempts: int = 1               # evaluations started, counting runs that stopped mid-way
    complexity: CodeComplexity | None = None

    def to_record(self) -> dict:
        return {
            "admitted": self.admitted,
            "reason": self.reason,
            "detail": self.detail,
            "error_type": self.error_type,
            "attempts": self.attempts,
            "hypothesis": self.hypothesis,
            "heldout_score": self.fit.score if self.fit else None,
            "complexity": self.complexity.to_record() if self.complexity is not None else None,
        }


@dataclass(frozen=True)
class _RoundSnapshot:
    """Immutable start-of-round view of the zoo and ledger for parallel slots."""

    fits: dict[str, FitResult]
    complexities: dict[str, CodeComplexity]
    ranking: list[RankRow]
    hypotheses: dict[str, str]
    params: dict[str, dict[str, float]]
    ledger_entries: list[dict]
    zoo_entries: list[tuple[str, Path]]


class Run:
    """One run directory and everything needed to work in it."""

    critique = ""   # the current round's misfit section for proposer prompts (``critic_stage``)

    def __init__(self, cfg: RunConfig, backend: AgentBackend | None) -> None:
        self.cfg = cfg
        self.dir = Path(cfg.run_dir)
        # Refuse before anything is written: a budget needs a priced model (fail closed), on
        # macOS a real agent's shell has the network unless the config opts in, and opencode
        # needs the API-billing opt-in.
        prices = {model: ModelPrice(**price) for model, price in cfg.prices.items()}
        require_priced_model(cfg.agent.backend, cfg.agent.model, cfg.budget_usd, prices,
                             max_call_usd=cfg.max_call_usd)
        api_billing_policy(cfg.agent.backend, allow_api_billing=cfg.agent.allow_api_billing,
                           extra_args=cfg.agent.options.get("extra_args", ()))
        self.agent_network = agent_network_policy(
            cfg.agent.backend, allow_agent_network_on_macos=cfg.allow_agent_network_on_macos)
        self.task = load_task(cfg.task, options=cfg.task_options)
        # Workers and workspaces get this copy of the task's code, never the task directory.
        self.task_code = copy_task_code(cfg.task, Path(tempfile.mkdtemp(prefix="aph-task-code-")),
                                        family=self.task.family)
        weakref.finalize(self, shutil.rmtree, self.task_code.dir, True)
        self.task_code_hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                 for f in sorted(self.task_code.dir.iterdir())}
        self.contract = get_contract(cfg.contract, **cfg.contract_options)
        self.family = get_family(self.task.family)
        if hasattr(self.contract, "run_is_discrete"):  # torch_distribution: run and family must agree (TaskError)
            self.contract.run_is_discrete(self.family)
        self.predictive_draws = get_fitter(cfg.fitter.name, **cfg.fitter.options).predictive_draws
        if backend is not None:
            self.backend = backend
        else:
            agent_opts = dict(cfg.agent.options)
            if cfg.agent.backend != "stub":
                agent_opts.setdefault("sandbox", cfg.sandbox)
                agent_opts.setdefault("blocked_paths", (cfg.task.parent, self.dir))
                agent_opts["allow_api_billing"] = cfg.agent.allow_api_billing  # only agent.allow_api_billing opts in
            self.backend = get_backend(cfg.agent.backend, **agent_opts)
        self.zoo = Zoo(self.dir / "zoo")
        self.ledger = Ledger(self.dir / "ledger.jsonl")
        self.run_log = RunLog(self.dir / "run.log")
        self.spend = SpendTracker(self.dir, prices=prices)
        self.cache = FitCache(self.dir / "fit_cache") if cfg.fit_cache else None
        self._spend_lock = threading.Condition()  # guards spend records and in-flight reservations
        self._inflight_calls = 0
        self._tls = threading.local()
        self._open()

    # -- opening -----------------------------------------------------------

    def _open(self) -> None:
        df = self.task.load_data()
        data_hash = hashlib.sha256(df.to_json(orient="records").encode()).hexdigest()
        try:
            assignment = assign_splits(df, self.task.group_column, self.cfg.split)
        except ValueError as exc:
            raise TaskError(f"{self.task.name}: {exc}") from exc
        self.data_hash = data_hash
        self.split_json_hash = hashlib.sha256(
            json.dumps(assignment, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        groups = df[self.task.group_column].astype(str)
        which = groups.map(assignment)
        rows = {s: df[which == s].reset_index(drop=True) for s in ("visible", "hidden", "lockbox")}
        self.visible_rows = rows["visible"]
        prepare = getattr(self.task, "prepare_visible", None)
        if callable(prepare):
            prepare(rows["visible"].copy())
        self.steps = {s: reveal_steps(self.task, rows[s]) for s in ("hidden", "lockbox")}
        # Held-out contexts exist only in the reveal steps; held-out ModelData carry responses and groups.
        self.data = {"visible": model_data(self.task, rows["visible"]),
                     **{s: ModelData(None, rows[s][self.task.response_column].to_numpy(),
                                     rows[s][self.task.group_column].astype(str).to_numpy(dtype=object))
                        for s in self.steps}}
        self._check_responses(rows)
        if hasattr(self.contract, "check_dist_elements"):  # torch_distribution: TaskError if no reply could fit
            self.contract.check_dist_elements(self.family, self.data, self.predictive_draws)
        manifest_path = self.dir / "run.json"
        current_commit = code_commit()
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            if manifest["config_hash"] != self.cfg.config_hash:
                raise ValueError(f"{self.dir} was started under a different config; use a new run_dir")
            if manifest["data_hash"] != data_hash:
                raise ValueError(f"{self.dir} was started on different data; use a new run_dir")
            if manifest.get("code_commit") != current_commit:
                raise ValueError(
                    f"{self.dir} was started under a different code commit "
                    f"({manifest.get('code_commit')!r} != {current_commit!r}); use a new run_dir"
                )
            if manifest.get("task_code") != self.task_code_hashes:
                raise ValueError(f"{self.dir} was started under different task code; use a new run_dir")
            self._snapshot_provenance()
            roles_note = f" roles={[r.name for r in self.cfg.roles]}" if self.cfg.roles is not None else ""
            acc_note = (
                f" acceptance={self.cfg.acceptance.policy}"
                if self.cfg.acceptance.policy != "all_valid"
                else ""
            )
            rule_note = f" rule={self.cfg.selection_rule}" if self.cfg.selection_rule != "best" else ""
            self.run_log.log(
                f"run resumed label={self.cfg.label} task={self.task.name} contract={self.contract.name} "
                f"fitter={self.cfg.fitter.name} split_sizes={manifest['split_sizes']}"
                f"{roles_note}{acc_note}{rule_note}"
            )
        else:
            split_sizes = {s: sum(v == s for v in assignment.values()) for s in ("visible", "hidden", "lockbox")}
            write_json(self.dir / "split.json", {"groups": assignment})
            write_json(manifest_path, {
                "label": self.cfg.label,
                "config": self.cfg.to_record(),
                "config_hash": self.cfg.config_hash,
                "data_hash": data_hash,
                "code_commit": current_commit,
                "task": self.task.name,
                "task_options": dict(self.cfg.task_options),
                "contract": self.contract.name,
                "family": self.task.family,
                "fitter": self.cfg.fitter.name,
                "predictive_draws": self.predictive_draws,
                "split_sizes": split_sizes,
                "harness_version": version("auto-psych-harness"),
                "spend": self.spend.summary(),
                "agent_network": self.agent_network,
                "task_code": self.task_code_hashes,
            })
            self._snapshot_provenance()
            roles_note = f" roles={[r.name for r in self.cfg.roles]}" if self.cfg.roles is not None else ""
            acc_note = (
                f" acceptance={self.cfg.acceptance.policy}"
                if self.cfg.acceptance.policy != "all_valid"
                else ""
            )
            rule_note = f" rule={self.cfg.selection_rule}" if self.cfg.selection_rule != "best" else ""
            self.run_log.log(
                f"run opened label={self.cfg.label} task={self.task.name} contract={self.contract.name} "
                f"fitter={self.cfg.fitter.name} split_sizes={split_sizes}"
                f"{roles_note}{acc_note}{rule_note}"
            )

    def _snapshot_provenance(self) -> None:
        """Write ``task.md`` and ``config.yaml`` provenance snapshots if not already present."""
        task_md = self.dir / "task.md"
        if not task_md.exists():
            write_text_atomic(task_md, self.task.description())
        cfg_snap = self.dir / "config.yaml"
        if (
            not cfg_snap.exists()
            and self.cfg.config_source_path is not None
            and Path(self.cfg.config_source_path).is_file()
        ):
            write_text_atomic(cfg_snap, Path(self.cfg.config_source_path).read_text(encoding="utf-8"))

    def _check_responses(self, rows: dict) -> None:
        validate_responses(self.task, self.family, rows, self.data["visible"], self.steps)

    # -- gates -------------------------------------------------------------

    def _run_job(self, model_path: Path, entry_id: str, split: str, draws: dict | None = None,
                 model_file: ModelFile | None = None, steps: list | None = None) -> dict:
        """Run the model in a worker that gets the visible rows and then the
        ``split``'s trials step by step (``reveal_steps``), never a response
        of a trial it has yet to predict. Candidates get
        ``model_timeout_s``; seeds are never time-limited. Raises
        ``InfrastructureError`` only if the worker fails before loading the
        model; anything later comes back as a model failure. With ``draws``
        (the lockbox, the critic's replicates) the worker predicts at those
        instead of fitting. ``steps`` stands in for the split's reveal steps
        (the visible trials', for the critic)."""
        held_out = self.data[split]
        return run_job(FitJob(
            model_path=str(model_path), contract=self.contract.name,
            contract_options=dict(self.cfg.contract_options), family=self.task.family,
            fitter=self.cfg.fitter.name, fitter_options=dict(self.cfg.fitter.options),
            seed=derived_seed(self.cfg.split.seed, entry_id), train=self.data["visible"],
            predict={split: self.steps[split] if steps is None else steps}, draws=draws, model_file=model_file,
        ), timeout_s=None if entry_id.startswith(SEED_PREFIX) else self.cfg.model_timeout_s,
            sandbox=self.cfg.sandbox, blocked_paths=(self.cfg.task.parent, self.dir), task_code=self.task_code)

    def _held_out_loglik(self, result: dict, split: str) -> np.ndarray:
        """Score the worker's predictions (or reconstructed distributions) for
        ``split`` here, where the responses are: each trial's log posterior
        predictive over the job's draws, the same way for hidden and lockbox
        trials."""
        if "distributions" in result:
            from auto_psych_harness.contracts.torch_distribution import log_posterior_predictive_torch

            y_raw = self.data[split].y
            y_arr = (
                self.family.stack_responses(y_raw)
                if hasattr(self.family, "stack_responses")
                else np.asarray(y_raw, dtype=np.float64)
            )
            pointwise = np.empty(len(y_arr), dtype=np.float64)
            for step_index, dists in result["distributions"][split]:
                pointwise[step_index] = log_posterior_predictive_torch(dists, y_arr[step_index])
            return pointwise
        return log_posterior_predictive(self.family, self.data[split].y, result["predictions"][split],
                                        result["sizes"][split], result["draws"])

    def evaluate(self, model_path: Path, entry_id: str) -> Evaluation:
        """Gate one model file: it is a readable regular file
        (``modelfile.py``), has no hand-set numbers (with ``no_hand_set_numbers``;
        agents' candidates only, never seeds), meets the contract, fits to a
        trusted and finite held-out log-likelihood, and duplicates no zoo
        entry. Its bytes are
        read once; the same bytes go to the worker and, if admitted, to the
        zoo (``Evaluation.source``). Model code runs only in the worker
        (``worker.py``); the held-out responses never leave this process.
        Raises ``InfrastructureError`` for failures not the model's."""
        try:
            model_file = read_model_file(model_path, self.contract)
        except ContractViolation as exc:
            return Evaluation(False, str(exc), "", detail=str(exc), error_type="ModelFile")
        return replace(self._gate(model_path, entry_id, model_file), source=model_file.source)

    def _gate(self, model_path: Path, entry_id: str, model_file: ModelFile) -> Evaluation:
        hypothesis = model_file.docstring
        is_seed = entry_id.startswith(SEED_PREFIX)
        complexity: CodeComplexity | None = None
        try:
            text: str | None = model_file.source.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        if text is not None and model_file.param_names is not None:
            complexity = try_measure_complexity(text, n_params=len(model_file.param_names))
        pre_ctx = GateContext(
            model_file=model_file,
            source=text,
            complexity=complexity,
            is_seed=is_seed,
            config=self.cfg,
        )
        pre_res = run_gates(default_pre_fit_gates(self.cfg), pre_ctx)
        if not pre_res.passed:
            return Evaluation(
                False,
                pre_res.reason,
                hypothesis,
                detail=pre_res.detail,
                error_type=pre_res.error_type,
                complexity=complexity,
            )

        seed = derived_seed(self.cfg.split.seed, entry_id)
        cache_key: str | None = None
        cached = None
        if self.cache is not None:
            cache_key = fit_cache_key(
                model_source=model_file.source,
                data_hash=self.data_hash,
                split_json_hash=self.split_json_hash,
                contract=self.contract.name,
                contract_options=self.cfg.contract_options,
                family=self.task.family,
                fitter=self.cfg.fitter.name,
                fitter_options=self.cfg.fitter.options,
                seed=seed,
                task_code=self.task_code_hashes,
            )
            cached = self.cache.get(cache_key)

        fit_detail = ""
        if cached is not None:
            fit = cached.fit
        else:
            result = self._run_job(model_path, entry_id, "hidden", model_file=model_file)
            if result["status"] == "model_failure":
                return Evaluation(
                    False,
                    result["reason"],
                    hypothesis,
                    detail=result["detail"],
                    error_type=result.get("error_type"),
                    complexity=complexity,
                )
            try:
                pointwise = self._held_out_loglik(result, "hidden")
            except ContractViolation as exc:
                return Evaluation(
                    False,
                    "its predictions for held-out trials are invalid",
                    hypothesis,
                    detail=str(exc),
                    complexity=complexity,
                )
            is_discrete = bool(result.get("is_discrete", getattr(self.family, "is_discrete", True)))
            trusted, why, fit_detail = assess(
                result["train_loglik"], result["converged"], result["note"], pointwise, is_discrete=is_discrete
            )
            hidden = self.data["hidden"]
            fit = FitResult(
                params={k: float(v) for k, v in result["params"].items()},
                draws=result["draws"],
                train_loglik=float(result["train_loglik"]),
                heldout_pointwise=pointwise,
                heldout_groups=hidden.groups,
                converged=result["converged"],
                trusted=trusted,
                reason=why,
                wall_time_s=float(result["wall_time_s"]),
                fitter=self.cfg.fitter.name,
            )
            if fit.trusted and self.cache is not None and cache_key is not None:
                self.cache.put(cache_key, fit, is_discrete=is_discrete)

        snapshot = getattr(self._tls, "snapshot", None)
        if snapshot is not None:
            zoo_fits = snapshot.fits
            zoo_complexities = snapshot.complexities
            ranking = snapshot.ranking
        else:
            zoo_fits = self.zoo.fits()
            zoo_complexities = self.zoo.complexities()
            ranking = rank(zoo_fits, zoo_complexities, penalty=self._active_penalty()) if zoo_fits else []
        incumbent = ranking[0].entry_id if ranking else None
        post_ctx = GateContext(
            model_file=model_file,
            source=text,
            complexity=complexity,
            fit=fit,
            zoo_fits=zoo_fits,
            zoo_complexities=zoo_complexities,
            ranking=ranking,
            incumbent=incumbent,
            is_seed=is_seed,
            config=self.cfg,
            fit_detail=fit_detail,
        )
        post_res = run_gates(default_post_fit_gates(self.cfg), post_ctx)
        if not post_res.passed:
            return Evaluation(
                False,
                post_res.reason,
                hypothesis,
                fit,
                detail=post_res.detail,
                error_type=post_res.error_type,
                complexity=complexity,
            )
        return Evaluation(True, "", hypothesis, fit, complexity=complexity)

    def _settle(self, ev: Evaluation, entry_id: str, where: dict) -> None:
        """Admit or reject: record the zoo entry (if admitted, from the bytes
        that were evaluated), then the ledger line."""
        if ev.admitted:
            origin = {**where, "hypothesis": ev.hypothesis}
            if ev.complexity is not None:
                origin["complexity"] = ev.complexity.to_record()
            self.zoo.record(entry_id, ev.source, ev.fit, origin)
        self.ledger.append({
            **where,
            "outcome": "admitted" if ev.admitted else "rejected",
            "attempts": ev.attempts,
            "failure": None if ev.admitted else "model",
            "reason": ev.reason,
            "detail": ev.detail,
            "hypothesis": ev.hypothesis,
            "entry_id": entry_id if ev.admitted else None,
            "heldout_score": ev.fit.score if ev.fit else None,
            "complexity": ev.complexity.to_record() if ev.complexity is not None else None,
        })
        if where.get("role") == "seed":
            if ev.admitted:
                self.run_log.log(f"seed {entry_id} admitted score={ev.fit.score:.2f}")
            else:
                self.run_log.log(f"seed {entry_id} rejected reason={ev.reason}")
        else:
            attempt = where.get("attempt", "initial")
            role_name = where.get("role")
            role_str = f" role={role_name}" if role_name else ""
            if ev.admitted:
                self.run_log.log(
                    f"{where['call_id']} ({attempt}) admitted entry={entry_id}{role_str} score={ev.fit.score:.2f}"
                )
            else:
                gate_str = f" gate={ev.error_type}" if ev.error_type else ""
                score_str = f" score={ev.fit.score:.2f}" if ev.fit else ""
                self.run_log.log(
                    f"{where['call_id']} ({attempt}) rejected{role_str}{gate_str}{score_str} reason={ev.reason}"
                )

    # -- seeding -----------------------------------------------------------

    def seed_zoo(self) -> None:
        """Admit the task's seeds through the candidates' gates, except the
        hand-set-numbers gate (seeds are human-written). If every seed
        fails with the same exception type, the likelier culprit is the task
        (a context missing a key, say), so that raises ``InfrastructureError``.
        Each seed's evaluation is marked in ``seeding/`` while it runs, with
        the attempt count; a seed whose evaluation has started
        ``MAX_ATTEMPTS`` times without finishing raises
        ``InfrastructureError`` (seeds are trusted, so it is not rejected)."""
        done = self.dir / "seeding_complete.json"
        if done.exists():
            return
        self.zoo.drop_from_round(0)
        self.ledger.drop_from_round(0)
        seeds = self.task.seed_models(self.contract.name)
        error_types = []
        for name, path in sorted(seeds.items()):
            entry_id = f"{SEED_PREFIX}{name}"
            marker = self.dir / "seeding" / f"{entry_id}.evaluating.json"
            started = read_json(marker)["attempts"] if marker.exists() else 0
            if started >= MAX_ATTEMPTS:
                raise InfrastructureError(
                    f"{entry_id}'s evaluation did not finish in {started} attempts; a seed is trusted, so "
                    f"check the task, the seed and the machine (remove {marker} to try again)")
            write_json(marker, {"entry_id": entry_id, "attempts": started + 1})
            try:
                ev = replace(self.evaluate(Path(path).resolve(), entry_id), attempts=started + 1)
            except InfrastructureError:
                marker.unlink()
                raise
            marker.unlink()
            self._settle(ev, entry_id, {"round": 0, "call_id": entry_id, "role": "seed", "lens": None})
            error_types.append(None if ev.admitted else ev.error_type)
        if error_types and len(set(error_types)) == 1 and error_types[0] is not None:
            raise InfrastructureError(
                f"every seed failed with {error_types[0]}; check the task's context and data "
                f"(reasons in {self.ledger.path})")
        if not self.zoo.entries():
            raise ValueError(f"no seed model for contract {self.contract.name!r} was admitted; see the ledger")
        admitted_seeds = [e.entry_id for e in self.zoo.entries()]
        write_json(done, {"admitted": admitted_seeds})
        self.run_log.log(f"seeding complete admitted={len(admitted_seeds)}")

    # -- rounds ------------------------------------------------------------

    def _active_penalty(self) -> ComplexityPenaltyConfig | None:
        if self.cfg.complexity_penalty.is_active or self.cfg.selection_rule == "penalized":
            return self.cfg.complexity_penalty
        return None

    def _round_snapshot(self) -> _RoundSnapshot:
        entries = self.zoo.entries()
        fits = {e.entry_id: e.fit() for e in entries}
        complexities = self.zoo.complexities()
        ranking = rank(fits, complexities, penalty=self._active_penalty())
        hypotheses = {e.entry_id: e.origin()["hypothesis"] for e in entries}
        params = {k: f.params for k, f in fits.items()}
        return _RoundSnapshot(
            fits=fits,
            complexities=complexities,
            ranking=ranking,
            hypotheses=hypotheses,
            params=params,
            ledger_entries=self.ledger.entries(),
            zoo_entries=[(e.entry_id, e.model_path) for e in entries],
        )

    def run_round(self, r: int) -> None:
        rdir = self.dir / "rounds" / f"round_{r:03d}"
        if (rdir / "round_complete.json").exists():
            return
        self.zoo.drop_from_round(r)
        self.ledger.drop_from_round(r)
        snapshot = self._round_snapshot()
        ranking = snapshot.ranking
        self.critique = self.critic_stage(r, ranking[0].entry_id) if self.cfg.critic.enabled else ""
        roles = list(self.cfg.roles) if self.cfg.roles is not None else default_roles(self.cfg.slots)
        n_lens = sum(1 for role in roles if role.target_policy == "lens")
        lenses = list(self.task.lenses)
        specs: list[tuple[int, Role, str | None, str | None]] = []
        lens_idx = 0
        for s, role in enumerate(roles):
            target = None
            lens = None
            if role.target_policy == "lens":
                if lenses:
                    lens = lenses[((r - 1) * n_lens + lens_idx) % len(lenses)]
                lens_idx += 1
            elif role.target_policy == "best":
                target = ranking[0].entry_id
            elif role.target_policy == "other":
                others = ranking[1:] or ranking
                target = others[(r - 1) % len(others)].entry_id
            specs.append((s, role, target, lens))

        if self.cfg.parallel_slots and self.cfg.slots > 1:
            with ThreadPoolExecutor(max_workers=self.cfg.slots) as pool:
                futures = [
                    pool.submit(self._execute_slot_parallel, r, s, role, target, lens, snapshot)
                    for s, role, target, lens in specs
                ]
                for (s, _, _, _), future in zip(specs, futures):
                    where, assignment, ev_initial, ev_repair = future.result()
                    self._admit_parallel_slot(r, s, where, assignment, ev_initial, ev_repair)
        else:
            for s, role, target, lens in specs:
                self._run_slot(r, s, role, target, lens)

        final = rank(self.zoo.fits(), self.zoo.complexities(), penalty=self._active_penalty())
        round_lines = [e for e in self.ledger.entries() if e["round"] == r]
        admitted = [e["entry_id"] for e in round_lines if e["outcome"] == "admitted"]
        rejected = [e["call_id"] for e in round_lines if e["outcome"] == "rejected"]
        write_json(rdir / "round_complete.json", {
            "round": r,
            "incumbent_before": ranking[0].entry_id,
            "incumbent_after": final[0].entry_id,
            "admitted": admitted,
            "rejected": rejected,
            "ranking": [row.to_record() for row in final],
        })
        penalty_str = (
            f" penalized_score={final[0].penalized_score:.2f}"
            if final[0].penalized_score is not None
            else ""
        )
        self.run_log.log(
            f"round {r:03d} complete leader={final[0].entry_id} score={final[0].score:.2f}{penalty_str} "
            f"admitted={len(admitted)} rejected={len(rejected)}"
        )

    # -- the critic --------------------------------------------------------

    def critic_stage(self, r: int, incumbent: str) -> str:
        """The critic stage before round ``r``'s slots, in ``rounds/round_RRR/critic/``.
        Returns the misfit section for the round's proposer prompts (``misfit_summary``), or
        ``""``.

        1. A model worker predicts the visible trials at the incumbent's stored draws (its fit
           to the visible data), and ``n_replicates`` datasets are simulated from those
           predictions (``replicates.json`` for scalar responses or ``replicates.npz`` for
           vector/tensor responses; ``_visible_replicates``).
        2. The critic agent gets a workspace with the visible data, the replicates, the last
           scored critique's statistics and report, failed or not (``prepare_critic_workspace``,
           ``_previous_critique``), and a prompt
           with the incumbent's hypothesis and fitted parameters. It writes ``stat_*.py``.
        3. The harness scores them in sandboxed workers against the visible data, the
           replicates and whole-group bootstraps of the visible data (``evaluate_statistics``).
        4. If no statistic could be computed (none written, or every one errored), the critic
           gets one repair call, ``round_RRR/critic/repair`` (prompt and ``agent.json`` in
           ``critic/repair/``), in the same workspace, under the budget like any call: its
           prompt gives each statistic's name and error and the rules a statistic must meet,
           then the original prompt (``critic_repair_prompt``). Its statistics are then scored
           as in step 3. The first scoring's outcome is kept in ``before_repair.json`` while
           the repair runs, and in ``critic.json`` as ``before_repair``.

        No step reads hidden or lockbox data. ``critic.json`` ends the stage: ``ok`` (with the
        report; at least one statistic computed), ``failed`` (the incumbent could not predict,
        the critic broke the statistic contract, or no statistic could be computed, even after
        the repair: none written or every one errored, with the report kept) or ``unfinished``.
        Only ``ok`` reaches the proposer prompts. On resume an agent call is not made again once
        its ``agent.json`` exists, so its cost is charged once; steps 1, 3 and 4's scoring run
        model or critic code under attempt markers, so a step interrupted once runs again, and
        one interrupted ``MAX_ATTEMPTS`` times gives up the critic for this round."""
        cdir = self.dir / "rounds" / f"round_{r:03d}" / "critic"
        ran_critic = not (cdir / "critic.json").exists()
        if ran_critic:
            self.run_log.log(f"round {r:03d} critic started incumbent={incumbent}")
            write_json(cdir / "critic.json", {"round": r, "incumbent": incumbent, **self._critique(r, cdir, incumbent)})
            for marker in ("replicating.json", "evaluating.json", "repair/evaluating.json", "before_repair.json"):
                (cdir / marker).unlink(missing_ok=True)
        record = read_json(cdir / "critic.json")
        if ran_critic:
            if record["status"] == "ok":
                report = CriticReport.from_record(record["report"])
                sig = [res.name for res in report.results if res.significant]
                n_failed = sum(1 for res in report.results if res.error)
                misfits = f" misfits={sig}" if sig else ""
                self.run_log.log(
                    f"round {r:03d} critic ok stats={len(report.results)} "
                    f"computed={len(report.results) - n_failed} failed={n_failed} significant={len(sig)}{misfits}"
                )
            else:
                self.run_log.log(
                    f"round {r:03d} critic {record['status']} reason={record.get('reason', '')}"
                )
        if record["status"] != "ok":
            return ""
        return misfit_summary(CriticReport.from_record(record["report"]), incumbent=incumbent,
                              top=self.cfg.critic.top_misfits)

    def _critique(self, r: int, cdir: Path, incumbent: str) -> dict:
        """The critic stage's outcome record (see ``critic_stage``)."""
        entry = self.zoo.get(incumbent)
        replicates_json = cdir / "replicates.json"
        replicates_npz = cdir / "replicates.npz"
        if not replicates_json.exists() and not replicates_npz.exists():
            replicates, attempts = self._marked(cdir / "replicating.json", lambda: self._visible_replicates(entry, r))
            if replicates is None:
                return {"status": "unfinished", "attempts": attempts,
                        "reason": f"simulating the incumbent's replicates did not finish in {attempts} attempts"}
            if isinstance(replicates, str):
                return {"status": "failed", "attempts": attempts, "reason": replicates}
            if replicates.ndim > 2:
                _write_replicates_npz(replicates_npz, incumbent, replicates)
            else:
                write_json(replicates_json, {"incumbent": incumbent, "responses": replicates.tolist()})
            (cdir / "replicating.json").unlink()
        replicates_arr = (
            _read_replicates_npz(replicates_npz)
            if replicates_npz.exists()
            else np.asarray(read_json(replicates_json)["responses"])
        )
        human, frames = critic_frames(self.task, self.visible_rows, replicates_arr)
        workspace = cdir / "workspace"
        if not (cdir / "agent.json").exists():
            self._call_critic(r, cdir, workspace, entry, human, frames)
        before_repair = cdir / "before_repair.json"
        if before_repair.exists():   # resumed during the repair: the first scoring is recorded
            outcome = read_json(before_repair)
        else:
            outcome = self._score_critique(cdir / "evaluating.json", cdir, workspace, human, frames, r)
        if not (outcome["status"] == "failed" and "report" in outcome):   # only "nothing computed" is repaired
            return outcome
        write_json(before_repair, outcome)
        (cdir / "evaluating.json").unlink(missing_ok=True)
        rdir = cdir / "repair"
        if not (rdir / "agent.json").exists():
            prompt = critic_repair_prompt(
                report=CriticReport.from_record(outcome["report"]), per_stat_timeout_s=self.cfg.critic.per_stat_timeout_s,
                n_bootstrap=self.cfg.critic.n_bootstrap, n_replicates=self.cfg.critic.n_replicates,
                original=(cdir / "prompt.md").read_text(encoding="utf-8"))
            agent = self._critic_agent(f"round_{r:03d}/critic/repair", rdir, workspace, prompt)
            self.run_log.log(f"round {r:03d} critic repair agent_status={agent.status} reason={outcome['reason']}")
        return {**self._score_critique(rdir / "evaluating.json", cdir, workspace, human, frames, r),
                "before_repair": outcome}

    def _score_critique(self, marker: Path, cdir: Path, workspace: Path, human: Any, frames: list, r: int) -> dict:
        """Score the statistics in ``workspace`` under the attempt ``marker`` and write
        ``critiques.md``; the outcome record of one scoring, the first or the repair's (see
        ``critic_stage``). It is ``failed`` with the report only when no statistic was computed."""
        n_stats = len(list(workspace.glob("stat_*.py")))
        if n_stats > MAX_STATS:
            return {"status": "failed", "attempts": 0,
                    "reason": f"the critic wrote {n_stats} statistics; at most {MAX_STATS} are allowed"}
        report, attempts = self._marked(marker, lambda: self._evaluate_critic(workspace, human, frames, r))
        if report is None:
            return {"status": "unfinished", "attempts": attempts,
                    "reason": f"scoring the critic's statistics did not finish in {attempts} attempts"}
        if isinstance(report, str):
            return {"status": "failed", "attempts": attempts, "reason": report}
        write_text_atomic(cdir / "critiques.md", render_critiques_md(report))
        scored = {"attempts": attempts, "report": report.to_record()}
        if not report.results:
            return {"status": "failed", "reason": "the critic wrote no statistics", **scored}
        if all(res.error for res in report.results):   # proposers must not read this as "no misfits"
            first = report.results[0]
            return {"status": "failed", **scored,
                    "reason": (f"none of the critic's {len(report.results)} statistics could be computed; "
                               f"{first.name}: {first.error}")}
        return {"status": "ok", **scored}

    @staticmethod
    def _marked(marker: Path, work: Any) -> tuple[Any, int]:
        """``(work(), attempts)``, with ``marker`` holding the attempt count while ``work``
        runs, or ``(None, attempts)`` without running it once ``MAX_ATTEMPTS`` runs have started
        and none finished. The caller removes the marker once the result is recorded; an
        ``InfrastructureError`` removes it (the harness's failure costs no attempt)."""
        started = read_json(marker)["attempts"] if marker.exists() else 0
        if started >= MAX_ATTEMPTS:
            return None, started
        write_json(marker, {"attempts": started + 1})
        try:
            return work(), started + 1
        except InfrastructureError:
            marker.unlink()
            raise

    def _visible_replicates(self, entry: ZooEntry, r: int) -> np.ndarray | str:
        """``n_replicates`` simulated responses for the visible trials
        (``replicate_responses`` or ``replicate_responses_torch``), from a
        worker that is given the visible data only: it predicts the visible
        trials step by step at the entry's stored draws. A reason (harness-only)
        if the model fails or predicts invalid values."""
        result = self._run_job(entry.model_path.resolve(), entry.entry_id, "visible", draws=entry.fit().draws,
                               steps=reveal_steps(self.task, self.visible_rows))
        if result["status"] == "model_failure":
            return f"the incumbent failed while predicting the visible trials: {result['detail']}"
        seed = derived_seed(self.cfg.split.seed, f"critic_replicates_{r:03d}")
        if "distributions" in result:
            try:
                return replicate_responses_torch(
                    result["distributions"]["visible"],
                    len(self.visible_rows),
                    n_replicates=self.cfg.critic.n_replicates,
                    seed=seed,
                )
            except ContractViolation as exc:
                return f"the incumbent's predictions for the visible trials are invalid: {exc}"
        predictions, sizes = result["predictions"]["visible"], result["sizes"]["visible"]
        try:
            for row in predictions:
                self.family.check_prediction(row, sizes)
        except ContractViolation as exc:
            return f"the incumbent's predictions for the visible trials are invalid: {exc}"
        return replicate_responses(self.family, predictions, sizes, result["draws"],
                                   n_replicates=self.cfg.critic.n_replicates,
                                   seed=seed)

    def _call_critic(self, r: int, cdir: Path, workspace: Path, entry: ZooEntry, human: Any, frames: list) -> None:
        """The critic agent's first call, in a freshly staged ``workspace``."""
        previous_dir, previous_report = self._previous_critique(r)
        params = ", ".join(f"{k}={v:.4g}" for k, v in entry.fit().params.items()) or "none"
        prompt = critic_prompt(
            task_description=self.task.description(),
            incumbent_summary=(f"`{entry.entry_id}`, the best model so far.\n\n"
                               f"Hypothesis: {entry.origin()['hypothesis'].strip() or '(none given)'}\n\n"
                               f"Parameters fitted to the visible data: {params}"),
            group_column=self.task.group_column, max_stats=MAX_STATS,
            per_stat_timeout_s=self.cfg.critic.per_stat_timeout_s, n_bootstrap=self.cfg.critic.n_bootstrap,
            n_replicates=self.cfg.critic.n_replicates)

        def stage() -> None:
            shutil.rmtree(workspace, ignore_errors=True)
            prepare_critic_workspace(workspace, visible_df=human, replicate_dfs=frames,
                                     previous_stat_dir=previous_dir, previous_report=previous_report)

        self._critic_agent(f"round_{r:03d}/critic", cdir, workspace, prompt, stage=stage)

    def _critic_agent(self, call_id: str, adir: Path, workspace: Path, prompt: str,
                      stage: Callable[[], None] | None = None) -> AgentOutcome:
        """One critic agent call (the first or its repair) in ``workspace``, under the budget as
        a slot's call is, with its prompt in ``adir/prompt.md``; ``stage`` (if given) prepares
        the workspace once the budget allows the call. ``agent.json`` in ``adir`` ends it."""
        self._acquire_budget_slot()
        try:
            if stage is not None:
                stage()
            write_text_atomic(adir / "prompt.md", prompt)
            outcome = self.backend.run(AgentCall(
                call_id=call_id, prompt=prompt, workspace=workspace, model_filename="stat_critic.py",
                model=self.cfg.agent.model, timeout_s=self.cfg.agent.timeout_s,
            ))
            self._record_spend(call_id, outcome)
        finally:
            self._release_budget_slot()
        self._check_outcome(call_id, outcome)
        write_json(adir / "agent.json", {"call_id": call_id, **outcome.to_record()})
        return outcome

    def _previous_critique(self, r: int) -> tuple[Path | None, CriticReport | None]:
        """The workspace and report of the latest earlier round whose critique was scored,
        including one that failed because none of its statistics could be computed (so the
        next critic sees their errors)."""
        for q in range(r - 1, 0, -1):
            path = self.dir / "rounds" / f"round_{q:03d}" / "critic" / "critic.json"
            if path.exists() and "report" in (record := read_json(path)):
                return path.parent / "workspace", CriticReport.from_record(record["report"])
        return None, None

    def _evaluate_critic(self, workspace: Path, human: Any, frames: list, r: int) -> CriticReport | str:
        """Score the critic's statistics (``evaluate_statistics``) on the visible data, its
        replicates and its whole-group bootstraps, each statistic in a sandboxed worker that
        cannot read the task or run directory. A reason if the critic broke the statistic
        contract (``ContractViolation``: its workspace is gone or a statistic file is
        unreadable); any other error is the harness's and propagates."""
        try:
            return evaluate_statistics(
                workspace, human, frames, group_column=self.task.group_column,
                n_bootstrap=self.cfg.critic.n_bootstrap, alpha=CRITIC_ALPHA,
                seed=derived_seed(self.cfg.split.seed, f"critic_bootstrap_{r:03d}"),
                per_stat_timeout_s=self.cfg.critic.per_stat_timeout_s,
                sandbox=self.cfg.sandbox, blocked_paths=(self.cfg.task.parent, self.dir))
        except ContractViolation as exc:
            return f"the critic's statistics are unreadable: {exc}"

    def _assignment(self, role: Role | str, target: str | None, lens: str | None) -> str:
        return role_brief(role, target=target or "", lens=f"Lens: {lens}" if lens else "")

    def _prompt(self, assignment: str, snapshot: _RoundSnapshot | None = None) -> str:
        if snapshot is not None:
            table = zoo_table(snapshot.ranking, snapshot.hypotheses, snapshot.params)
            digest = ledger_digest(snapshot.ledger_entries)
        else:
            fits = self.zoo.fits()
            hypotheses = {e.entry_id: e.origin()["hypothesis"] for e in self.zoo.entries()}
            table = zoo_table(
                rank(fits, self.zoo.complexities(), penalty=self._active_penalty()),
                hypotheses,
                {k: f.params for k, f in fits.items()},
            )
            digest = ledger_digest(self.ledger.entries())
        contract = self.contract.prompt_fragment(self.family)
        if hasattr(self.contract, "size_budget"):  # torch_distribution: the size caps, at the visible size only
            contract += "\n\n" + self.contract.size_budget(len(self.data["visible"]), self.predictive_draws)
        return proposer_prompt(
            assignment=assignment,
            task_description=self.task.description(),
            group_column=self.task.group_column,
            zoo=table,
            ledger=digest,
            contract=contract,
            no_hand_set_numbers=self.cfg.no_hand_set_numbers,
            critique=self.critique,
        )

    def _execute_slot_parallel(
        self,
        r: int,
        s: int,
        role: Role,
        target: str | None,
        lens: str | None,
        snapshot: _RoundSnapshot,
    ) -> tuple[dict, str, Evaluation, Evaluation | None]:
        """Run one slot's agent call(s) and worker evaluation(s) in a worker thread
        against the start-of-round snapshot; admission happens sequentially on the main thread."""
        call_id = f"round_{r:03d}/slot_{s}"
        entry_id = f"round_{r:03d}__slot_{s}"
        sdir = self.dir / "rounds" / call_id
        where = {"round": r, "slot": s, "role": role.name, "lens": lens, "target": target}
        assignment = self._assignment(role, target, lens)
        self._tls.snapshot = snapshot
        try:
            ev_initial = self._attempt(
                sdir, call_id, self._prompt(assignment, snapshot), entry_id, previous=None, snapshot=snapshot
            )
            if ev_initial.admitted:
                return where, assignment, ev_initial, None
            repair_assignment = role_brief(
                "repair", model_filename=self.contract.model_filename, reason=ev_initial.reason, original=assignment
            )
            repair_id = f"{call_id}/repair"
            ev_repair = self._attempt(
                sdir / "repair",
                repair_id,
                self._prompt(repair_assignment, snapshot),
                entry_id,
                previous=ev_initial.source,
                snapshot=snapshot,
            )
            return where, assignment, ev_initial, ev_repair
        finally:
            self._tls.snapshot = None

    def _recheck_zoo_gates(self, ev: Evaluation) -> Evaluation:
        """Re-run zoo-dependent post-fit gates against the live zoo for sequential slot-order admission."""
        if not ev.admitted or ev.fit is None:
            return ev
        zoo_fits = self.zoo.fits()
        zoo_complexities = self.zoo.complexities()
        ranking = rank(zoo_fits, zoo_complexities, penalty=self._active_penalty()) if zoo_fits else []
        incumbent = ranking[0].entry_id if ranking else None
        ctx = GateContext(
            model_file=ModelFile(self.contract.model_filename, ev.source or b"", ev.hypothesis, None),
            complexity=ev.complexity,
            fit=ev.fit,
            zoo_fits=zoo_fits,
            zoo_complexities=zoo_complexities,
            ranking=ranking,
            incumbent=incumbent,
            is_seed=False,
            config=self.cfg,
        )
        res = run_gates(zoo_post_fit_gates(self.cfg), ctx)
        if res.passed:
            return ev
        return replace(ev, admitted=False, reason=res.reason, detail=res.detail, error_type=res.error_type)

    def _admit_parallel_slot(
        self,
        r: int,
        s: int,
        where: dict,
        assignment: str,
        ev_initial: Evaluation,
        ev_repair: Evaluation | None,
    ) -> None:
        """Admit a completed parallel slot sequentially in slot order."""
        call_id = f"round_{r:03d}/slot_{s}"
        entry_id = f"round_{r:03d}__slot_{s}"
        sdir = self.dir / "rounds" / call_id
        checked_initial = self._recheck_zoo_gates(ev_initial)
        if checked_initial is not ev_initial:
            write_json(sdir / "evaluation.json", checked_initial.to_record())
        self._settle(checked_initial, entry_id, {**where, "call_id": call_id, "attempt": "initial"})
        if checked_initial.admitted:
            return
        repair_id = f"{call_id}/repair"
        if ev_repair is None:
            # Initial passed the start-of-round zoo but failed against an earlier slot in this round:
            # give it its single repair attempt now against the live zoo.
            repair_assignment = role_brief(
                "repair",
                model_filename=self.contract.model_filename,
                reason=checked_initial.reason,
                original=assignment,
            )
            ev_repair = self._attempt(
                sdir / "repair",
                repair_id,
                self._prompt(repair_assignment),
                entry_id,
                previous=checked_initial.source,
            )
        else:
            checked_repair = self._recheck_zoo_gates(ev_repair)
            if checked_repair is not ev_repair:
                write_json(sdir / "repair" / "evaluation.json", checked_repair.to_record())
            ev_repair = checked_repair
        self._settle(ev_repair, entry_id, {**where, "call_id": repair_id, "attempt": "repair"})

    def _run_slot(self, r: int, s: int, role: Role, target: str | None, lens: str | None) -> None:
        call_id = f"round_{r:03d}/slot_{s}"
        entry_id = f"round_{r:03d}__slot_{s}"
        sdir = self.dir / "rounds" / call_id
        where = {"round": r, "slot": s, "role": role.name, "lens": lens, "target": target}
        assignment = self._assignment(role, target, lens)
        ev = self._attempt(sdir, call_id, self._prompt(assignment), entry_id, previous=None)
        self._settle(ev, entry_id, {**where, "call_id": call_id, "attempt": "initial"})
        if ev.admitted:
            return
        repair_assignment = role_brief("repair", model_filename=self.contract.model_filename,
                                       reason=ev.reason, original=assignment)
        repair_id = f"{call_id}/repair"
        ev = self._attempt(sdir / "repair", repair_id, self._prompt(repair_assignment), entry_id,
                           previous=ev.source)
        self._settle(ev, entry_id, {**where, "call_id": repair_id, "attempt": "repair"})

    def _acquire_budget_slot(self) -> None:
        """Reserve the next agent call's cost before it launches; the budget fails closed.

        Each call in flight is reserved at the estimate ``max(max_call_usd or 0, costliest
        call so far)``, and a call launches only if spent plus reserved plus its own estimate
        stays within ``budget_usd`` (``check_budget`` on what the reservations leave), else
        ``InfrastructureError``. While nothing is known (the estimate is 0), a call waits until
        no other is in flight, so at most one unpriced call runs at a time."""
        with self._spend_lock:
            if self.cfg.budget_usd is not None:
                while True:
                    known = [float(r["cost_usd"]) for r in self.spend.records() if r.get("cost_usd") is not None]
                    estimate = max([self.cfg.max_call_usd or 0.0, *known])
                    if estimate > 0 or self._inflight_calls == 0:
                        break
                    self._spend_lock.wait()
                self.spend.check_budget(self.cfg.budget_usd - estimate * self._inflight_calls,
                                        self.cfg.max_call_usd)
            self._inflight_calls += 1

    def _release_budget_slot(self) -> None:
        with self._spend_lock:
            self._inflight_calls -= 1
            self._spend_lock.notify_all()

    def _attempt(
        self,
        adir: Path,
        call_id: str,
        prompt: str,
        entry_id: str,
        previous: bytes | None,
        snapshot: _RoundSnapshot | None = None,
    ) -> Evaluation:
        """One agent call (unless its ``agent.json`` boundary exists) and its
        gates. ``evaluating.json`` (with the attempt count) is written before
        the gates and removed once ``evaluation.json`` is written after them.
        A resumed run that finds the first without the second gates the
        model again, once: an
        interruption (Ctrl-C, preemption, a time limit) costs one attempt. If
        ``MAX_ATTEMPTS`` evaluations have started and none finished, the model
        may be killing the harness, so the candidate is rejected without
        running it (``_unfinished``), and stays rejected on later resumes.
        An ``InfrastructureError`` removes the marker."""
        workspace = adir / "workspace"
        if not (adir / "agent.json").exists():
            self._acquire_budget_slot()
            try:
                shutil.rmtree(adir, ignore_errors=True)
                self._prepare_workspace(workspace, previous, snapshot=snapshot)
                write_text_atomic(adir / "prompt.md", prompt)
                outcome = self.backend.run(AgentCall(
                    call_id=call_id, prompt=prompt, workspace=workspace,
                    model_filename=self.contract.model_filename, model=self.cfg.agent.model,
                    timeout_s=self.cfg.agent.timeout_s,
                ))
                self._record_spend(call_id, outcome)
            finally:
                self._release_budget_slot()
            self._check_outcome(call_id, outcome)
            write_json(adir / "agent.json", {"call_id": call_id, **outcome.to_record()})
            kind = "repair" if call_id.endswith("/repair") else "proposal"
            self.run_log.log(f"{call_id} {kind} agent_status={outcome.status}")
        model_path = workspace.absolute() / self.contract.model_filename
        marker, done = adir / "evaluating.json", adir / "evaluation.json"
        stopped = marker.exists() and not done.exists()
        started = read_json(marker).get("attempts", 1) if stopped else 0
        if done.exists() and read_json(done)["error_type"] == UNFINISHED_TYPE:
            ev = replace(self._unfinished(model_path), attempts=read_json(done)["attempts"])
        elif started >= MAX_ATTEMPTS:
            ev = replace(self._unfinished(model_path), attempts=started)
        else:
            done.unlink(missing_ok=True)
            write_json(marker, {"call_id": call_id, "attempts": started + 1})
            try:
                ev = replace(self.evaluate(model_path, entry_id), attempts=started + 1)
            except InfrastructureError:
                marker.unlink()  # the harness's failure: gate this model again on resume
                raise
        write_json(done, ev.to_record())
        marker.unlink(missing_ok=True)
        return ev

    def _unfinished(self, model_path: Path) -> Evaluation:
        """A candidate whose evaluation began but never finished: the run
        stopped during it. The model may have killed the harness (it can find
        its pid), so it is rejected instead of being run again."""
        try:
            model_file = read_model_file(model_path, self.contract)
        except ContractViolation:
            model_file = None
        return Evaluation(False, UNFINISHED, model_file.docstring if model_file else "",
                          detail="an earlier run stopped while evaluating this model", error_type=UNFINISHED_TYPE,
                          source=model_file.source if model_file else None)

    def _record_spend(self, call_id: str, outcome: AgentOutcome) -> None:
        with self._spend_lock:
            self.spend.record(
                call_id=call_id,
                backend=self.backend.name,
                model=self.cfg.agent.model,
                status=outcome.status,
                usage=outcome.usage,
            )
            manifest_path = self.dir / "run.json"
            if manifest_path.exists():
                manifest = read_json(manifest_path)
                manifest["spend"] = self.spend.summary()
                write_json(manifest_path, manifest)

    @staticmethod
    def _check_outcome(call_id: str, outcome: AgentOutcome) -> None:
        if outcome.status == "limit":
            limit = outcome.limit
            raise InfrastructureError(
                f"{call_id}: the agent hit an account limit (waitable={limit.waitable if limit else None}, "
                f"resets_at={limit.resets_at if limit else None})")
        if outcome.status == "error":
            raise InfrastructureError(f"{call_id}: the agent CLI failed: {outcome.detail}")

    def _prepare_workspace(
        self,
        workspace: Path,
        previous: bytes | None,
        snapshot: _RoundSnapshot | None = None,
    ) -> None:
        """The agent's directory: visible data (the table, and the
        ``ModelData`` its models receive, which ``check-model`` reads), the
        task's code (``task_code/``, needed to unpickle that ``ModelData``;
        no data), the zoo's models and the task description. Nothing held
        out, and no path outside the workspace."""
        write_table(workspace / "data" / "visible.jsonl", self.visible_rows)
        with (workspace / "data" / "visible_model_data.pkl").open("wb") as f:
            pickle.dump(self.data["visible"], f)
        (workspace / "zoo").mkdir(parents=True)
        zoo_entries = (
            snapshot.zoo_entries
            if snapshot is not None
            else [(entry.entry_id, entry.model_path) for entry in self.zoo.entries()]
        )
        for entry_id, model_path in zoo_entries:
            shutil.copyfile(model_path, workspace / "zoo" / f"{entry_id}.py")
        shutil.copytree(self.task_code.dir, workspace / "task_code")
        write_text_atomic(workspace / "TASK.md", self.task.description())
        write_json(workspace / "workspace.json", {
            "contract": self.contract.name,
            "contract_options": dict(self.cfg.contract_options),
            "family": self.task.family,
            "fitter": {"name": self.cfg.fitter.name, **self.cfg.fitter.options},
            "model_data": "data/visible_model_data.pkl",
            "task_module": self.task_code.module,
            "task_file": f"task_code/{self.task_code.file.name}",
        })
        if previous is not None:  # the rejected model's bytes, for a repair
            (workspace / self.contract.model_filename).write_bytes(previous)

    # -- finishing ---------------------------------------------------------

    def finish(self) -> dict[str, Any]:
        final = self.dir / "final"
        if not (final / "selection.json").exists():
            complexities = self.zoo.complexities()
            ranking = rank(self.zoo.fits(), complexities, penalty=self._active_penalty())
            winner = select_winner(
                ranking, rule=self.cfg.selection_rule, parsimony_k=self.cfg.parsimony_k
            )
            if self.cfg.selection_rule == "best":
                rule_desc = SELECTION_RULE
            elif self.cfg.selection_rule == "one_se":
                rule_desc = f"one-SE rule (k={self.cfg.parsimony_k}) on the hidden split"
            else:
                rule_desc = (
                    f"complexity-penalized score ({self.cfg.complexity_penalty.describe()}) on the hidden split"
                )
            selection_record = {
                "selected": winner.entry_id,
                "rule": rule_desc,
                "selection_rule": self.cfg.selection_rule,
                "parsimony_k": self.cfg.parsimony_k,
                "complexity": {eid: cx.to_record() for eid, cx in complexities.items()},
                "ranking": [row.to_record() for row in ranking],
            }
            if self._active_penalty() is not None:
                selection_record["complexity_penalty"] = self.cfg.complexity_penalty.to_record()
            write_json(final / "selection.json", selection_record)
        selection = read_json(final / "selection.json")
        scored_now = not (final / "lockbox.json").exists()
        if scored_now:
            write_json(final / "lockbox.json", {"selected": selection["selected"], "fit_on": "visible",
                                                "scores": self._score_lockbox()})
        lockbox = read_json(final / "lockbox.json")
        if scored_now:
            scores = lockbox["scores"]
            n_scored = sum(1 for v in scores.values() if v.get("score") is not None)
            sel_entry = selection["selected"]
            sel_score = scores.get(sel_entry, {}).get("score")
            sel_str = f"{sel_score:.2f}" if sel_score is not None else "unscored"
            spend = self.spend.summary()
            sel_row = next((r for r in selection["ranking"] if r["entry_id"] == sel_entry), None)
            pen_str = (
                f" penalized_score={sel_row['penalized_score']:.2f}"
                if sel_row and sel_row.get("penalized_score") is not None
                else ""
            )
            self.run_log.log(
                f"lockbox scored selected={sel_entry} rule={self.cfg.selection_rule}{pen_str} "
                f"lockbox_score={sel_str} scored={n_scored}/{len(scores)}"
            )
            self.run_log.log(
                f"run finished spend=${spend['total_cost_usd']:.4f} calls={spend['n_calls']} "
                f"tokens={spend['total_tokens']}"
            )
        return {"selected": selection["selected"], "ranking": selection["ranking"], "lockbox": lockbox["scores"]}

    def _score_lockbox(self) -> dict[str, dict]:
        """Every zoo entry's lockbox log-likelihood at its visible-split fit:
        the worker predicts the lockbox contexts at the stored draws (the ones
        its hidden score used; no refit), and the responses are scored here
        as hidden ones are. A model that fails on the lockbox gets
        an error, not a score.

        Each entry's result is saved in ``final/lockbox/<entry_id>.json`` as
        soon as it is known, and a marker with the attempt count is written
        while its job runs. A resumed run reuses saved results and re-runs a
        job that stopped once; after ``MAX_ATTEMPTS`` unfinished jobs (a model
        that kills the harness), the entry is recorded as unscored, a model
        failure, and the lockbox finishes."""
        n = len(self.data["lockbox"])
        folder = self.dir / "final" / "lockbox"
        scores = {}
        for entry in self.zoo.entries():
            record = folder / f"{entry.entry_id}.json"
            marker = folder / f"{entry.entry_id}.scoring.json"
            if not record.exists():
                started = read_json(marker)["attempts"] if marker.exists() else 0
                if started >= MAX_ATTEMPTS:
                    result = {"score": None, "error": LOCKBOX_UNFINISHED, "attempts": started}
                else:
                    write_json(marker, {"entry_id": entry.entry_id, "attempts": started + 1})
                    try:
                        result = {**self._lockbox_score(entry), "attempts": started + 1}
                    except InfrastructureError:
                        marker.unlink()
                        raise
                write_json(record, {"entry_id": entry.entry_id, "n_trials": n, **result})
                marker.unlink(missing_ok=True)
            saved = read_json(record)
            scores[entry.entry_id] = {k: saved[k] for k in ("score", "n_trials", "error", "attempts")}
        return scores

    def _lockbox_score(self, entry) -> dict:
        result = self._run_job(entry.model_path.resolve(), entry.entry_id, "lockbox", draws=entry.fit().draws)
        if result["status"] == "model_failure":
            return {"score": None, "error": result["reason"]}
        try:
            score = float(self._held_out_loglik(result, "lockbox").sum())
        except ContractViolation:
            return {"score": None, "error": "its predictions for lockbox trials are invalid"}
        if not math.isfinite(score):
            return {"score": None, "error": "the lockbox log-likelihood is not finite"}
        return {"score": score, "error": None}

def run(cfg: RunConfig, backend: AgentBackend | None = None) -> dict[str, Any]:
    """Run (or resume) the loop described by ``cfg``; return the selected
    entry, the final hidden-split ranking and the lockbox scores. ``backend``
    overrides the config's agent backend (tests)."""
    loop = Run(cfg, backend)
    loop.seed_zoo()
    for r in range(1, cfg.rounds + 1):
        loop.run_round(r)
    return loop.finish()
