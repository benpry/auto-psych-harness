"""The command line: ``check`` a config before a run, ``run`` the loop, ``check-model`` in an
agent workspace, and the read-only ``status`` and ``report`` of a run directory."""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import tyro

from auto_psych_harness.attribution import model_failure_reason
from auto_psych_harness.config import RunConfig, load_config
from auto_psych_harness.contracts import get_contract
from auto_psych_harness.families import get_family
from auto_psych_harness.fitting import get_fitter
from auto_psych_harness.init import init_task
from auto_psych_harness.modelfile import read_model_file
from auto_psych_harness.data import ModelData
from auto_psych_harness.errors import InfrastructureError, TaskError
from auto_psych_harness.ledger import Ledger
from auto_psych_harness.ranking import ComplexityPenaltyConfig, rank, select_winner
from auto_psych_harness.records import read_json
from auto_psych_harness.runtime.sandbox import check_sandbox
from auto_psych_harness.runtime.spend import SpendTracker
from auto_psych_harness.task import TaskCode, load_pickle
from auto_psych_harness.zoo import Zoo


def _print_run_summary(cfg: RunConfig) -> None:
    """Print a concise resolved config summary before interactive TTY confirmation."""
    billing = "api" if cfg.agent.allow_api_billing else "subscription"
    model = cfg.agent.model or "(default)"
    task_desc = f"{cfg.task}" + (f" (options: {cfg.task_options})" if cfg.task_options else "")
    contract_desc = f"{cfg.contract}" + (f" ({cfg.contract_options})" if cfg.contract_options else "")
    fitter_desc = f"{cfg.fitter.name}" + (f" ({cfg.fitter.options})" if cfg.fitter.options else "")
    if cfg.split.strategy == "hash":
        split_desc = (
            f"hash ({cfg.split.visible:.0%}/{cfg.split.hidden:.0%}/{cfg.split.lockbox:.0%}, "
            f"seed={cfg.split.seed}, lockbox_seed={cfg.split.lockbox_seed})"
        )
    elif cfg.split.strategy == "column":
        split_desc = f"column ({cfg.split.column})"
    else:
        split_desc = f"values (by={cfg.split.by})"
    max_call = f"${cfg.max_call_usd:g}" if cfg.max_call_usd is not None else "unset"
    budget_desc = (
        f"${cfg.budget_usd:g} (max_call={max_call})"
        if cfg.budget_usd is not None
        else "none"
    )
    if cfg.selection_rule == "one_se":
        k_str = f"{cfg.parsimony_k:g}" if cfg.parsimony_k is not None else "unset"
        rule_desc = f"{cfg.selection_rule} (k={k_str})"
    elif cfg.selection_rule == "penalized" and cfg.complexity_penalty is not None:
        rule_desc = f"{cfg.selection_rule} ({cfg.complexity_penalty.describe()})"
    else:
        rule_desc = cfg.selection_rule
    critic_desc = (
        f"enabled (replicates={cfg.critic.n_replicates}, bootstrap={cfg.critic.n_bootstrap})"
        if cfg.critic is not None and cfg.critic.enabled
        else "disabled"
    )
    lines = [
        f"Run summary ({cfg.label}):",
        f"  run_dir:   {cfg.run_dir}",
        f"  task:      {task_desc}",
        f"  contract:  {contract_desc}",
        f"  fitter:    {fitter_desc}",
        f"  agent:     backend={cfg.agent.backend}, model={model}, billing={billing}",
        f"  loop:      rounds={cfg.rounds}, slots={cfg.slots}",
    ]
    if cfg.roles is not None:
        lines.append(f"  roles:     {', '.join(r.name for r in cfg.roles)}")
    lines.extend([
        f"  split:     {split_desc}",
        f"  budget:    {budget_desc}",
        f"  selection: {rule_desc}",
    ])
    if cfg.complexity_penalty is not None and cfg.complexity_penalty.is_active:
        lines.append(f"  penalty:   {cfg.complexity_penalty.describe()}")
    if cfg.acceptance is not None and cfg.acceptance.policy != "all_valid":
        policy = cfg.acceptance.policy
        if policy == "within_se":
            acc_desc = f"within_se (max_gap_se={cfg.acceptance.max_gap_se:g})"
        elif policy == "beats_incumbent_or_simpler":
            acc_desc = (
                f"beats_incumbent_or_simpler (min_improvement_se={cfg.acceptance.min_improvement_se:g}, "
                f"max_gap_se={cfg.acceptance.max_gap_se:g})"
            )
        else:
            acc_desc = policy
        lines.append(f"  acceptance: {acc_desc}")
    lines.append(f"  critic:    {critic_desc}")
    print("\n".join(lines))


def run(config: Path, yes: bool = False) -> int:
    """Run (or resume) the loop a config describes, and print the result.

    Args:
        config: The run's YAML config.
        yes: Skip the interactive TTY confirmation prompt.
    """
    from auto_psych_harness.loop import run as run_loop

    cfg = load_config(config)
    if not yes and sys.stdin.isatty() and sys.stdout.isatty():
        _print_run_summary(cfg)
        try:
            answer = input("Proceed? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer not in {"y", "yes"}:
            print("Aborted.")
            return 1
    print(json.dumps(run_loop(cfg), indent=2))
    return 0


def init(
    target: Path,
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
) -> int:
    """Initialize a new task directory with a scaffold and optional agent onboarding.

    Args:
        target: Directory to initialize.
        name: Task name (defaults to the sanitized target directory name).
        data: Optional data file to copy into ``target/data/``.
        group_column: Grouping column for splits and clustered SEs.
        response_column: Column holding participant responses.
        family: Response family name (or ``module:attribute``).
        contract: Model contract name.
        fitter: Fitter name (defaults to the contract's primary fitter).
        tabular: Use a ``TabularTask`` adapter (else a ``BaseTask`` skeleton).
        agent: Optional agent backend for onboarding assistance (e.g. ``claude_code``, ``stub``).
        model: Optional model name passed to the onboarding agent.
        allow_api_billing: Allow API-key billing instead of subscription logins only.
        allow_agent_network_on_macos: Let real agents run on macOS (their shell has network).
        sandbox: Run the onboarding agent and generated config inside the OS sandbox.
        force: Allow writing into an existing non-empty ``target`` directory.
    """
    try:
        resolved = init_task(
            target,
            name=name,
            data=data,
            group_column=group_column,
            response_column=response_column,
            family=family,
            contract=contract,
            fitter=fitter,
            tabular=tabular,
            agent=agent,
            model=model,
            allow_api_billing=allow_api_billing,
            allow_agent_network_on_macos=allow_agent_network_on_macos,
            sandbox=sandbox,
            force=force,
        )
    except (ValueError, FileNotFoundError, InfrastructureError) as exc:
        print(f"init FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"Initialized task in {resolved} (config: {resolved / 'config.yaml'})")
    return 0


def visible_model_data(workspace: Path = Path(".")) -> ModelData:
    """The visible ``ModelData`` of an agent workspace, as its models receive
    it. Its contexts may hold objects of classes the task defines, so it is
    unpickled with the copy of the task's code in the workspace."""
    spec = read_json(workspace / "workspace.json")
    code = TaskCode(spec["task_module"], (workspace / spec["task_file"]).absolute())
    return load_pickle((workspace / spec["model_data"]).read_bytes(), code)


def check_model(workspace: Path = Path("."), model: str | None = None) -> int:
    """Check a model file against the run's contract and fit it on the visible data.

    The file is first read as the harness's gate reads it (``read_model_file``),
    so check-model and admission agree on what counts as a model file.

    Args:
        workspace: The agent workspace (it holds ``workspace.json``).
        model: The model file, relative to the workspace; defaults to the contract's file name.
    """
    spec = read_json(workspace / "workspace.json")
    contract = get_contract(spec["contract"], **(spec.get("contract_options") or {}))
    fitter_options = dict(spec["fitter"])
    fitter = get_fitter(fitter_options.pop("name"), **fitter_options)
    data = visible_model_data(workspace)
    path = (workspace / (model or contract.model_filename)).absolute()
    try:
        read_model_file(path, contract)  # the harness's own reading: links, FIFOs, size, PARAMS
        print(contract.check_model(path, data, get_family(spec["family"]), fitter))
    except Exception as exc:
        reason = model_failure_reason(exc, path)
        if reason is None:
            raise
        print(f"check-model FAILED: {reason}")
        return 1
    return 0


def check(config: Path) -> int:
    """Check a run config before running it, and print PASS or FAIL for each check.

    Opens the run (task, splits, response validity, the budget and network
    refusals) and seeds the zoo exactly as ``run`` would, but in a temporary
    run directory with a stub agent: the config's ``run_dir`` is never
    created, and no agent is called. Every seed must be admitted to pass. With ``sandbox: true`` it also probes the
    OS sandbox (``check_sandbox``). Returns 1 if any check fails.

    Args:
        config: The run's YAML config.
    """
    from auto_psych_harness.agents import StubAgentBackend
    from auto_psych_harness.loop import Run

    cfg = load_config(config)
    ok = True
    if cfg.sandbox:
        probe = check_sandbox()
        ok = probe.available
        print(f"[{'PASS' if ok else 'FAIL'}] sandbox ({probe.mechanism} on {probe.platform}): {probe.detail}")
    else:
        print("[SKIP] sandbox: disabled in the config")
    with tempfile.TemporaryDirectory(prefix="aph-check-") as tmp:
        try:
            loop = Run(replace(cfg, run_dir=Path(tmp) / "run"), StubAgentBackend())
        except (TaskError, ValueError, InfrastructureError) as exc:
            print(f"[FAIL] task and splits: {exc}")
            print("FAIL")
            return 1
        print(f"[PASS] task and splits: {loop.task.name}, {len(loop.visible_rows)} visible trials, "
              f"every response valid for {loop.family.name}")
        try:
            loop.seed_zoo()
        except (ValueError, InfrastructureError) as exc:
            print(f"[FAIL] seeds: {exc}")
            ok = False
        for line in loop.ledger.entries():
            admitted = line["outcome"] == "admitted"
            outcome = f"hidden log-likelihood {line['heldout_score']:.2f}" if admitted else line["reason"]
            print(f"[{'PASS' if admitted else 'FAIL'}] {line['call_id']}: {outcome}")
            ok = ok and admitted
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def _existing_run(run_dir: Path | None, config: Path | None) -> Path | None:
    """The run directory named by ``run_dir`` or by ``config``'s ``run_dir``,
    or None (with a message) if it is not exactly one of them or holds no run."""
    if (run_dir is None) == (config is None):
        print("give exactly one of --run-dir and --config")
        return None
    target = Path(run_dir) if run_dir is not None else load_config(config).run_dir
    if not (target / "run.json").exists():
        print(f"no run in {target} (no run.json)")
        return None
    return target


def _critic_rounds(target: Path) -> list[tuple[str, dict]]:
    """Each critic stage's record, ``("RRR", critic.json)``, in round order."""
    return [(path.parent.parent.name.removeprefix("round_"), read_json(path))
            for path in sorted(target.glob("rounds/round_*/critic/critic.json"))]


def _critic_outcome(record: dict) -> str:
    """One critic stage's outcome: ``ok`` with how many statistics were computed and
    significant, or its status and reason."""
    if record["status"] != "ok":
        return f"{record['status']}: {record.get('reason', '')}"
    results = record["report"]["results"]
    computed = [r for r in results if not r["error"]]
    significant = sum(1 for r in computed if r["significant"])
    return f"ok: {len(computed)} of {len(results)} statistics computed, {significant} significant"


def _summary(target: Path) -> dict:
    """What ``status`` and ``report`` show, read from the run directory only. A run from
    before selection rules existed has none in its config: it selected with ``best``."""
    manifest = read_json(target / "run.json")
    zoo = Zoo(target / "zoo")
    fits, complexities = zoo.fits(), zoo.complexities()
    cfg = manifest["config"]
    rule = cfg.get("selection_rule", "best")
    raw_penalty = cfg.get("complexity_penalty")
    penalty = ComplexityPenaltyConfig(**raw_penalty) if isinstance(raw_penalty, dict) else None
    active_penalty = penalty if (penalty is not None and (penalty.is_active or rule == "penalized")) else (
        ComplexityPenaltyConfig() if rule == "penalized" else None
    )
    ranking = rank(fits, complexities, penalty=active_penalty) if fits else []
    final = target / "final"
    return {
        "manifest": manifest,
        "rounds": f"{len(list((target / 'rounds').glob('round_*/round_complete.json')))}/{cfg['rounds']}",
        "ranking": ranking,
        "complexities": complexities,
        "rule": rule,
        "leader": (select_winner(ranking, rule=rule, parsimony_k=cfg.get("parsimony_k", 1.0)).entry_id
                   if ranking else None),
        "lockbox": read_json(final / "lockbox.json") if (final / "lockbox.json").exists() else None,
        "spend": SpendTracker(target).summary(),
        "critic": _critic_rounds(target),
    }


def status(run_dir: Path | None = None, config: Path | None = None) -> int:
    """Print a short summary of a run: label, rounds done, zoo size, the
    leader under the run's selection rule, spend, whether the lockbox
    has been scored, and (with critic stages) how many critic stages were ok,
    failed or unfinished, naming the rounds that were not ok. Reads the run
    directory only; writes nothing.

    Args:
        run_dir: The run directory.
        config: The run's YAML config, instead of ``run_dir``.
    """
    target = _existing_run(run_dir, config)
    if target is None:
        return 1
    s = _summary(target)
    m, spend = s["manifest"], s["spend"]
    print(f"run: {target} ({m['label']}; task {m['task']})")
    print(f"rounds complete: {s['rounds']}")
    print(f"zoo: {len(s['ranking'])} entries; leader: {s['leader']} ({s['rule']} rule)")
    print(f"spend: ${spend['total_cost_usd']:.4f} over {spend['n_calls']} calls "
          f"(budget: {m['config']['budget_usd']})")
    print(f"lockbox scored: {'yes' if s['lockbox'] is not None else 'no'}")
    if s["critic"]:
        statuses = [record["status"] for _, record in s["critic"]]
        counts = ", ".join(f"{statuses.count(k)} {k}" for k in ("ok", "failed", "unfinished") if k in statuses)
        not_ok = [r for r, record in s["critic"] if record["status"] != "ok"]
        print(f"critic: {counts}" + (f" (round {', '.join(not_ok)})" if not_ok else ""))
    return 0


def report(run_dir: Path | None = None, config: Path | None = None) -> int:
    """Print a Markdown report of a run: provenance, the ranked zoo with its
    complexity (``n_params``, ``ast_nodes``, hand-set numbers; ``-`` where unknown), the leader,
    lockbox scores (once scored), each critic stage's outcome (with critic stages: how many
    statistics were computed and significant, or why it failed), every rejection with its
    reason, and spend.
    Reads the run directory only; writes nothing.

    Args:
        run_dir: The run directory.
        config: The run's YAML config, instead of ``run_dir``.
    """
    target = _existing_run(run_dir, config)
    if target is None:
        return 1
    s = _summary(target)
    m, spend = s["manifest"], s["spend"]
    show_penalized = any(r.penalized_score is not None for r in s["ranking"]) or s["rule"] == "penalized"
    lines = [
        f"# Run report: {m['task']}", "",
        f"- Run directory: `{target}`",
        f"- Label: {m['label']}",
        f"- Contract, family, fitter: {m['contract']}, {m['family']}, {m['fitter']}",
        f"- Code commit: `{m['code_commit']}`; config hash: `{m['config_hash']}`",
        f"- Split sizes (groups): {m['split_sizes']}",
        f"- Rounds complete: {s['rounds']}",
        f"- Leader ({s['rule']} rule): `{s['leader']}`", "",
        "## Zoo (hidden split)", "",
    ]
    if show_penalized:
        lines += [
            "| entry | score | penalized_score | gap | gap SE | n_params | ast_nodes | hand_set_numbers |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    else:
        lines += [
            "| entry | score | gap | gap SE | n_params | ast_nodes | hand_set_numbers |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    for row in s["ranking"]:
        cx = s["complexities"].get(row.entry_id)  # None: too deeply nested to measure
        ast_col = "-" if cx is None else cx.ast_nodes
        hand_col = "-" if cx is None else len(cx.hand_set_numbers)
        if show_penalized:
            pen_col = "-" if row.penalized_score is None else f"{row.penalized_score:.2f}"
            lines.append(
                f"| `{row.entry_id}` | {row.score:.2f} | {pen_col} | {row.gap:.2f} | {row.gap_se:.2f} "
                f"| {row.n_params} | {ast_col} | {hand_col} |"
            )
        else:
            lines.append(
                f"| `{row.entry_id}` | {row.score:.2f} | {row.gap:.2f} | {row.gap_se:.2f} | {row.n_params} "
                f"| {ast_col} | {hand_col} |"
            )
    lines += ["", "## Lockbox", ""]
    if s["lockbox"] is None:
        lines.append("Not scored yet.")
    else:
        lines += ["| entry | score | error |", "|---|---:|---|"]
        for entry_id, info in sorted(s["lockbox"]["scores"].items()):
            score = "" if info["score"] is None else f"{info['score']:.2f}"
            lines.append(f"| `{entry_id}` | {score} | {info['error'] or ''} |")
    if s["critic"]:
        lines += ["", "## Critic", ""]
        lines += [f"- Round {r} (`{record['incumbent']}`): {_critic_outcome(record)}" for r, record in s["critic"]]
    rejected = [e for e in Ledger(target / "ledger.jsonl").entries() if e["outcome"] == "rejected"]
    lines += ["", f"## Rejections ({len(rejected)})", ""]
    lines += [f"- `{e['call_id']}`: {e['reason']}" for e in rejected]
    lines += ["", "## Spend", "",
              f"- {spend['n_calls']} agent calls, {spend['total_tokens']} tokens, "
              f"${spend['total_cost_usd']:.4f} (budget: {m['config']['budget_usd']}; "
              f"complete: {spend['cost_complete']})"]
    print("\n".join(lines))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return tyro.extras.subcommand_cli_from_dict(
        {"init": init, "check": check, "run": run, "check-model": check_model, "status": status, "report": report},
        args=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
