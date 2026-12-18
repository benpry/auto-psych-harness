"""Assemble the full prompt for one agent call from markdown templates.

``proposer.md`` is the frame; ``roles.md`` holds one section per built-in role
(``explore``, ``refine_best``, ``refine_other``, ``simplify``, ``repair``), and
custom ``Role`` configs can supply ``prompt_template``; ``critic.md`` is the
critic's prompt (``critic_prompt``), ``critic_repair.md`` its repair prompt
(``critic_repair_prompt``), ``misfit_summary`` turns its scored report
into the section proposers see, and ``init.md`` is the onboarding prompt
(``init_prompt``). All use ``string.Template`` ($name) placeholders, so code in
the contract fragment needs no escaping. The engine saves every assembled
prompt to disk before the call.
"""

from __future__ import annotations

import math
import re
from importlib.resources import files
from string import Template
from typing import Sequence

from auto_psych_harness.critic.evaluator import CriticReport
from auto_psych_harness.ranking import RankRow
from auto_psych_harness.roles import Role


def _template(name: str) -> str:
    return files("auto_psych_harness.prompts").joinpath(name).read_text(encoding="utf-8")


def role_brief(role: str | Role, **values: str) -> str:
    """The brief for ``role``, from ``Role.prompt_template`` if set or ``roles.md``."""
    if isinstance(role, Role):
        if role.prompt_template is not None:
            return Template(role.prompt_template.strip()).safe_substitute(values).strip()
        role_name = role.name
    else:
        role_name = role
    sections = dict(re.findall(r"^## (\w+)\n(.*?)(?=^## |\Z)", _template("roles.md"), flags=re.S | re.M))
    return Template(sections[role_name].strip()).substitute(values).strip()


def first_line(text: str) -> str:
    return text.strip().splitlines()[0] if text.strip() else ""


def zoo_table(ranking: Sequence[RankRow], hypotheses: dict[str, str], params: dict[str, dict]) -> str:
    rows = ["| rank | entry | hypothesis | held-out log-lik | gap to best (SE) | ast_nodes | fitted parameters |",
            "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ranking, start=1):
        fitted = ", ".join(f"{k}={v:.3g}" for k, v in params[r.entry_id].items()) or "none"
        ast_col = str(r.ast_nodes) if r.ast_nodes is not None else "-"
        rows.append(f"| {i} | `{r.entry_id}` | {first_line(hypotheses[r.entry_id])} | {r.score:.2f} "
                    f"| {r.gap:.2f} ({r.gap_se:.2f}) | {ast_col} | {fitted} |")
    return "\n".join(rows)


def ledger_digest(entries: Sequence[dict]) -> str:
    if not entries:
        return "None yet."
    lines = []
    for e in entries:
        where = "seed" if e["round"] == 0 else e["call_id"]
        why = f" ({e['reason']})" if e["outcome"] == "rejected" else ""
        lines.append(f"- [{where}] {e['outcome']}{why}: {first_line(e['hypothesis']) or '(no hypothesis)'}")
    return "\n".join(lines)


NO_HAND_SET_NUMBERS = """## No hand-set numbers

This run rejects a model whose code contains hand-set numbers: float literals outside `PARAMS`
other than `0.0`, `1.0`, `-1.0` and epsilons of at most `1e-6` in size. Integers are fine. Make
every other constant a parameter in `PARAMS`, so the data decide its value."""


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def misfit_summary(report: CriticReport, *, incumbent: str, top: int) -> str:
    """The proposers' section on the incumbent's misfits: the ``top`` computed
    statistics by ``|gap_human_sds|``, each with its name, description,
    direction and numbers (human value, model mean and SD, gap, q). Every
    number was computed on visible data only. ``""`` if nothing computed."""
    computed = sorted((r for r in report.results if not r.error),
                      key=lambda r: (-abs(r.gap_human_sds or 0.0), r.name))[:top]
    if not computed:
        return ""
    lines = [
        "## Where the best model misfits the visible data",
        "",
        f"A critic wrote test statistics. Each was computed on the visible human data and on "
        f"{report.n_replicates} datasets simulated from `{incumbent}` fitted to the visible data. The "
        f"gap is the human value minus the model's mean, in SDs of the human value over "
        f"{report.n_bootstrap} bootstrap resamples of whole groups. The largest gaps:",
        "",
    ]
    for r in computed:
        gap = r.gap_human_sds
        gap_text = "n/a" if gap is None else (f"{gap:+.2f}" if math.isfinite(gap) else ("+inf" if gap > 0 else "-inf"))
        direction = f" ({r.direction})" if r.direction else ""
        lines.append(
            f"- `{r.name}`: {first_line(r.description)}{direction}. Human {_number(r.human_value)}; model "
            f"{_number(r.model_mean)} ± {_number(r.model_sd)}; gap {gap_text} human SDs; q = {_number(r.q_value)}"
            f"{' (significant)' if r.significant else ''}.")
    return "\n".join(lines)


def critic_prompt(*, task_description: str, incumbent_summary: str, group_column: str, max_stats: int,
                  per_stat_timeout_s: float, n_bootstrap: int, n_replicates: int) -> str:
    """The critic agent's full prompt (``critic.md``). Each statistic is scored on
    ``n_bootstrap + n_replicates + 1`` tables (the human bootstraps, the replicates and the
    visible table) within ``per_stat_timeout_s``: those counts set the tables in its timing
    check and the time per table it states (``_time_limit``)."""
    return Template(_template("critic.md")).substitute(
        task_description=task_description.strip(), incumbent_summary=incumbent_summary.strip(),
        group_column=group_column, max_stats=max_stats,
        **_time_limit(per_stat_timeout_s, n_bootstrap, n_replicates),
    ).rstrip() + "\n"


def critic_repair_prompt(*, report: CriticReport, per_stat_timeout_s: float, n_bootstrap: int, n_replicates: int,
                         original: str) -> str:
    """The critic's repair prompt (``critic_repair.md``), for a critique none of whose
    statistics could be computed: each statistic's name and error from ``report`` (or that
    none was written), the rules a statistic must meet (``_time_limit``), then the critic's
    ``original`` prompt. Every error was computed on visible data and its replicates only."""
    errors = "\n".join(f"- `{res.name}`: {res.error}" for res in report.results) or (
        "- You wrote no `stat_*.py` file in the workspace root.")
    return Template(_template("critic_repair.md")).substitute(
        errors=errors, original=original.strip(), **_time_limit(per_stat_timeout_s, n_bootstrap, n_replicates),
    ).rstrip() + "\n"


def _time_limit(per_stat_timeout_s: float, n_bootstrap: int, n_replicates: int) -> dict[str, str | int]:
    """The critic prompts' time-limit placeholders. A statistic is scored on
    ``n_bootstrap + n_replicates + 1`` tables within ``per_stat_timeout_s``; the time per table
    is given to two significant figures as a plain number (150, not 1.5e+02)."""
    n_tables = n_bootstrap + n_replicates + 1
    return {"per_stat_timeout_s": f"{per_stat_timeout_s:g}", "n_bootstrap": n_bootstrap,
            "n_replicates": n_replicates, "n_tables": n_tables,
            "ms_per_table": f"{float(f'{1000 * per_stat_timeout_s / n_tables:.2g}'):g}"}


def proposer_prompt(*, assignment: str, task_description: str, group_column: str, zoo: str, ledger: str,
                    contract: str, no_hand_set_numbers: bool = False, critique: str = "") -> str:
    """The full prompt; ``critique`` (a ``misfit_summary``) follows the
    hypotheses tried, and with ``no_hand_set_numbers`` it ends by stating
    that gate."""
    return Template(_template("proposer.md")).substitute(
        assignment=assignment, task_description=task_description.strip(), group_column=group_column,
        zoo_table=zoo, ledger=ledger, contract=contract.strip(),
        critique=f"\n\n{critique.strip()}" if critique.strip() else "",
        rules=NO_HAND_SET_NUMBERS if no_hand_set_numbers else "",
    ).rstrip() + "\n"


def init_prompt(
    *,
    task_name: str,
    target: str,
    task_mode: str,
    group_column: str,
    response_column: str,
    family: str,
    contract: str,
    fitter: str,
    data_info: str,
    contract_fragment: str = "",
) -> str:
    """The onboarding prompt for agent-assisted ``auto-psych-harness init``."""
    return Template(_template("init.md")).substitute(
        task_name=task_name,
        target=target,
        task_mode=task_mode,
        group_column=group_column,
        response_column=response_column,
        family=family,
        contract=contract,
        fitter=fitter,
        data_info=data_info,
        contract_fragment=contract_fragment.strip(),
    ).rstrip() + "\n"
