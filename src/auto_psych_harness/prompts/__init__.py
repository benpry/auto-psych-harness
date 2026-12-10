"""Assemble the full prompt for one agent call from markdown templates.

``proposer.md`` is the frame; ``roles.md`` holds one section per role
(``explore``, ``refine_best``, ``refine_other``, ``repair``). Both use
``string.Template`` ($name) placeholders, so code in the contract fragment
needs no escaping. The engine saves every assembled prompt to disk before the
call.
"""

from __future__ import annotations

import re
from importlib.resources import files
from string import Template
from typing import Sequence

from auto_psych_harness.ranking import RankRow


def _template(name: str) -> str:
    return files("auto_psych_harness.prompts").joinpath(name).read_text(encoding="utf-8")


def role_brief(role: str, **values: str) -> str:
    """The ``roles.md`` section for ``role``, with its placeholders filled."""
    sections = dict(re.findall(r"^## (\w+)\n(.*?)(?=^## |\Z)", _template("roles.md"), flags=re.S | re.M))
    return Template(sections[role].strip()).substitute(values).strip()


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


def proposer_prompt(*, assignment: str, task_description: str, group_column: str, zoo: str, ledger: str,
                    contract: str, no_hand_set_numbers: bool = False) -> str:
    """The full prompt; with ``no_hand_set_numbers`` it ends by stating that gate."""
    return Template(_template("proposer.md")).substitute(
        assignment=assignment, task_description=task_description.strip(), group_column=group_column,
        zoo_table=zoo, ledger=ledger, contract=contract.strip(),
        rules=NO_HAND_SET_NUMBERS if no_hand_set_numbers else "",
    ).rstrip() + "\n"
