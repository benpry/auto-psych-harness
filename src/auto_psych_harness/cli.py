"""The command line: ``run`` a loop from a config, or ``check-model`` in an agent workspace."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence

import tyro

from auto_psych_harness.attribution import model_failure_reason
from auto_psych_harness.config import load_config
from auto_psych_harness.contracts import get_contract
from auto_psych_harness.families import get_family
from auto_psych_harness.fitting import get_fitter
from auto_psych_harness.records import read_json, read_table
from auto_psych_harness.task import load_task, model_data


def run(config: Path) -> int:
    """Run (or resume) the loop a config describes, and print the result.

    Args:
        config: The run's YAML config.
    """
    from auto_psych_harness.loop import run as run_loop

    print(json.dumps(run_loop(load_config(config)), indent=2))
    return 0


def check_model(workspace: Path = Path("."), model: str | None = None) -> int:
    """Check a model file against the run's contract and fit it on the visible data.

    Args:
        workspace: The agent workspace (it holds ``workspace.json``).
        model: The model file, relative to the workspace; defaults to the contract's file name.
    """
    spec = read_json(workspace / "workspace.json")
    task = load_task(Path(spec["task"]))
    contract = get_contract(spec["contract"])
    fitter_options = dict(spec["fitter"])
    fitter = get_fitter(fitter_options.pop("name"), **fitter_options)
    data = model_data(task, read_table(workspace / spec["data"]))
    path = (workspace / (model or contract.model_filename)).resolve()
    if not path.exists():
        print(f"check-model FAILED: there is no {path.name} in {workspace}")
        return 1
    try:
        print(contract.check_model(path, data, get_family(task.family), fitter))
    except Exception as exc:
        reason = model_failure_reason(exc, path)
        if reason is None:
            raise
        print(f"check-model FAILED: {reason}")
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return tyro.extras.subcommand_cli_from_dict({"run": run, "check-model": check_model}, args=argv)


if __name__ == "__main__":
    sys.exit(main())
