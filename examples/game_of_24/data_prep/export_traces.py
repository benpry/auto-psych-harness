"""Export think-aloud's coded Game-of-24 traces as the JSON lines the example task reads.

Run it from a think-aloud checkout (sc:~/llm-verbal-protocol, commit 62c68ec9b or later), in that
repo's environment, since parsing a trace executes its annotation code with think-aloud's
`GraphBuilder`:

    cd ~/llm-verbal-protocol
    uv run python /path/to/auto-psych-harness/examples/game_of_24/data_prep/export_traces.py \
        --coded data/coded/full-experiment-gemini-transcription/full-experiment-gemini-transcription_model-claude-sonnet-4-6.csv \
        --out traces.jsonl

It loads the traces exactly as think-aloud's human runs do (`DataSpec("existing:<csv>").load()`)
and compiles each with `compile_trace`, so every step keeps think-aloud's lapse bookkeeping (the
legal-set size, from the participant's stated results, and whether the action was legal). One
line per trace, in the file's order: `{"trace", "start", "steps": [{"action", "n_legal",
"legal"}]}`. The output is participant data: keep it out of the harness repository.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import tyro


@dataclass
class Args:
    coded: Path
    """The coded CSV (column `annotation`)."""
    out: Path
    """Where to write the JSON lines."""


def encode_action(action) -> dict:
    """An action of think-aloud's grammar as JSON (`g24_sequence.decode_action` reads it back)."""
    from src.cog_models.library._policy import ExploreAction, MoveAction, OtherAction, SetSubgoalAction

    if isinstance(action, ExploreAction):
        return {"type": "explore", "from": list(action.from_state), "op": list(action.op_sig)}
    if isinstance(action, MoveAction):
        return {"type": "move", "state": list(action.state)}
    if isinstance(action, SetSubgoalAction):
        return {"type": "subgoal", "subgoal": list(action.subgoal_state), "goal": list(action.goal_state)}
    assert isinstance(action, OtherAction), action
    return {"type": "other", "kind": action.kind}


def main(args: Args) -> None:
    sys.path.insert(0, str(Path.cwd()))
    from src.cog_models.disco_loop.data import DataSpec
    from src.cog_models.library._policy import compile_trace

    graphs = DataSpec(f"existing:{args.coded}").load().graphs
    with open(args.out, "w") as handle:
        for i, graph in enumerate(graphs):
            start, steps = compile_trace(graph)
            handle.write(json.dumps({
                "trace": f"{i:05d}",
                "start": list(start),
                "steps": [{"action": encode_action(s.action), "n_legal": s.n_legal, "legal": s.action_is_legal}
                          for s in steps],
            }) + "\n")
    print(f"wrote {len(graphs)} traces to {args.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
