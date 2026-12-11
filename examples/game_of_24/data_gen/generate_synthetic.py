"""Simulate the synthetic Game-of-24 fixture (`synthetic/traces.jsonl`) from a seed model at known
parameters.

    uv run python examples/game_of_24/data_gen/generate_synthetic.py

Each trace is drawn as think-aloud's sampler draws one (`_vectorized_sample_fallback`): at each
step, the model's distribution over the candidate actions (filtered over the trace so far, as the
`sequential_step` contract predicts it), mixed with the lapse over the moves and explores only;
a trace ends at 24, when the model gives no action mass, or after `max_steps` actions. Steps are
written with the legal-set bookkeeping think-aloud records for simulated traces. Kept out of the
task directory's top level, so agents never see it (the true model and its parameters).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
from pyprojroot import here

EXAMPLE = here("examples/game_of_24")
PROBLEMS = ((1, 2, 3, 4), (1, 3, 4, 6), (2, 3, 4, 6), (1, 5, 5, 5), (3, 3, 8, 8), (2, 2, 6, 6),
            (1, 1, 4, 6), (4, 4, 6, 8), (2, 5, 7, 9), (1, 6, 6, 8), (3, 4, 5, 6), (2, 3, 5, 12),
            (1, 2, 6, 8), (3, 3, 4, 4), (2, 4, 4, 9), (1, 3, 8, 9), (5, 6, 7, 8), (2, 2, 4, 11),
            (1, 4, 5, 10), (3, 6, 9, 12))


@dataclass
class Args:
    model: str = "plan_until_habit"
    """The seed that generates the traces (a file in seeds/sequential_step/)."""
    params: tuple[float, ...] = (2.0, 0.0, 0.3, 0.2)
    """Its parameters, in PARAM_NAMES order."""
    traces_per_problem: int = 3
    max_steps: int = 20
    seed: int = 0
    out: Path = EXAMPLE / "synthetic" / "traces.jsonl"


def simulate(args: Args) -> list[dict]:
    sys.path.insert(0, str(EXAMPLE))
    from auto_psych_harness.contracts.sequential_step import SequentialStepContract
    from auto_psych_harness.families import get_family
    from g24_history import Snapshot
    from g24_policy import ExploreAction, MoveAction, SetSubgoalAction, legal_subgoal_states, realize_explore, \
        state_op_signatures
    from g24_sequence import Game24Sequence, _Trace, candidate_actions, encode_action, problem_id

    family = get_family("sequential_step")
    model = SequentialStepContract().load(EXAMPLE / "seeds" / "sequential_step" / f"{args.model}.py", family)
    params = dict(zip(model.param_names, args.params))
    rng = np.random.default_rng(args.seed)
    traces = []
    for p, start in enumerate(PROBLEMS):
        for j in range(args.traces_per_problem):
            trace, snapshot, visited, steps = _Trace(start), Snapshot(start, 24), [start], []
            for _ in range(args.max_steps):
                sequence = Game24Sequence([trace], np.array([[0, len(trace.steps)]]), np.array([problem_id(start)]))
                context = {"n_options": sequence.n_options(), "sequence": sequence}
                mixed = model.predict(params, context, 1)
                actions = candidate_actions(snapshot)
                total = mixed.sum()
                if total < 1e-12:
                    break
                grammar = np.array([not isinstance(a, SetSubgoalAction) for a in actions])
                probs = (1 - family.lapse) * mixed / total + family.lapse * grammar / grammar.sum()
                action = actions[int(rng.choice(len(actions), p=probs / probs.sum()))]
                position = snapshot.follower.position
                n_here = (len(visited) - 1) + len(state_op_signatures(position))
                if isinstance(action, SetSubgoalAction):
                    n_legal = n_here + len(legal_subgoal_states(action.goal_state))
                    reached = action.subgoal_state
                elif isinstance(action, MoveAction):
                    n_legal, reached = n_here, action.state
                else:
                    assert isinstance(action, ExploreAction)
                    n_legal, reached = n_here, realize_explore(action)[1]
                steps.append({"action": encode_action(action), "n_legal": n_legal, "legal": True})
                if reached not in visited:
                    visited.append(reached)
                trace.steps.append((action, n_legal))
                snapshot.observe(action)
                if isinstance(action, ExploreAction) and reached == (24,):
                    break
            traces.append({"trace": f"{p:02d}{j:02d}", "start": list(start), "steps": steps})
    return traces


def main(args: Args) -> None:
    traces = simulate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(t) + "\n" for t in traces))
    print(f"wrote {len(traces)} traces, {sum(len(t['steps']) for t in traces)} steps, to {args.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
