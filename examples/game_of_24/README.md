# Game of 24 (ported from think-aloud)

People's think-aloud search traces in the Game of 24, one trial per action, modeled under the
`sequential_step` contract and fitted by `jax_mle_screened`. This is a parity port of
think-aloud (`sc:~/llm-verbal-protocol`, commit 62c68ec9b): its frozen library (action grammar,
`History`, task transitions, parameter canonicalization), its heuristics and subgoal trees, and
its seven seed models, with the likelihood, lapse, latent filter and optimizer now in the
harness. Think-aloud's numbers stay reproducible from think-aloud itself; this copy checks the
harness against them.

## Files

- `task.py` (real data) and `task_synthetic.py` (the fixture) define `TASK`; both use
  `g24_game.py`. Everything `task.py` imports is task code, which agents see: `g24_library.py`
  and `g24_vectorized.py` are what models import, and `g24_arrays.py`'s docstring documents
  every model function and every field a model reads.
- `description.md`: the task, for agents. Think-aloud's six explore lenses are in `g24_game.py`.
- `seeds/sequential_step/`: think-aloud's literature and library seeds (`bfs`, `dfs`,
  `best_first`, `backward_subgoal`, `plan_until_habit`, `value_tree_search`,
  `capacity_limited`), unchanged but for their imports.
- `config.yaml`: the real data, with think-aloud's problem split at seed 0 (its `rep_0`); the
  stub agent writes nothing, so a run seeds the zoo and scores the lockbox.
- `config_synthetic.yaml`, `synthetic/traces.jsonl`, `proposals/`: the fixture (60 traces of 20
  problems simulated from `plan_until_habit` at known parameters by `data_gen/generate_synthetic.py`)
  and stub proposals, so the example runs end to end anywhere:

      uv run auto-psych-harness run --config examples/game_of_24/config_synthetic.yaml

- `data_prep/`: scripts that run in a think-aloud checkout (they need its annotation code).

## The real data

The traces are participant data and are not in this repository. They come from think-aloud's
coded transcripts,
`data/coded/full-experiment-gemini-transcription/full-experiment-gemini-transcription_model-claude-sonnet-4-6.csv`
on SC (6,234 traces of 200 problems; 125,538 scored steps). Export them from a think-aloud
checkout, in its environment:

    cd ~/llm-verbal-protocol
    uv run python <harness>/examples/game_of_24/data_prep/export_traces.py --coded <that csv> --out traces.jsonl

Then point the task at the file, either with `GAME24_TRACES=/path/to/traces.jsonl` or by putting
it at `examples/game_of_24/data/traces.jsonl` (the `data/` directory is gitignored):

    GAME24_TRACES=/path/to/traces.jsonl uv run auto-psych-harness run --config examples/game_of_24/config.yaml

## Parity

`data_prep/parity_reference.py` (also run in think-aloud) writes think-aloud's own numbers for
each seed: every step's log-likelihood at given fitted parameters, and a fresh fit (seed 0, one
worker) with its hidden-split score. Put the result beside the traces as
`parity_reference.json` (or set `GAME24_PARITY_REFERENCE`); then

    uv run pytest tests/test_game_of_24.py -m slow -s

checks that the harness scores every real step as think-aloud does and that its fit and
held-out score match. Without the data these tests skip.

## Differences from think-aloud

None changes a seed's score. An action outside a step's candidate list (a slip, a subgoal of
an earlier subgoal) gets probability 0 by construction; think-aloud scored whatever `step_prob`
gave it, which its contract also required to be 0. A person's subgoal can hold a fraction; its
own subgoals are not candidates (think-aloud built candidate lists only for its own simulated
traces, which never hold one). The heuristics run without numba. Think-aloud's float32 screen
with several workers is not ported: the fit is its one-worker path.
