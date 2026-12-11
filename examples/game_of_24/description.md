# The Game of 24, thinking aloud

Each participant saw four numbers from 1 to 13 (for example 4 6 8 13) and tried to combine all
four into 24 with addition, subtraction, multiplication and division, using each number exactly
once. They thought aloud while they worked and had a time limit, so a trace ends when they found
24 or ran out of time, not when they chose to stop. Each participant solved several problems.

Their transcripts were coded into a sequence of actions:

- **explore**: try an operation on two numbers of the current state, giving a new state with
  three numbers (or two, or one). The searcher stays where it was and has now reached the result.
  People sometimes miscalculate; the action is the attempted operation.
- **move**: turn to a state already reached (to continue from it).
- **subgoal**: declare a state to work toward, one operation away from a goal (24 itself, or the
  current subgoal): "if I had 4 and 6 I could multiply".

One trial is one action. A model gives, at each step, the probability of each action the person
could take next, given everything they did before; the groups are problems, and held-out traces
are revealed one action at a time. There is no stop action: trace length is not modeled.

## The modeling library

Models import from the task's code (`task_code/` in your workspace): `g24_library` (the action
grammar, the task's transitions, state heuristics and subgoal trees) and `g24_vectorized` (array
helpers for `step_prob`: masked softmaxes, the search frontier, focus-then-operation choice,
path products, bottom-up recursions over the search tree). The module docstring of
`g24_arrays.py` describes every model function and every field of `step`, `tables` and
`versions`. The seeds in the zoo are worked examples (best-first, breadth- and depth-first
search, value-based tree search with feature dropout, backward subgoal search, plan-until-habit
and capacity-limited search).
