"""The Game of 24, ported from think-aloud: people's think-aloud search traces, one trial per step.

Participants saw four numbers and tried to make 24 with + - * /, thinking aloud; their transcripts
were coded into actions of a fixed grammar (explore an operation, move to a state already
reached, declare a subgoal). Models give the probability of each step's action
(`sequential_step` contract); the grouping unit is the problem, and steps are revealed in order
within each trace.

Data are not in the repository. `load_data` reads the JSON lines written by
`data_prep/export_traces.py` from `$GAME24_TRACES`, or from `data/traces.jsonl` beside this file
(gitignored). `task_synthetic.py` reads a small synthetic fixture instead.
"""

from g24_game import Game24Task

TASK = Game24Task()
