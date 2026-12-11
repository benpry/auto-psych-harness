# Ported from think-aloud (sc:~/llm-verbal-protocol, commit 62c68ec9b), src/cog_models/library/_history.py.
"""The parameter-free structure of a set of traces, compiled once.

Everything a policy can know about the past at a step is what the person did,
so none of it depends on the parameters. `History.build` replays each compiled
trace once under the action grammar (`TraceFollower`) and records it as arrays
a vectorized model reads:

- a table of every state touched, its size, and its operations (in
  `state_op_signatures` order) with their operators and results;
- per scored step: its trace, the position, the observed action (kind, the
  operation's index at the position, the state moved to, the subgoal declared
  and the goal it is a subgoal of), the state the searcher had just moved to,
  the subgoal it last declared, and the lapse bookkeeping of `compile_trace`;
- the frontier view: each trace's visited states as slots, and per step's
  context (the snapshot before the action) which slots were visited and which
  of their operations tried;
- the tree view: node versions — a visited state with what was tried from it
  and the versions of its visited children — hash-consed across all traces and
  sorted by size, so children come first; and per step the versions of the
  start, the position, the state moved to and the state just moved to, with
  every path from the start's version to the action's along tried edges.

`History.candidates` records the same for sampling: one context per live
trace and a step for every action there — the legal moves and explores, and
the subgoals of the target and of the current subgoal.

Frozen, like `_policy`: what it records is what the person did.
"""

from functools import lru_cache

import numpy as np

from g24_policy import (
    ExploreAction,
    MoveAction,
    OtherAction,
    SetSubgoalAction,
    TraceFollower,
    legal_actions,
    legal_subgoal_states,
    realize_explore,
    state_op_signatures,
)

MOVE, EXPLORE, SUBGOAL = 1, 2, 3          # step kinds (0: padding)
UNVISITED, TERMINAL, CHILD = 0, 1, 2      # an operation's result, in a version
OPERATORS = "+-*/"                        # an operation's operator, by index


class Snapshot:
    """What a history knows before each action: where the searcher stands and
    what it reached (the follower), what was tried from each state and how
    many explores each state has had (repeats included), the state it had
    just moved to, and the subgoal it last declared."""

    def __init__(self, start: tuple, target: int) -> None:
        self.follower, self.tried, self.explored, self.moved = TraceFollower(start, target), {}, {}, None
        self.subgoal = None

    def observe(self, action) -> None:
        if isinstance(action, SetSubgoalAction):
            self.subgoal = action.subgoal_state
        elif isinstance(action, MoveAction):
            self.moved = action.state if len(action.state) > 1 else None
        elif isinstance(action, ExploreAction):
            self.moved = None
            self.tried.setdefault(action.from_state, set()).add(action.op_sig)
            self.explored[action.from_state] = self.explored.get(action.from_state, 0) + 1
        self.follower.observe(action)


_EMPTY_PATHS: list = []


@lru_cache(maxsize=None)
def _state_ops(state: tuple) -> tuple[tuple, tuple, tuple, list[int]]:
    """Cached per-state operations, results, signatures, and operator indices."""
    actions = state_op_signatures(state) if len(state) > 1 else ()
    results = tuple(realize_explore(a)[1] for a in actions)
    sigs = tuple(a.op_sig for a in actions)
    operators = [OPERATORS.index(sig[1]) for sig in sigs]
    return actions, results, sigs, operators


def _pow4(n: int, minimum: int) -> int:
    size = minimum
    while size < n:
        size *= 4
    return size


def _padded(name: str, n: int) -> int:
    """Coarse power-of-4 bucket padding without monotonic ratcheting: sparse
    tails shrink back down while keeping the Cartesian product of JIT-compiled
    shapes small across steps and parameter vectors."""
    if name == "operations":
        return 24 if n <= 24 else _pow4(n, 32)
    if name == "depth":
        return 2 if n <= 2 else _pow4(n, 4)
    if name == "paths":
        return _pow4(n, 16)
    if name == "states":
        return _pow4(n, 256)
    if name == "slots":
        return _pow4(n, 64)
    if name in ("contexts", "traces"):
        return _pow4(n, 16)
    if name == "steps":
        return _pow4(n, 256)
    if name == "length":
        return _pow4(n, 64)
    if name.startswith("level "):
        return _pow4(n, 64)
    return _pow4(n, 16)


# A step's fields: its own, and those it takes from its context.
_STEP_FIELDS = ("trace", "context", "kind", "op", "move_to", "move_slot", "result_slot", "subgoal_to", "subgoal_of",
                "subgoal_legal", "action_v", "paths")
_CONTEXT_FIELDS = ("position", "moved", "reached", "subgoal", "n_legal", "position_slot", "moved_slot", "reached_slot",
                   "root_v", "position_v", "moved_v")


def subgoal_is_goal(current, target: int) -> bool:
    """Whether the current subgoal's own subgoals are candidates: it is not the target, holds
    fewer than four numbers, and (a condition added in the port, since think-aloud built
    candidates only for its own simulated traces) holds whole numbers only, which is all
    `legal_subgoal_states` can decompose. A person's subgoal can hold a fraction."""
    return (current not in (None, (target,)) and len(current) < 4
            and all(float(n).is_integer() for n in current))


class History:
    def __init__(self, target: int):
        self.target = target
        self.states: list[tuple] = []
        self._ids: dict[tuple, int] = {}
        self._goals: dict[int, tuple] = {}   # goal state id -> its legal subgoals (counted, not tabled)
        self._ops: dict[tuple, tuple] = {}
        self._op_index: dict[tuple, dict] = {}
        self._keys: dict[tuple, int] = {}
        self._versions: list[tuple] = []   # (state id, tried, children, kinds)
        self._root_paths: dict[int, dict[int, list]] = {}
        self._contexts: list[tuple] = []   # (visited slots, tried (slot, op) pairs, {slot: explores})
        self._context_fields = {name: [] for name in _CONTEXT_FIELDS}
        self._steps = {name: [] for name in _STEP_FIELDS}
        self._traces: list[tuple] = []     # (start id, slot state ids, n steps)

    @classmethod
    def build(cls, compiled: list[tuple], target: int = 24, *, pad: bool = False) -> "History":
        """The History of `compiled` traces. With `pad` (added in the port), its
        arrays are padded to bucketed shapes as `candidates` pads them, so that
        repeated calls reuse compiled code; padded steps have kind 0."""
        history = cls(target)
        history._goal((target,))
        for start, steps in compiled:
            history._add_trace(start, steps)
        history._finish(pad=pad)
        return history

    @classmethod
    def candidates(
        cls,
        snapshots: list[Snapshot],
        target: int = 24,
        *,
        include_subgoals: bool = True,
        need_versions: bool = True,
    ) -> "History":
        """One context per snapshot and a step for each action at it
        (`actions[i]`): the legal actions, in `legal_actions` order, then
        (when `include_subgoals` is True) the subgoals of the target and of
        the current subgoal (if it holds fewer than four numbers). Padded to
        bucketed shapes so that repeated calls reuse compiled code."""
        history = cls(target)
        history._goal((target,))
        history.actions = []
        for trace, snapshot in enumerate(snapshots):
            follower = snapshot.follower
            slots = {state: i for i, state in enumerate(follower.visited)}
            for state in slots:
                history._operations(state)
            actions = legal_actions(follower.position, list(follower.visited))
            context = history._context(trace, snapshot, slots, n_legal=len(actions), need_versions=need_versions)
            explores = len(history._operations(follower.position)[0])
            n_moves = len(actions) - explores
            if n_moves:
                move_states = [a.state for a in actions[:n_moves]]
                move_tos = [history._state(s) for s in move_states]
                move_slots = [slots[s] for s in move_states]
                if need_versions:
                    ver_fn = context["version"]
                    move_vs = [ver_fn(s) for s in move_states]
                    move_paths = [history._paths_to(context, v) for v in move_vs]
                else:
                    move_vs = [-1] * n_moves
                    move_paths = [_EMPTY_PATHS] * n_moves
                history._append(
                    context, n_moves,
                    kind=[MOVE] * n_moves, op=[-1] * n_moves,
                    move_to=move_tos, move_slot=move_slots, result_slot=[-1] * n_moves,
                    subgoal_to=[-1] * n_moves, subgoal_of=[-1] * n_moves, subgoal_legal=[0] * n_moves,
                    action_v=move_vs, paths=move_paths,
                )
            if explores:
                pos_v = context["position_v"]   # every explore's node: the position's version
                results = history._operations(follower.position)[1]
                pos_paths = history._paths_to(context, pos_v) if need_versions else _EMPTY_PATHS
                history._append(context, explores, kind=[EXPLORE] * explores, op=range(explores),
                                move_to=[-1] * explores, move_slot=[-1] * explores,
                                result_slot=[slots.get(r, len(slots)) for r in results], subgoal_to=[-1] * explores,
                                subgoal_of=[-1] * explores, subgoal_legal=[0] * explores, action_v=[pos_v] * explores,
                                paths=[pos_paths] * explores)
            if include_subgoals:
                # A subgoal of a four-number state would hold five numbers, which no state of the task does.
                current = snapshot.subgoal
                goals = [(history.target,)] + ([current] if subgoal_is_goal(current, history.target) else [])
                subgoals = [SetSubgoalAction(sg, goal) for goal in goals for sg in legal_subgoal_states(goal)]
                if subgoals:
                    pos_v = context["position_v"]
                    pos_paths = history._paths_to(context, pos_v) if need_versions else _EMPTY_PATHS
                    sg_to = [history._state(a.subgoal_state) for a in subgoals]
                    sg_of = [history._goal(a.goal_state) for a in subgoals]
                    sg_legal = [int(a.subgoal_state in history._goals[g]) for a, g in zip(subgoals, sg_of)]
                    n_sg = len(subgoals)
                    history._append(
                        context, n_sg,
                        kind=[SUBGOAL] * n_sg, op=[-1] * n_sg,
                        move_to=[-1] * n_sg, move_slot=[-1] * n_sg, result_slot=[-1] * n_sg,
                        subgoal_to=sg_to, subgoal_of=sg_of, subgoal_legal=sg_legal,
                        action_v=[pos_v] * n_sg, paths=[pos_paths] * n_sg,
                    )
                actions = actions + subgoals
            history.actions.append(actions)
            history._traces.append((history._state(follower.start), [history._state(s) for s in slots], len(actions)))
        history._finish(pad=True)
        return history

    # -- states and versions ---------------------------------------------------

    def _state(self, state: tuple) -> int:
        if state not in self._ids:
            self._ids[state] = len(self.states)
            self.states.append(state)
        return self._ids[state]

    def _goal(self, goal: tuple) -> int:
        i = self._state(goal)
        if i not in self._goals:
            self._goals[i] = legal_subgoal_states(goal)
        return i

    def _operations(self, state: tuple) -> tuple:
        if state not in self._ops:
            actions, results, sigs, operators = _state_ops(state)
            self._ops[state] = (actions, results, sigs, operators)
            self._op_index[state] = {a: k for k, a in enumerate(actions)}
            for result in results:
                self._state(result)
        return self._ops[state]

    def _version(self, state: tuple, visited, tried: dict, memo: dict) -> int:
        """The id of a multi-number state's current version."""
        if state not in memo:
            _, results, sigs, _ = self._operations(state)
            kinds, children = [], []
            for result in results:
                if result not in visited:
                    kinds.append(UNVISITED), children.append(-1)
                elif len(result) == 1:
                    kinds.append(TERMINAL), children.append(-1)
                else:
                    kinds.append(CHILD), children.append(self._version(result, visited, tried, memo))
            here = tried.get(state, ())
            key = (self._state(state), tuple(sig in here for sig in sigs), tuple(children), tuple(kinds))
            if key not in self._keys:
                self._keys[key] = len(self._versions)
                self._versions.append(key)
            memo[state] = self._keys[key]
        return memo[state]

    def _all_paths_from(self, root: int) -> dict[int, list[list[tuple[int, int]]]]:
        """Every path of tried edges (the first tried operation into each
        child) from version `root` to every reachable version, computed in one
        DAG pass and memoized by `root`."""
        cached = self._root_paths.get(root)
        if cached is not None:
            return cached
        paths: dict[int, list[list[tuple[int, int]]]] = {root: [[]]}
        versions = self._versions

        def dfs(node: int, prefix: list[tuple[int, int]]) -> None:
            _, tried, children, kinds = versions[node]
            seen: set[int] = set()
            for k, (t, child, kind) in enumerate(zip(tried, children, kinds)):
                if t and kind == CHILD and child not in seen:
                    seen.add(child)
                    next_prefix = prefix + [(node, k)]
                    paths.setdefault(child, []).append(next_prefix)
                    dfs(child, next_prefix)

        dfs(root, [])
        self._root_paths[root] = paths
        return paths

    # -- traces ----------------------------------------------------------------

    def _add_trace(self, start: tuple, steps: list) -> None:
        trace = len(self._traces)
        replay = TraceFollower(start, self.target)
        for step in steps:
            if not isinstance(step.action, OtherAction):
                replay.observe(step.action)
        slots = {state: i for i, state in enumerate(replay.visited)}
        for state in slots:
            self._operations(state)

        snapshot, n = Snapshot(start, self.target), 0
        for step in steps:
            if isinstance(step.action, OtherAction):
                continue
            record = self._context(trace, snapshot, slots,
                                   n_legal=step.n_legal if step.action_is_legal else step.n_legal + 1)
            self._step(record, step.action, snapshot, slots)
            snapshot.observe(step.action)
            n += 1
        self._traces.append((self._state(start), [self._state(s) for s in slots], n))

    def _context(
        self, trace: int, snapshot: Snapshot, slots: dict, *, n_legal: int, need_versions: bool = True
    ) -> dict:
        """The snapshot before an action, as a context; returns the fields its
        steps share."""
        follower, tried, moved = snapshot.follower, snapshot.tried, snapshot.moved
        position = follower.position
        self._contexts.append(([slots[s] for s in follower.visited],
                               [(slots[s], k) for s, sigs in tried.items()
                                for k, sig in enumerate(self._operations(s)[2]) if sig in sigs],
                               {slots[s]: n for s, n in snapshot.explored.items()}))
        if need_versions:
            memo = {}
            version = lambda s: self._version(s, follower.visited, tried, memo) if len(s) > 1 else -1
            root_v = version(follower.start)
            position_v = version(position)
            moved_v = -1 if moved is None else version(moved)
        else:
            version = lambda s: -1
            root_v = position_v = moved_v = -1
        fields = dict(position=self._state(position), moved=-1 if moved is None else self._state(moved),
                      reached=self._state(follower.reached),
                      subgoal=-1 if snapshot.subgoal is None else self._state(snapshot.subgoal),
                      n_legal=n_legal, position_slot=slots[position],
                      moved_slot=-1 if moved is None else slots[moved], reached_slot=slots[follower.reached],
                      root_v=root_v, position_v=position_v, moved_v=moved_v)
        for name, value in fields.items():
            self._context_fields[name].append(value)
        return fields | dict(trace=trace, index=len(self._contexts) - 1, version=version)

    def _paths_to(self, context: dict, target: int) -> list:
        root_v = context["root_v"]
        if target < 0 or root_v < 0:
            return _EMPTY_PATHS
        return self._all_paths_from(root_v).get(target, _EMPTY_PATHS)

    def _append(self, context: dict, n: int, **columns) -> None:
        """`n` steps in `context`, their own fields given as columns."""
        self._steps["trace"] += [context["trace"]] * n
        self._steps["context"] += [context["index"]] * n
        for name, values in columns.items():
            self._steps[name] += values

    def _step(self, context: dict, action, snapshot: Snapshot, slots: dict) -> None:
        """A step taking `action` in `context`."""
        follower = snapshot.follower
        kind, op, move_to, move_slot, result_slot, subgoal_to, subgoal_of, legal = SUBGOAL, -1, -1, -1, -1, -1, -1, 0
        if isinstance(action, SetSubgoalAction):
            subgoal_to, subgoal_of = self._state(action.subgoal_state), self._goal(action.goal_state)
            legal = int(action.subgoal_state in self._goals[subgoal_of])
            target = context["position_v"]
        elif isinstance(action, MoveAction):   # a move's node is its visited destination, if any
            kind, move_to, move_slot = MOVE, self._state(action.state), slots[action.state]
            target = context["version"](action.state) if action.state in follower.visited else -1
        else:
            if isinstance(action, ExploreAction):
                kind = EXPLORE
                op = self._op_index[follower.position].get(action, -1) if action.from_state == follower.position else -1
                try:   # the slot the result occupies after the action: its own, or the next one
                    result_slot = slots.get(realize_explore(action)[1], len(follower.visited))
                except ValueError:   # an inexact division: no state results
                    pass
            target = context["position_v"]
        self._append(context, 1, kind=[kind], op=[op], move_to=[move_to], move_slot=[move_slot], result_slot=[result_slot],
                     subgoal_to=[subgoal_to], subgoal_of=[subgoal_of], subgoal_legal=[legal], action_v=[target],
                     paths=[self._paths_to(context, target)])

    # -- arrays ----------------------------------------------------------------

    def _finish(self, pad: bool = False) -> None:
        """The arrays. With `pad`, every dimension (and each level's block of
        versions) is rounded up by `_padded` with inert entries: copies of a
        real state or version, steps of kind 0, empty slots and paths."""
        size = _padded if pad else (lambda name, n: n)
        # Operations are tabled for the states whose operations were taken up
        # (every visited state); their results are leaves of the table.
        K = size("operations", max(len(entry[0]) for entry in self._ops.values()))
        states = self.states + [self.states[0]] * (size("states", len(self.states)) - len(self.states))
        S = len(states)
        self.n_numbers = np.array([len(s) for s in states])
        self.is_target = np.array([s == (self.target,) for s in states])
        self.numbers = np.array([list(s) + [0] * (4 - len(s)) for s in states], float)
        self.n_subgoals = np.zeros(S, int)
        for goal, subgoals in self._goals.items():
            self.n_subgoals[goal] = len(subgoals)
        self.op_result, self.op_valid = np.full((S, K), -1), np.zeros((S, K), bool)
        self.op_operator = np.full((S, K), -1)
        for state, (_, results, _, operators) in self._ops.items():
            i = self._ids[state]
            if results:
                self.op_result[i, :len(results)] = [self._ids[r] for r in results]
                self.op_valid[i, :len(results)] = True
                self.op_operator[i, :len(operators)] = operators
        for table in (self.op_result, self.op_valid, self.op_operator):
            table[len(self.states):] = table[0]
        self.states = states

        # Versions, sorted by size so that a version's children come before it;
        # each level padded with copies of its first version, which nothing references.
        by_size: dict[int, list[int]] = {}
        for v in sorted(range(len(self._versions)), key=lambda v: self.n_numbers[self._versions[v][0]]):
            by_size.setdefault(int(self.n_numbers[self._versions[v][0]]), []).append(v)
        order, self.levels = [], []
        for n, block in by_size.items():
            block = block + [block[0]] * (size(f"level {n}", len(block)) - len(block))
            self.levels.append((n, len(order), len(order) + len(block)))
            order += block
        self.levels = tuple(self.levels)
        new = np.empty(len(self._versions), int)
        for i, v in reversed(list(enumerate(order))):
            new[v] = i
        V = len(order)
        self.version_state = np.array([self._versions[v][0] for v in order], dtype=int)
        self.version_tried, self.version_child = np.zeros((V, K), bool), np.full((V, K), -1)
        self.version_kind = np.full((V, K), UNVISITED)
        rows = [self._versions[v] for v in order]
        lengths = np.array([len(tried) for _, tried, _, _ in rows], int)
        at = (np.repeat(np.arange(V), lengths), np.concatenate([np.arange(n) for n in lengths] + [np.zeros(0, int)]))
        flat = lambda i: np.fromiter((x for row in rows for x in row[i]), int, count=int(lengths.sum()))
        self.version_tried[at], self.version_kind[at] = flat(1).astype(bool), flat(3)
        self.version_child[at] = np.append(new, -1)[flat(2)]

        # Steps, trace-major, and their contexts.
        steps, n_steps = self._steps, len(self._steps["trace"])
        N, C, T = size("steps", n_steps), size("contexts", len(self._contexts)), size("traces", len(self._traces))
        # A sampling history keeps a spare slot, for an explore's new result.
        M = size("slots", max(len(slots) for _, slots, _ in self._traces) + pad)
        unique_paths = {id(p): p for p in steps["paths"]}.values()
        P = size("paths", max(1, max((len(p) for p in unique_paths), default=1)))
        D = size("depth", max(1, max((len(path) for p in unique_paths for path in p), default=1)))
        renumbered = np.append(new, -1)    # index -1 stays -1
        column = lambda values, fill: np.concatenate([np.asarray(values, int), np.full(N - n_steps, fill, int)])
        self.step_trace, self.step_context = column(steps["trace"], 0), column(steps["context"], 0)
        self.step_kind, self.step_op = column(steps["kind"], 0), column(steps["op"], -1)
        self.step_move_to, self.step_move_slot = column(steps["move_to"], 0), column(steps["move_slot"], 0)
        self.step_result_slot = column(steps["result_slot"], -1)
        self.step_subgoal_to, self.step_subgoal_of = column(steps["subgoal_to"], -1), column(steps["subgoal_of"], -1)
        self.step_subgoal_legal = column(steps["subgoal_legal"], 0).astype(bool)
        self.step_action_v = renumbered[column(steps["action_v"], -1)]
        context = {name: np.asarray(values, int) for name, values in self._context_fields.items()}
        for name in ("position", "moved", "reached", "subgoal", "position_slot", "moved_slot", "reached_slot"):
            setattr(self, f"step_{name}", context[name][self.step_context])
        for name in ("root_v", "position_v", "moved_v"):
            setattr(self, f"step_{name}", renumbered[context[name][self.step_context]])
        self.step_n_legal = np.where(np.arange(N) < n_steps, context["n_legal"][self.step_context], 1).astype(float)
        self.context_visited, self.context_tried = np.zeros((C, M), bool), np.zeros((C, M, K), bool)
        self.context_explored = np.zeros((C, M), int)
        for c, (visited, tried, explored) in enumerate(self._contexts):
            self.context_visited[c, visited] = True
            for slot, k in tried:
                self.context_tried[c, slot, k] = True
            for slot, n in explored.items():
                self.context_explored[c, slot] = n
        self.path_version, self.path_op = np.full((N, P, D), -1), np.full((N, P, D), -1)
        self.path_ok = np.zeros((N, P), bool)
        rows: dict[int, list[int]] = {}     # steps sharing a list of paths share its arrays
        for i, paths in enumerate(steps["paths"]):
            rows.setdefault(id(paths), []).append(i)
        for paths, steps_with in zip(unique_paths, rows.values()):
            for j, path in enumerate(paths):
                self.path_ok[steps_with, j] = True
                for d, (v, k) in enumerate(path):
                    self.path_version[steps_with, j, d], self.path_op[steps_with, j, d] = new[v], k

        self.trace_start = np.array([start for start, _, _ in self._traces] + [0] * (T - len(self._traces)))
        self.trace_length = np.array([n for _, _, n in self._traces] + [0] * (T - len(self._traces)))
        self.trace_slots = np.full((T, M), -1)
        for t, (_, slots, _) in enumerate(self._traces):
            self.trace_slots[t, :len(slots)] = slots
        self.max_length = size("length", max(1, int(self.trace_length.max(initial=0))))
        self.step_t = np.concatenate([np.arange(n) for n in self.trace_length] + [np.zeros(N - n_steps, int)])
        del self._steps, self._keys, self._contexts, self._context_fields, self._root_paths
