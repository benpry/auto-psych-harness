# Ported from think-aloud (sc:~/llm-verbal-protocol, commit 62c68ec9b), src/cog_models/library/task.py.
"""Game of 24 task semantics: the transition function over states.

Which states follow from a state (`generate_successors`), which states lead
into one (`generate_predecessors`), and the operations connecting a pair of
numbers (`combine_nums`). This is what the task *is*, not a claim about how
anyone searches it: the action grammar in `_policy` and the exact likelihood
in `_vectorized` are defined over these transitions, so every model is scored against the same
legal-move set. Frozen — changing it changes the objective rather than the
hypothesis. Contrast `heuristics.py`, which scores states and is meant to vary.
"""

import itertools


def generate_successors(state):
    """
    Generates all possible successor states from a given state by combining any two numbers
    using basic arithmetic operations.

    Parameters:
        state (Tuple[int]): The current state as a tuple of numbers.

    Returns:
        List[Dict]: A list of successor nodes with 'state' and 'operation' keys.
    """
    successors = []
    nums = list(state)
    # iterate over all unique combinations of numbers from set
    unique_combinations = []
    for a, b in itertools.combinations(nums, 2):
        if sorted([a, b]) not in unique_combinations:
            unique_combinations.append(sorted([a, b]))

    for a, b in unique_combinations:
        nums_copy = nums.copy()
        nums_copy.remove(a)
        nums_copy.remove(b)
        remaining = nums_copy

        # List of possible operations (equal signs not added for simplicity)
        operations = [
            (a + b, [a, "+", b, "=", str(a + b)]),
            (a * b, [a, "*", b, "=", str(a * b)]),
        ]

        if a <= b:
            operations.append((b - a, [b, "-", a, "=", str(b - a)]))
            if a != 0 and b % a == 0:
                operations.append((b // a, [b, "/", a, "=", str(b // a)]))
        else:
            operations.append((a - b, [a, "-", b, "=", str(a - b)]))
            if b != 0 and a % b == 0:
                operations.append((a // b, [a, "/", b, "=", str(a // b)]))

        # Add new successors
        for result, operation in operations:
            new_state = tuple(sorted(remaining + [result]))
            successors.append({"state": new_state, "operation": operation})

    # prune operations that use similar numbers and result in the same state
    duplicates_to_remove = set()
    operator_order = {"+": 1, "*": 2, "-": 3, "/": 4}
    groups = {}
    for i, successor in enumerate(successors):
        a = int(successor["operation"][0])
        b = int(successor["operation"][2])
        key = (successor["state"], frozenset([a, b]))
        if key not in groups:
            groups[key] = []
        groups[key].append(i)
    for indices in groups.values():
        if len(indices) > 1:
            selected = min(
                indices,
                key=lambda x: operator_order.get(successors[x]["operation"][1], 5),
            )
            for idx in indices:
                if idx != selected:
                    duplicates_to_remove.add(idx)
    duplicates = list(duplicates_to_remove)

    # remove duplicates
    successors = [state for i, state in enumerate(successors) if i not in duplicates]

    # convert operations to strings
    for successor in successors:
        successor["operation"] = "".join(
            [str(element) for element in successor["operation"]]
        )

    return successors


def generate_predecessors(state):
    """Generate all possible predecessor states that could lead to the given state.

    Args:
        state (tuple): A tuple of integers representing the current state

    Returns:
        list: List of dictionaries containing predecessor states and the operations that led to current state
    """
    predecessors = []

    # For each number in the state
    for target in state:
        # Try all pairs of numbers that could combine to make this target
        for a in range(1, target + 1):
            for b in range(1, target + 1):
                # Get all possible operations between these numbers
                possible_ops = combine_nums(a, b)

                # Check if any operation results in our target
                for result, operation in possible_ops:
                    if result == target:
                        # Create the predecessor state by removing target and adding a,b
                        pred_nums = list(state)
                        pred_nums.remove(target)
                        pred_nums.extend([a, b])
                        pred_state = tuple(sorted(pred_nums))

                        predecessors.append(
                            {"state": pred_state, "operation": operation}
                        )

    # Remove duplicates
    seen = set()
    unique_predecessors = []
    for pred in predecessors:
        key = (pred["state"], pred["operation"])
        if key not in seen:
            seen.add(key)
            unique_predecessors.append(pred)

    return unique_predecessors


def combine_nums(a, b):
    # Implicitly makes assumptions about the order of operations and valid operations
    a = int(a)
    b = int(b)
    possible = [[a + b, f"{a}+{b}={a + b}"], [a * b, f"{a}*{b}={a * b}"]]
    if a <= b:
        possible.append([b - a, f"{b}-{a}={b - a}"])
        if a != 0 and b % a == 0:
            possible.append([b // a, f"{b}/{a}={round(b // a, 0)}"])
    else:
        possible.append([a - b, f"{a}-{b}={a - b}"])
        if b != 0 and a % b == 0:
            possible.append([a // b, f"{a}/{b}={round(a // b, 0)}"])
    return possible
