"""Tests for active-code complexity metrics and the no-hand-set-numbers gate."""

from __future__ import annotations

import ast
import math
import zlib

import pytest

from auto_psych_harness.complexity import (
    CodeComplexity,
    check_no_hand_set_numbers,
    find_hand_set_numbers,
    measure_complexity,
    strip_docstrings,
    try_measure_complexity,
)
from auto_psych_harness.errors import ContractViolation

SIMPLE_MODEL = '''"""A simple logistic model."""

import numpy as np

PARAMS = {"beta": (-10.0, 10.0)}


def predict(params, context):
    return 1.0 / (1.0 + np.exp(-params["beta"] * context["x"]))
'''

VERBOSE_PROSE_MODEL = '''"""A much longer module docstring explaining the entire cognitive theory.

It spans multiple paragraphs, includes equations like p = 1 / (1 + exp(-beta * x)),
and mentions numbers like 3.14159 and 42 in prose.
"""

# Top-level comment with lots of prose and numbers 999.5
import numpy as np

# Another comment explaining PARAMS
PARAMS = {"beta": (-10.0, 10.0)}  # inline comment


def predict(params, context):
    """Function docstring that should also be stripped before measuring complexity."""
    # Inline calculation comment
    return 1.0 / (1.0 + np.exp(-params["beta"] * context["x"]))
'''

RICHER_MODEL = '''"""A two-feature model with helper logic."""

import numpy as np

PARAMS = {"beta": (-10.0, 10.0), "gamma": (-10.0, 10.0)}


class Helper:
    """Class docstring should be stripped."""

    def combine(self, x, z, b, g):
        """Method docstring should be stripped."""
        return b * x + g * z


def predict(params, context):
    h = Helper()
    eta = h.combine(context["x"], context["z"], params["beta"], params["gamma"])
    return 1.0 / (1.0 + np.exp(-eta))
'''


def test_prose_comments_and_docstrings_do_not_inflate_complexity():
    c_simple = measure_complexity(SIMPLE_MODEL)
    c_verbose = measure_complexity(VERBOSE_PROSE_MODEL)

    assert c_simple == c_verbose
    assert c_simple.active_lines > 0
    assert c_simple.ast_nodes > 0
    assert c_simple.halstead_volume > 0.0
    assert c_simple.zlib_bytes > 0
    assert c_simple.n_params == 1
    assert c_simple.hand_set_numbers == []


def test_metrics_match_stripped_ast_definitions():
    c = measure_complexity(RICHER_MODEL)
    stripped = strip_docstrings(ast.parse(RICHER_MODEL))
    unparsed = ast.unparse(stripped)

    assert c.active_lines == sum(1 for line in unparsed.splitlines() if line.strip())
    assert c.zlib_bytes == len(zlib.compress(unparsed.encode("utf-8")))
    assert c.ast_nodes == sum(1 for node in ast.walk(stripped) if not isinstance(node, ast.Module))
    assert c.n_params == 2
    assert c.halstead_volume > measure_complexity(SIMPLE_MODEL).halstead_volume
    assert c.ast_nodes > measure_complexity(SIMPLE_MODEL).ast_nodes
    assert c.active_lines > measure_complexity(SIMPLE_MODEL).active_lines


def test_empty_and_docstring_only_files_have_zero_volume():
    for src in ("", '"""Only a docstring."""\n# and a comment\n'):
        c = measure_complexity(src)
        assert c.active_lines == 0
        assert c.ast_nodes == 0
        assert c.halstead_volume == 0.0
        assert c.zlib_bytes == len(zlib.compress(b""))
        assert c.n_params == 0
        assert c.hand_set_numbers == []


def test_docstring_only_function_and_class_unparse_cleanly():
    src = '''"""Module."""
class C:
    """Only doc."""

def f():
    """Only doc."""
'''
    c = measure_complexity(src)
    assert c.active_lines > 0
    assert c.ast_nodes > 0


def test_measure_complexity_accepts_bytes_and_explicit_n_params():
    c = measure_complexity(SIMPLE_MODEL.encode("utf-8"), n_params=3)
    assert c.n_params == 3


def test_code_complexity_round_trips_via_record():
    c = CodeComplexity(
        active_lines=10,
        ast_nodes=42,
        halstead_volume=123.45,
        zlib_bytes=99,
        n_params=2,
        hand_set_numbers=[(9, 0.25), (14, -3)],
    )
    rec = c.to_record()
    assert rec == {
        "active_lines": 10,
        "ast_nodes": 42,
        "halstead_volume": 123.45,
        "zlib_bytes": 99,
        "n_params": 2,
        "hand_set_numbers": [[9, 0.25], [14, -3]],
    }
    restored = CodeComplexity.from_record(rec)
    assert restored == c
    assert isinstance(restored.hand_set_numbers[0][1], float)
    assert isinstance(restored.hand_set_numbers[1][1], int)


def test_find_hand_set_numbers_allows_params_and_benign_structural_constants():
    src = '''"""Allowed constants."""
import numpy as np

PARAMS = {
    "a": (-10.0, 10.0),
    "b": (0.001, 0.999),
    "c": (-5, 5),
}


def predict(params, context):
    flag = True
    other = False
    arr = context["x"]
    first = arr[0]
    third = arr[3]
    last_two = arr[-2]
    sliced = arr[1:5:2]
    grid = arr[:, 4]
    total = 0.0
    for i in range(5):
        total = total + 1.0 - 1.0 + 0 + 1 - 1 + (i ** 2)
    for j in range(2, 10, 3):
        total = total + (-1)
    return 1.0 / (1.0 + np.exp(-params["a"] * first + total * 0.0))
'''
    assert find_hand_set_numbers(ast.parse(src)) == []


def test_find_hand_set_numbers_flags_non_benign_literals_with_line_and_value():
    src = '''"""Model with hand-set constants."""
import numpy as np

PARAMS = {"beta": (-10.0, 10.0)}


def predict(params, context):
    lapse = 0.05
    scale = 2.0
    offset = -0.3
    k = 3
    neg_k = -2
    eps = 1e-8
    neg_eps = -1e-6
    small = 2e-6
    return (1.0 - lapse) / (1.0 + np.exp(-scale * params["beta"] * context["x"] + offset)) + k + neg_k + eps + small
'''
    found = find_hand_set_numbers(ast.parse(src))
    # Integers (shapes, axes, indices, counts) and epsilons of at most 1e-6 are exempt.
    assert found == [
        (8, 0.05),
        (9, 2.0),
        (10, -0.3),
        (15, 2e-6),
    ]


def test_find_hand_set_numbers_still_flags_non_index_expressions_inside_subscript_and_range():
    src = '''"""Sneaky literals inside subscript/range."""
PARAMS = {}

def predict(params, context):
    arr = context["x"]
    a = arr[int(3.5)]
    b = arr[0 + 7]
    for _ in range(int(4.2)):
        pass
    return a + b
'''
    found = find_hand_set_numbers(ast.parse(src))
    assert found == [(6, 3.5), (8, 4.2)]  # 0 + 7 is integers only, which are exempt


def test_find_hand_set_numbers_does_not_skip_local_variable_named_params():
    src = '''"""Local PARAMS should not bypass the gate."""
PARAMS = {"beta": (-10.0, 10.0)}

def predict(params, context):
    PARAMS = {"secret": 0.42}
    return context["x"] * PARAMS["secret"]
'''
    found = find_hand_set_numbers(ast.parse(src))
    assert found == [(5, 0.42)]


def test_check_no_hand_set_numbers_passes_clean_model_and_raises_contract_violation():
    check_no_hand_set_numbers(SIMPLE_MODEL, "model.py")

    bad = '''"""Bad."""
PARAMS = {"beta": (-10.0, 10.0)}

def predict(params, context):
    return 0.25 + 0.5 * params["beta"] * context["x"]
'''
    with pytest.raises(ContractViolation) as exc_info:
        check_no_hand_set_numbers(bad, "model.py")
    msg = str(exc_info.value)
    assert "model.py" in msg
    assert "line 5" in msg
    assert "0.25" in msg
    assert "0.5" in msg


def test_deep_expressions_are_checked_for_hand_set_numbers_without_recursion_error():
    terms = " + ".join(['context["x"]'] * 3000)
    src = f'PARAMS = {{}}\ndef predict(params, context):\n    return 0.5 * ({terms})\n'
    with pytest.raises(ContractViolation, match="0.5"):
        check_no_hand_set_numbers(src, "model.py")


def test_complexity_of_code_too_deep_to_walk_is_unknown_not_an_error():
    terms = " + ".join(['context["x"]'] * 3000)
    src = f'PARAMS = {{}}\ndef predict(params, context):\n    return {terms}\n'
    assert try_measure_complexity(src) is None
    assert try_measure_complexity(SIMPLE_MODEL) == measure_complexity(SIMPLE_MODEL)


def test_integer_literals_anywhere_are_not_hand_set_numbers():
    src = '''PARAMS = {"beta": (-10.0, 10.0)}

def predict(params, context):
    x = context["x"].reshape(-1, 3).sum(axis=1)
    return 1.0 / (1.0 + 10 ** (-params["beta"] * x / 4))
'''
    assert find_hand_set_numbers(ast.parse(src)) == []
