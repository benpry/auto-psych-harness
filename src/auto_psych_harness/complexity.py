"""Active-code complexity metrics and the optional ``no_hand_set_numbers`` gate.

Complexity is measured on the parsed AST after stripping module, class, and
function docstrings (Python's parser already strips comments), so explanatory
prose never inflates code size.

A hand-set number (:func:`find_hand_set_numbers`) is a ``float`` literal outside the
top-level ``PARAMS`` assignment, signed if written with unary ``-``, other than
``0.0``, ``1.0``, ``-1.0`` and epsilons of at most ``1e-6`` in size. Integer
literals are exempt: shapes, axes, indices and counts are legitimate. The gate is a
heuristic, not a proof: ``1 / 2``, ``float("0.3")`` or ``math.pi`` evade it, and so do
an exempt epsilon used as a scale (``x * 1e-7``, ``1 / 1e-7``) and complex literals
(``0.3j``), which are not floats.
"""

from __future__ import annotations

import ast
import copy
import math
import zlib
from dataclasses import dataclass
from typing import Any

from auto_psych_harness.errors import ContractViolation

BENIGN_FLOATS = (0.0, 1.0, -1.0)
EPSILON_MAX = 1e-6  # a float literal this small (in absolute value) is a numerical epsilon
# ...and exempt even where it scales a value (``x * 1e-7``, ``1 / 1e-7``), which evades the gate.


@dataclass(frozen=True)
class CodeComplexity:
    """Active-code complexity measurements for one model file."""

    active_lines: int
    ast_nodes: int
    halstead_volume: float
    zlib_bytes: int
    n_params: int
    hand_set_numbers: list[tuple[int, float | int]]

    def to_record(self) -> dict[str, Any]:
        return {
            "active_lines": int(self.active_lines),
            "ast_nodes": int(self.ast_nodes),
            "halstead_volume": float(self.halstead_volume),
            "zlib_bytes": int(self.zlib_bytes),
            "n_params": int(self.n_params),
            "hand_set_numbers": [[int(line), val] for line, val in self.hand_set_numbers],
        }

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "CodeComplexity":
        return cls(
            active_lines=int(record["active_lines"]),
            ast_nodes=int(record["ast_nodes"]),
            halstead_volume=float(record["halstead_volume"]),
            zlib_bytes=int(record["zlib_bytes"]),
            n_params=int(record["n_params"]),
            hand_set_numbers=[(int(line), val) for line, val in record["hand_set_numbers"]],
        )


def _is_docstring_stmt(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def strip_docstrings(tree: ast.Module) -> ast.Module:
    """Return a copy of ``tree`` with module, class, and function docstrings removed."""
    cleaned = copy.deepcopy(tree)
    for node in ast.walk(cleaned):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and _is_docstring_stmt(node.body[0]):
                node.body = node.body[1:]
                if not node.body and not isinstance(node, ast.Module):
                    node.body = [ast.Pass()]
    return cleaned


_SIMPLE_OP_NODES = (
    ast.If,
    ast.IfExp,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Return,
    ast.Yield,
    ast.YieldFrom,
    ast.Raise,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.Call,
    ast.Subscript,
    ast.Attribute,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.Assert,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Delete,
    ast.NamedExpr,
)


def _halstead_volume(tree: ast.Module) -> float:
    """Standard Halstead volume ``N * log2(n)`` over AST operators and operands."""
    operators: list[str] = []
    operands: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            operators.append(f"BinOp:{type(node.op).__name__}")
        elif isinstance(node, ast.UnaryOp):
            operators.append(f"UnaryOp:{type(node.op).__name__}")
        elif isinstance(node, ast.BoolOp):
            operators.append(f"BoolOp:{type(node.op).__name__}")
        elif isinstance(node, ast.Compare):
            for op in node.ops:
                operators.append(f"Cmp:{type(op).__name__}")
        elif isinstance(node, ast.AugAssign):
            operators.append(f"AugAssign:{type(node.op).__name__}")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            operators.append("Assign")
        elif isinstance(node, _SIMPLE_OP_NODES):
            operators.append(type(node).__name__)

        if isinstance(node, ast.Name):
            operands.append(f"Name:{node.id}")
        elif isinstance(node, ast.Constant):
            operands.append(f"Const:{type(node.value).__name__}:{node.value!r}")
        elif isinstance(node, ast.arg):
            operands.append(f"Arg:{node.arg}")
        elif isinstance(node, ast.Attribute):
            operands.append(f"Attr:{node.attr}")
        elif isinstance(node, ast.alias):
            operands.append(f"Alias:{node.asname or node.name}")
        elif isinstance(node, ast.keyword) and node.arg is not None:
            operands.append(f"Kw:{node.arg}")

    total = len(operators) + len(operands)
    vocab = len(set(operators)) + len(set(operands))
    if total == 0 or vocab <= 1:
        return 0.0
    return float(total * math.log2(vocab))


def _is_top_level_params_assign(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == "PARAMS" for t in stmt.targets)
    if isinstance(stmt, ast.AnnAssign):
        return isinstance(stmt.target, ast.Name) and stmt.target.id == "PARAMS"
    return False


def _declared_params_count(tree: ast.Module) -> int:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PARAMS" for t in stmt.targets):
            if isinstance(stmt.value, ast.Dict):
                return len(stmt.value.keys)
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "PARAMS"
            and isinstance(stmt.value, ast.Dict)
        ):
            return len(stmt.value.keys)
    return 0


def find_hand_set_numbers(tree: ast.Module) -> list[tuple[int, float]]:
    """Return ``(lineno, value)`` for every hand-set number (see the module docstring)
    outside top-level ``PARAMS``, in source order. The walk is iterative, so no
    expression is too long for it."""
    found: list[tuple[int, float]] = []
    stack: list[ast.AST] = [stmt for stmt in reversed(tree.body) if not _is_top_level_params_assign(stmt)]
    while stack:
        node = stack.pop()
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
                and isinstance(node.operand, ast.Constant)):
            value, lineno = node.operand.value, node.lineno
            if isinstance(node.op, ast.USub) and isinstance(value, float):
                value = -value
        elif isinstance(node, ast.Constant):
            value, lineno = node.value, node.lineno
        else:
            stack.extend(reversed(list(ast.iter_child_nodes(node))))
            continue
        if isinstance(value, float) and value not in BENIGN_FLOATS and abs(value) > EPSILON_MAX:
            found.append((lineno, value))
    return found


def measure_complexity(source: bytes | str, *, n_params: int | None = None) -> CodeComplexity:
    """Compute active-code complexity metrics from Python ``source``."""
    text = source.decode("utf-8") if isinstance(source, bytes) else source
    tree = ast.parse(text)
    stripped = strip_docstrings(tree)
    unparsed = ast.unparse(stripped)
    active_lines = sum(1 for line in unparsed.splitlines() if line.strip())
    ast_nodes = sum(1 for node in ast.walk(stripped) if not isinstance(node, ast.Module))
    halstead = _halstead_volume(stripped)
    zlib_bytes = len(zlib.compress(unparsed.encode("utf-8")))
    params_count = _declared_params_count(tree) if n_params is None else int(n_params)
    hand_set = find_hand_set_numbers(tree)
    return CodeComplexity(
        active_lines=active_lines,
        ast_nodes=ast_nodes,
        halstead_volume=halstead,
        zlib_bytes=zlib_bytes,
        n_params=params_count,
        hand_set_numbers=hand_set,
    )


def try_measure_complexity(source: bytes | str, *, n_params: int | None = None) -> CodeComplexity | None:
    """``measure_complexity``, or ``None`` (complexity unknown) for code nested too deeply for
    its recursive steps (``copy.deepcopy``, ``ast.unparse``), such as a sum of a few hundred
    terms. Such code is still a valid model; only its complexity goes unrecorded."""
    try:
        return measure_complexity(source, n_params=n_params)
    except (RecursionError, MemoryError):
        return None


def check_no_hand_set_numbers(source: bytes | str, filename: str = "model.py") -> None:
    """Raise :class:`ContractViolation` if ``source`` contains hand-set numbers
    (:func:`find_hand_set_numbers`): float literals outside top-level ``PARAMS``
    other than ``0.0``, ``±1.0`` and epsilons of at most ``EPSILON_MAX``."""
    try:
        text = source.decode("utf-8") if isinstance(source, bytes) else source
        tree = ast.parse(text)
    except (UnicodeDecodeError, SyntaxError):
        return
    offenders = find_hand_set_numbers(tree)
    if offenders:
        items = ", ".join(f"line {line} ({val!r})" for line, val in offenders)
        raise ContractViolation(
            f"{filename} contains hand-set numeric literals outside PARAMS: {items}; "
            f"declare free parameters in PARAMS instead"
        )
