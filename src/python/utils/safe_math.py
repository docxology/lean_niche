"""Bounded mathematical expression parsing and evaluation.

Plotting and analysis commands accept an expression from the user.  This module
turns that expression into a callable using a small, AST-validated grammar
instead of unrestricted Python ``eval``.  Only numeric literals, arithmetic
operators, one free variable, and a fixed set of mathematical functions are
accepted.  Attribute access, subscripting, comprehensions, imports, and calls
to anything outside the fixed set are rejected before evaluation.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Callable, Iterable, Mapping

import numpy as np

__all__ = ["UnsafeExpressionError", "compile_function"]


class UnsafeExpressionError(ValueError):
    """Raised when an expression uses syntax or names outside the safe grammar."""


_ALLOWED_CONSTANTS: Mapping[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

# NumPy ufuncs keep the documented names usable for both scalars and arrays,
# which the plotting helpers rely on.
_ALLOWED_FUNCTIONS: Mapping[str, Callable[..., float]] = {
    "abs": np.abs,
    "acos": np.arccos,
    "asin": np.arcsin,
    "atan": np.arctan,
    "ceil": np.ceil,
    "cos": np.cos,
    "cosh": np.cosh,
    "exp": np.exp,
    "floor": np.floor,
    "log": np.log,
    "log10": np.log10,
    "ln": np.log,
    "max": np.maximum,
    "min": np.minimum,
    "pow": np.power,
    "sin": np.sin,
    "sinh": np.sinh,
    "sqrt": np.sqrt,
    "tan": np.tan,
    "tanh": np.tanh,
}

_BINARY_OPERATORS: Mapping[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS: Mapping[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _validate(node: ast.AST, allowed_names: Iterable[str]) -> None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpressionError(
                f"Only numeric constants are allowed, got {node.value!r}"
            )
        return

    if isinstance(node, ast.Name):
        if node.id not in allowed_names and node.id not in _ALLOWED_CONSTANTS:
            raise UnsafeExpressionError(f"Unsupported name: {node.id!r}")
        return

    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BINARY_OPERATORS:
            raise UnsafeExpressionError(
                f"Unsupported binary operator: {type(node.op).__name__}"
            )
        _validate(node.left, allowed_names)
        _validate(node.right, allowed_names)
        return

    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _UNARY_OPERATORS:
            raise UnsafeExpressionError(
                f"Unsupported unary operator: {type(node.op).__name__}"
            )
        _validate(node.operand, allowed_names)
        return

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCTIONS:
            raise UnsafeExpressionError("Only documented mathematical functions may be called")
        if node.keywords:
            raise UnsafeExpressionError("Keyword arguments are not supported")
        for argument in node.args:
            _validate(argument, allowed_names)
        return

    raise UnsafeExpressionError(
        f"Unsupported expression element: {type(node).__name__}"
    )


def _evaluate(node: ast.AST, environment: Mapping[str, float]) -> float:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in environment:
            return environment[node.id]
        return _ALLOWED_CONSTANTS[node.id]
    if isinstance(node, ast.BinOp):
        return _BINARY_OPERATORS[type(node.op)](
            _evaluate(node.left, environment), _evaluate(node.right, environment)
        )
    if isinstance(node, ast.UnaryOp):
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand, environment))
    if isinstance(node, ast.Call):
        function = _ALLOWED_FUNCTIONS[node.func.id]
        arguments = [_evaluate(argument, environment) for argument in node.args]
        return function(*arguments)
    raise UnsafeExpressionError(f"Unsupported expression element: {type(node).__name__}")


def compile_function(expression: str) -> Callable[[float], float]:
    """Validate ``expression`` and return a callable of one numeric variable.

    Supported forms are ``lambda x: x**2`` and plain expressions in ``x`` such
    as ``sin(x) + 1``.  ``UnsafeExpressionError`` is raised for any expression
    outside the bounded grammar.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise UnsafeExpressionError("Function expression must not be empty")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid expression syntax: {exc.msg}") from exc

    body: ast.AST = tree.body
    variable = "x"
    if isinstance(body, ast.Lambda):
        arguments = body.args
        if (
            arguments.posonlyargs
            or arguments.kwonlyargs
            or arguments.vararg
            or arguments.kwarg
            or len(arguments.args) != 1
            or arguments.defaults
        ):
            raise UnsafeExpressionError(
                "Only single-argument lambda expressions are supported"
            )
        variable = arguments.args[0].arg
        body = body.body

    allowed_names = {variable}
    _validate(body, allowed_names)

    def evaluate(value: float) -> float:
        result = _evaluate(body, {variable: value})
        if np.isscalar(result):
            return float(result)
        return result

    return evaluate
