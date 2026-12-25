"""Tests for the bounded mathematical expression evaluator."""

import math

import numpy as np
import pytest

from src.python.utils.safe_math import UnsafeExpressionError, compile_function


def test_lambda_expression_is_supported():
    func = compile_function("lambda x: x**2")
    assert func(3.0) == pytest.approx(9.0)


def test_plain_expression_with_functions_is_supported():
    func = compile_function("sin(x) + 1")
    assert func(0.0) == pytest.approx(1.0)
    assert func(math.pi / 2) == pytest.approx(2.0)


def test_functions_vectorise_arithmetic_over_numpy_arrays():
    func = compile_function("lambda x: x**2")
    result = func(np.array([1.0, 2.0, 3.0]))
    assert np.allclose(result, np.array([1.0, 4.0, 9.0]))


_VECTOR_CASES = [
    ("abs(x)", np.array([-1.5, 2.0]), np.array([1.5, 2.0])),
    ("acos(x)", np.array([0.25, 0.75]), np.arccos(np.array([0.25, 0.75]))),
    ("asin(x)", np.array([0.25, 0.75]), np.arcsin(np.array([0.25, 0.75]))),
    ("atan(x)", np.array([0.25, 0.75]), np.arctan(np.array([0.25, 0.75]))),
    ("ceil(x)", np.array([0.25, 2.75]), np.array([1.0, 3.0])),
    ("cos(x)", np.array([0.25, 0.75]), np.cos(np.array([0.25, 0.75]))),
    ("cosh(x)", np.array([0.25, 0.75]), np.cosh(np.array([0.25, 0.75]))),
    ("exp(x)", np.array([0.25, 0.75]), np.exp(np.array([0.25, 0.75]))),
    ("floor(x)", np.array([0.25, 2.75]), np.array([0.0, 2.0])),
    ("log(x)", np.array([0.25, 0.75]), np.log(np.array([0.25, 0.75]))),
    ("log10(x)", np.array([0.25, 0.75]), np.log10(np.array([0.25, 0.75]))),
    ("ln(x)", np.array([0.25, 0.75]), np.log(np.array([0.25, 0.75]))),
    ("max(x, 0)", np.array([-1.0, 2.0]), np.array([0.0, 2.0])),
    ("min(x, 1)", np.array([-1.0, 2.0]), np.array([-1.0, 1.0])),
    ("pow(x, 2)", np.array([2.0, 3.0]), np.array([4.0, 9.0])),
    ("sin(x)", np.array([0.25, 0.75]), np.sin(np.array([0.25, 0.75]))),
    ("sinh(x)", np.array([0.25, 0.75]), np.sinh(np.array([0.25, 0.75]))),
    ("sqrt(x)", np.array([0.25, 0.75]), np.sqrt(np.array([0.25, 0.75]))),
    ("tan(x)", np.array([0.25, 0.75]), np.tan(np.array([0.25, 0.75]))),
    ("tanh(x)", np.array([0.25, 0.75]), np.tanh(np.array([0.25, 0.75]))),
]


@pytest.mark.parametrize(("expression", "values", "expected"), _VECTOR_CASES)
def test_every_documented_function_accepts_numpy_arrays(expression, values, expected):
    result = compile_function(expression)(values)
    assert isinstance(result, np.ndarray)
    assert np.allclose(result, expected, rtol=1e-7)


@pytest.mark.parametrize(
    "expression",
    [
        "().__class__.__base__.__subclasses__()",
        "__import__('os').system('echo hi')",
        "open('secret.txt')",
        "x.__dict__",
        "x[0]",
        "[value for value in range(3)]",
        "abs(x, key=str)",
        "lambda x: (lambda y: y)(x)",
        "",
    ],
)
def test_unsafe_expressions_are_rejected(expression):
    with pytest.raises(UnsafeExpressionError):
        compile_function(expression)
