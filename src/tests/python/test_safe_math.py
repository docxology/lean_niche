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
