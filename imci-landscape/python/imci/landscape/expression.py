"""Restricted scalar expressions compiled to native instructions."""

import ast
import math

import numpy as np


class Expression:
    """Real scalar expression in 1–16 named variables.

    Arithmetic, integer powers (-32 through 32), exp, sin, cos and log
    are supported. Scale is a positive reference magnitude for the potential.
    No Python code is executed.
    """

    def __init__(self, source, variables, *, scale=1.0):
        if isinstance(variables, str):
            raise ValueError("variables must be a sequence of names")
        variables = tuple(variables)
        functions = {"exp": 6, "sin": 7, "cos": 8, "log": 9}
        if (
            not 1 <= len(variables) <= 16
            or any(
                not isinstance(v, str) or not v.isidentifier() or v in functions
                for v in variables
            )
            or len(set(variables)) != len(variables)
        ):
            raise ValueError("invalid variable names")
        if not isinstance(source, str) or len(source) > 16384:
            raise ValueError("invalid expression source")
        scale = float(scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
        try:
            tree = ast.parse(source, mode="eval")
        except (SyntaxError, RecursionError) as exc:
            raise ValueError("invalid expression") from exc
        code = []

        def emit(op, a=0, b=0, value=0.0):
            if len(code) >= 1024:
                raise ValueError("expression exceeds 1024 instructions")
            code.append((op, a, b, float(value)))
            return len(code) - 1

        def integer(node):
            sign = 1
            if isinstance(node, ast.UnaryOp) and isinstance(
                node.op, (ast.USub, ast.UAdd)
            ):
                sign = -1 if isinstance(node.op, ast.USub) else 1
                node = node.operand
            if (
                isinstance(node, ast.Constant)
                and type(node.value) is int
                and -32 <= sign * node.value <= 32
            ):
                return sign * node.value
            raise ValueError("power must be an integer literal in -32..32")

        def compile_node(node, depth=0):
            if depth > 64:
                raise ValueError("expression nesting exceeds 64")
            child = lambda n: compile_node(n, depth + 1)
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                try:
                    value = float(node.value)
                except OverflowError as exc:
                    raise ValueError("nonfinite constant") from exc
                if not math.isfinite(value):
                    raise ValueError("nonfinite constant")
                return emit(0, value=value)
            if isinstance(node, ast.Name) and node.id in variables:
                return emit(1, variables.index(node.id))
            if isinstance(node, ast.UnaryOp):
                if isinstance(node.op, ast.UAdd):
                    return child(node.operand)
                if isinstance(node.op, ast.USub):
                    return emit(3, emit(0), child(node.operand))
            if isinstance(node, ast.BinOp):
                if isinstance(node.op, ast.Pow):
                    return emit(5, child(node.left), value=integer(node.right))
                ops = {ast.Add: 2, ast.Sub: 3, ast.Mult: 4}
                if type(node.op) in ops:
                    return emit(ops[type(node.op)], child(node.left), child(node.right))
                if isinstance(node.op, ast.Div):
                    return emit(
                        4, child(node.left), emit(5, child(node.right), value=-1)
                    )
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in functions
                and len(node.args) == 1
                and not node.keywords
            ):
                return emit(functions[node.func.id], child(node.args[0]))
            raise ValueError("unsupported expression syntax")

        compile_node(tree.body)
        self._variables = variables
        self._code = tuple(code)
        self._scale = scale

    @property
    def dimension(self):
        return len(self._variables)

    @property
    def scale(self):
        return self._scale

    def evaluate(self, x):
        """Return value, gradient and Hessian in original potential units."""
        from . import _native

        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.dimension,) or not np.isfinite(x).all():
            raise ValueError("invalid coordinates")
        f, g, h = _native.evaluate_expression(self.dimension, list(self._code), x)
        if not (math.isfinite(f) and np.isfinite(g).all() and np.isfinite(h).all()):
            raise FloatingPointError("nonfinite expression evaluation")
        return f, np.asarray(g), np.asarray(h)
