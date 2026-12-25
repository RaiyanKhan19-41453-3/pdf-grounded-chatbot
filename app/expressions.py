"""Safe arithmetic expression evaluation using an AST whitelist.

No `eval`, `exec` or arbitrary attribute access: only numeric literals,
named variables, basic operators and a small set of pure math functions.
"""
from __future__ import annotations

import ast
import math

BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
}
UNARY_OPS = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}
FUNCTIONS = {"exp": math.exp, "sqrt": math.sqrt, "log": math.log, "abs": abs}
MAX_POW = 16


def evaluate(expression: str, variables: dict[str, float]) -> float:
    tree = ast.parse(expression, mode="eval")

    def visit(node) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in variables:
            return float(variables[node.id])
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPS:
            return UNARY_OPS[type(node.op)](visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > MAX_POW:
                raise ValueError("exponent out of range")
            return BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in FUNCTIONS and not node.keywords \
                and len(node.args) == 1:
            return FUNCTIONS[node.func.id](visit(node.args[0]))
        raise ValueError(f"disallowed expression node: {type(node).__name__}")

    value = visit(tree)
    if not math.isfinite(value):
        raise ValueError("non-finite result")
    return value
