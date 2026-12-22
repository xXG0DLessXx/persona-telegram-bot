"""Safe arithmetic (AST walk, no eval) with guards against huge powers."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from .base import Tool, ToolContext, ToolError

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "radians": math.radians,
    "degrees": math.degrees,
    "factorial": math.factorial,
}
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
MAX_MAGNITUDE = 10**300
MAX_LENGTH = 300


def _eval(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval(node.left), _eval(node.right)
        # Check the size of a power before computing it (9**9**9 would hang the bot).
        if isinstance(node.op, ast.Pow) and abs(left) > 1 and right > 0 and right * math.log10(abs(left)) > 300:
            raise ToolError("Result is too large.")
        result = _BINOPS[type(node.op)](left, right)
        if isinstance(result, int) and abs(result) > MAX_MAGNITUDE:
            raise ToolError("Result is too large.")
        return result
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        args = [_eval(a) for a in node.args]
        if node.func.id == "factorial" and (not args or args[0] > 1000):
            raise ToolError("factorial argument too large.")
        return _FUNCS[node.func.id](*args)
    raise ToolError("Only numbers, + - * / // % ** ( ), pi, e and common math functions are allowed.")


def evaluate(expression: str) -> str:
    expression = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    if not expression:
        raise ToolError("Empty expression.")
    if len(expression) > MAX_LENGTH:
        raise ToolError("Expression is too long.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError("Invalid expression syntax.") from exc
    try:
        result = _eval(tree)
    except ZeroDivisionError as exc:
        raise ToolError("Division by zero.") from exc
    except OverflowError as exc:
        raise ToolError("Result is too large.") from exc
    except (ValueError, TypeError) as exc:
        raise ToolError(f"Math error: {exc}") from exc
    if isinstance(result, float):
        if math.isnan(result) or math.isinf(result):
            raise ToolError("Result is not a finite number.")
        text = f"{result:.12g}"
        return "0" if text == "-0" else text
    return str(result)


async def _handler(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    expression = str(args["expression"])
    return {"expression": expression, "result": evaluate(expression)}


TOOL = Tool(
    name="calculator",
    description=(
        "Evaluate a math expression exactly. Supports + - * / // % ** ( ), pi, e and sqrt, log, sin, cos, "
        "tan, factorial, round, abs."
    ),
    parameters={
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "e.g. '(5*8-3)/2' or 'sqrt(2)^10'"}},
        "required": ["expression"],
    },
    handler=_handler,
    timeout=5.0,
)
