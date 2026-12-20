"""Safe evaluation of Colang expressions such as `not $allowed and $score > 0.5`.

Expressions are parsed with Python's `ast` module and walked with an explicit
allow-list of node types: no attribute access, no arbitrary calls, no imports.
"""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Mapping
from typing import Any

from .errors import MiniGuardrailsError


class ExpressionError(MiniGuardrailsError, ValueError):
    pass


_CONSTANTS = {"true": True, "True": True, "false": False, "False": False, "null": None, "None": None}
_SAFE_FUNCTIONS = {"len": len, "str": str, "int": int, "float": float, "bool": bool}
_MAX_SEQUENCE = 100_000  # largest str/list a `*` or `+` may build


def _check_size(value: Any) -> Any:
    if isinstance(value, (str, list, tuple)) and len(value) > _MAX_SEQUENCE:
        raise ExpressionError(f"expression result is too large (over {_MAX_SEQUENCE} items)")
    return value


def _safe_mul(a: Any, b: Any) -> Any:
    for seq, count in ((a, b), (b, a)):
        if isinstance(seq, (str, list, tuple)) and isinstance(count, int):
            if len(seq) * max(count, 0) > _MAX_SEQUENCE:
                raise ExpressionError(f"expression result is too large (over {_MAX_SEQUENCE} items)")
    return a * b


_BINOPS = {
    ast.Add: lambda a, b: _check_size(a + b),
    ast.Sub: operator.sub,
    ast.Mult: _safe_mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_CMPOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}
_MAX_LEN = 2000


def _strip_dollars(expr: str) -> str:
    """Turn `$name` into `name`, leaving string literals untouched."""
    out: list[str] = []
    i, quote = 0, None
    while i < len(expr):
        ch = expr[i]
        if quote:
            out.append(ch)
            if ch == "\\" and i + 1 < len(expr):
                out.append(expr[i + 1])
                i += 1
            elif ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
            out.append(ch)
        elif ch == "$" and i + 1 < len(expr) and (expr[i + 1].isalpha() or expr[i + 1] == "_"):
            pass  # drop the sigil
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _parse(src: str, mode: str = "eval") -> ast.AST:
    if len(src) > _MAX_LEN:
        raise ExpressionError("expression is too long")
    try:
        return ast.parse(_strip_dollars(src).strip(), mode=mode)
    except SyntaxError as exc:
        raise ExpressionError(f"invalid expression {src!r}: {exc.msg}") from exc


_RUNTIME_ERRORS = (TypeError, ValueError, ZeroDivisionError, IndexError, KeyError, OverflowError)


def evaluate(expr: str, variables: Mapping[str, Any]) -> Any:
    tree = _parse(expr)
    try:
        return _eval(tree.body, variables)  # type: ignore[attr-defined]
    except ExpressionError:
        raise
    except _RUNTIME_ERRORS as exc:
        raise ExpressionError(f"cannot evaluate {expr!r}: {exc}") from exc


def evaluate_call_args(args_src: str, variables: Mapping[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    """Evaluate the inside of `action(...)`, e.g. `text=$user_message, limit=3`."""
    if not args_src.strip():
        return [], {}
    tree = _parse(f"_f({args_src})")
    call = tree.body  # type: ignore[attr-defined]
    if not isinstance(call, ast.Call):
        raise ExpressionError(f"invalid action arguments {args_src!r}")
    try:
        args = [_eval(a, variables) for a in call.args]
        kwargs: dict[str, Any] = {}
        for kw in call.keywords:
            if kw.arg is None:
                raise ExpressionError("'**' is not supported in action arguments")
            kwargs[kw.arg] = _eval(kw.value, variables)
    except ExpressionError:
        raise
    except _RUNTIME_ERRORS as exc:
        raise ExpressionError(f"cannot evaluate action arguments {args_src!r}: {exc}") from exc
    return args, kwargs


def _eval(node: ast.AST, env: Mapping[str, Any]) -> Any:
    match node:
        case ast.Constant(value=value):
            return value
        case ast.Name(id=name):
            if name in _CONSTANTS:
                return _CONSTANTS[name]
            return env.get(name)  # undefined variables evaluate to None, as in Colang
        case ast.BoolOp(op=ast.And(), values=values):
            result: Any = True
            for v in values:
                result = _eval(v, env)
                if not result:
                    return result
            return result
        case ast.BoolOp(op=ast.Or(), values=values):
            result = False
            for v in values:
                result = _eval(v, env)
                if result:
                    return result
            return result
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            return not _eval(operand, env)
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -_eval(operand, env)
        case ast.UnaryOp(op=ast.UAdd(), operand=operand):
            return +_eval(operand, env)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINOPS:
            return _BINOPS[type(op)](_eval(left, env), _eval(right, env))
        case ast.Compare(left=left, ops=ops, comparators=comparators):
            current = _eval(left, env)
            for op, comp in zip(ops, comparators):
                rhs = _eval(comp, env)
                if not _CMPOPS[type(op)](current, rhs):
                    return False
                current = rhs
            return True
        case ast.List(elts=elts) | ast.Tuple(elts=elts):
            return [_eval(e, env) for e in elts]
        case ast.Subscript(value=value, slice=index):
            return _eval(value, env)[_eval(index, env)]
        case ast.Call(func=ast.Name(id=fname), args=args, keywords=[]) if fname in _SAFE_FUNCTIONS:
            return _SAFE_FUNCTIONS[fname](*(_eval(a, env) for a in args))
    raise ExpressionError(f"unsupported expression element: {type(node).__name__}")


_VAR_RE = re.compile(r"\$([A-Za-z_]\w*)")


def interpolate(template: str, variables: Mapping[str, Any]) -> str:
    """Replace `$name` in a bot message with the variable's value (kept as-is if undefined)."""

    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        return str(variables[name]) if variables.get(name) is not None else match.group(0)

    return _VAR_RE.sub(repl, template)
