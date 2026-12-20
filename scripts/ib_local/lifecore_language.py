"""Lifecore source and reflection over the native D_exec term algebra."""

from __future__ import annotations

from dataclasses import fields, replace
from functools import reduce
import json
import math
import re
from typing import Any

from scripts.ib_local.lifecore_exec import (
    Apply, ArrowTy, Bind, BoundedLoop, ClosureVal, ExecType, Guard, Lambda, Pair,
    Primitive, ProdTy, Project, ScalarTy, TensorTy, Term, Value, Var, free_vars,
)


class LanguageError(ValueError):
    pass


# A symbol is serializable by the same codec that serializes captured closures.
# Lists are always lists, so an ordinary language list cannot become a symbol.
_SYMBOL = "lifecore.symbol"
_TOKEN = re.compile(r'[\s]+|;[^\r\n]*|[()]|"(?:\\.|[^"\\])*"|[^\s();"\x00-\x1f]+')
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.?!-]*")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_FORMS = {
    "fn", "let", "if", "do", "pair", "first", "second", "fold", "quote",
    "quasiquote", "unquote", "splice", "prim", "run",
}
PRIMITIVES = frozenset({
    "+", "-", "*", "=", "<", "not", "list", "record", "get", "length", "symbol",
    "compile", "literal", "kind", "fields", "keys", "node-at", "replace-node", "substitute", "param", "body",
    "captures", "close", "with-body", "head", "version", "read", "origin", "evidence", "define",
    "replace", "stage", "request",
})
_NATIVE_OPERATOR = {"+": "add", "-": "sub", "*": "mul", "=": "eq", "<": "lt"}


def symbol(name: str) -> tuple[str, str]:
    if not isinstance(name, str) or not (_NAME.fullmatch(name) or name in PRIMITIVES):
        raise LanguageError(f"invalid symbol: {name!r}")
    return _SYMBOL, name


def _symbol_name(value: Any) -> str | None:
    if isinstance(value, tuple) and len(value) == 2 and value[0] == _SYMBOL:
        return value[1]
    return None


def parse(source: str) -> list[Any]:
    """Read a UTF-8 program into quotable lists, symbols and literals."""
    stack: list[list[Any]] = [[]]
    pos = 0
    while pos < len(source):
        match = _TOKEN.match(source, pos)
        if match is None:
            raise LanguageError(f"invalid token at character {pos + 1}")
        token = match[0]
        pos = match.end()
        if token.isspace() or token[0] == ";":
            continue
        if token == "(":
            if len(stack) >= 96:
                raise LanguageError("source nesting exceeds 95 levels")
            group: list[Any] = []
            stack[-1].append(group)
            stack.append(group)
        elif token == ")":
            if len(stack) == 1:
                raise LanguageError(f"unmatched closing parenthesis at character {pos}")
            stack.pop()
        elif token[0] == '"' or token in ("true", "false", "null") or _NUMBER.fullmatch(token):
            try:
                value = json.loads(token)
            except ValueError as exc:
                raise LanguageError(f"invalid literal ending at character {pos}") from exc
            if isinstance(value, float) and not math.isfinite(value):
                raise LanguageError("number is outside the finite range")
            stack[-1].append(value)
        else:
            stack[-1].append(symbol(token))
    if len(stack) != 1:
        raise LanguageError("unclosed parenthesis")
    return stack[0]


def _arity(name: str, args: list[Any], length: int) -> None:
    if len(args) != length:
        raise LanguageError(f"{name} expects {length} arguments; got {len(args)}")


def _binder(form: Any) -> str:
    name = _symbol_name(form)
    if name is None or not _NAME.fullmatch(name) or name in _FORMS:
        raise LanguageError(f"invalid binding: {form!r}")
    return name


def _annotation(form: Any) -> ExecType:
    if _symbol_name(form) == "scalar":
        return ScalarTy()
    if isinstance(form, list) and form:
        head, *args = form
        name = _symbol_name(head)
        if name == "tensor":
            if any(dim is not None and (type(dim) is not int or dim < 0) for dim in args):
                raise LanguageError("tensor dimensions must be nonnegative integers or null")
            return TensorTy(tuple(args))
        if name in ("product", "arrow"):
            _arity(name, args, 2)
            ctor = ProdTy if name == "product" else ArrowTy
            return ctor(*map(_annotation, args))
    raise LanguageError(f"unknown input contract: {form!r}")


def _parameter(form: Any) -> tuple[str, ExecType | None]:
    if isinstance(form, list):
        _arity("parameter annotation", form, 2)
        return _binder(form[0]), _annotation(form[1])
    return _binder(form), None


def _template(form: Any, scope: frozenset[str], level: int = 1) -> Term:
    if not isinstance(form, list):
        return Value(form)
    op = _symbol_name(form[0]) if form else None
    if op in ("quasiquote", "unquote", "splice"):
        _arity(op, form[1:], 1)
        if op == "quasiquote":
            return Primitive("list", (Value(form[0]), _template(form[1], scope, level + 1)))
        if level > 1:
            return Primitive("list", (Value(form[0]), _template(form[1], scope, level - 1)))
        if op == "unquote":
            return _compile(form[1], scope)
        raise LanguageError("splice must be inside a quasiquoted list")
    parts = []
    for item in form:
        if level == 1 and isinstance(item, list) and item and _symbol_name(item[0]) == "splice":
            _arity("splice", item[1:], 1)
            parts.append(_compile(item[1], scope))
        else:
            parts.append(Primitive("list", (_template(item, scope, level),)))
    return Primitive("concat-lists", tuple(parts))


def compile_form(form: Any, bindings: list[str] | None = None) -> Term:
    """Lower source or generated syntax to the same native Term."""
    if bindings is not None and (
        not isinstance(bindings, list) or
        not all(isinstance(name, str) and _NAME.fullmatch(name) and name not in _FORMS for name in bindings)
    ):
        raise LanguageError("compile expects optional lexical bindings as a list of names")
    return _compile(form, frozenset(bindings or ()))


def _compile(form: Any, scope: frozenset[str]) -> Term:
    def child(value: Any) -> Term:
        return _compile(value, scope)

    name = _symbol_name(form)
    if name is not None:
        return Var(name)
    if not isinstance(form, list):
        if form is None or isinstance(form, (str, int, float, bool)):
            return Value(form)
        raise LanguageError(f"invalid source value: {type(form).__name__}")
    if not form:
        raise LanguageError("empty application; write (list) for an empty list")
    head, *args = form
    name = _symbol_name(head)
    if name in ("quote", "quasiquote"):
        _arity(name, args, 1)
        return Value(args[0]) if name == "quote" else _template(args[0], scope)
    if name in ("unquote", "splice"):
        raise LanguageError(f"{name} requires quasiquote")
    if name == "fn":
        _arity(name, args, 2)
        params, body = args
        if not isinstance(params, list) or not params:
            raise LanguageError("fn expects at least one parameter")
        bindings = [_parameter(param) for param in params]
        if len({param for param, _ in bindings}) != len(bindings):
            raise LanguageError("duplicate fn parameter")
        term = _compile(body, scope.union(param for param, _ in bindings))
        for param, contract in reversed(bindings):
            term = Lambda(param, term, param_ty=contract)
        return term
    if name == "let":
        _arity(name, args, 3)
        binding = _binder(args[0])
        return Bind(child(args[1]), binding, _compile(args[2], scope | {binding}))
    if name == "if":
        _arity(name, args, 3)
        return Guard(*map(child, args))
    if name == "do":
        if not args:
            raise LanguageError("do requires an expression")
        term = child(args[-1])
        for arg in reversed(args[:-1]):
            term = Bind(child(arg), "_discard", term)
        return term
    if name == "pair":
        _arity(name, args, 2)
        return Pair(*map(child, args))
    if name in ("first", "second"):
        _arity(name, args, 1)
        return Project(child(args[0]), int(name == "second"))
    if name == "fold":
        _arity(name, args, 4)
        step, seed, items, limit = args
        if type(limit) is not int or limit < 0:
            raise LanguageError("fold requires a nonnegative integer literal limit")
        return BoundedLoop(child(step), child(seed), child(items), limit)
    if name == "run":
        _arity(name, args, 1)
        return Apply(Primitive("thunk", (child(args[0]),)), Value(None))
    if name == "prim":
        if not args or not isinstance(args[0], str):
            raise LanguageError("prim requires a literal primitive name")
        return Primitive(args[0], tuple(map(child, args[1:])))
    if name in PRIMITIVES and name not in scope:
        return Primitive(_NATIVE_OPERATOR.get(name, name), tuple(map(child, args)))
    if not args:
        raise LanguageError("function application requires an argument")
    return reduce(Apply, map(child, args), child(head))


def require_code(value: Any) -> Term:
    if not isinstance(value, Term):
        raise LanguageError("expected executable code")
    return value


def require_closure(value: Any) -> ClosureVal:
    if not isinstance(value, ClosureVal):
        raise LanguageError("expected a closure")
    return value


def code_fields(value: Term) -> dict[str, Any]:
    term = require_code(value)
    return {field.name: getattr(term, field.name) for field in fields(term)}


def close(param: str, body: Term, captures: dict[str, Any] | None = None) -> ClosureVal:
    body = require_code(body)
    env = {} if captures is None else captures
    if not isinstance(param, str) or not (_NAME.fullmatch(param) or param == "_unit"):
        raise LanguageError("invalid closure parameter")
    if not isinstance(env, dict):
        raise LanguageError("closure captures must be a record")
    missing = free_vars(body) - {param} - env.keys()
    if missing:
        raise LanguageError(f"unbound in generated closure: {', '.join(sorted(missing))}")
    return ClosureVal(param, body, dict(env))


def with_body(value: ClosureVal, body: Term) -> ClosureVal:
    closure = require_closure(value)
    checked = close(closure.param, body, closure.captured_env)
    return replace(closure, body=checked.body)


def _child(node: Any, key: Any) -> Any:
    if isinstance(node, Term) and isinstance(key, str) and key in {field.name for field in fields(node)}:
        return getattr(node, key)
    if isinstance(node, tuple) and type(key) is int and 0 <= key < len(node):
        return node[key]
    raise LanguageError(f"invalid code path component: {key!r}")


def node_at(term: Term, path: list[Any]) -> Term:
    if not isinstance(path, list):
        raise LanguageError("code path must be a list")
    node = require_code(term)
    for key in path:
        node = _child(node, key)
    return require_code(node)


def replace_node(term: Term, path: list[Any], new: Term) -> Term:
    node_at(term, path)
    new = require_code(new)

    def visit(node: Any, index: int) -> Any:
        if index == len(path):
            return new
        key = path[index]
        child = visit(_child(node, key), index + 1)
        if isinstance(node, Term):
            return replace(node, **{key: child})
        return node[:key] + (child,) + node[key + 1:]

    return visit(term, 0)
