"""Shared, restricted static expression resolution and source-AST specialization."""

import ast
from functools import lru_cache
from bisect import bisect_right
import math
from itertools import accumulate
from dataclasses import replace
import operator
import re
from pathlib import Path
from parser import ast as A, syntax
from parser.static import declarations

EMPTY = A.StaticDeclarations((), (), (), (), ())
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def contiguous_run_lengths(order, keys, *row_maps):
    """Lengths of runs with a constant key and consecutive rows in every map."""
    lengths = []
    previous = None
    for current in order:
        if (
            previous is None
            or keys[current] != keys[previous]
            or any(rows[current] != rows[previous] + 1 for rows in row_maps)
        ):
            lengths.append(0)
        lengths[-1] += 1
        previous = current
    return tuple(lengths)


_FUNCTIONS = {
    "contiguous_run_lengths": contiguous_run_lengths,
    "ceildiv": lambda a, b: (a + b - 1) // b,
    "floordiv": operator.floordiv,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "prefix_sum": lambda xs, n: sum(xs[:n]),
    "unique": lambda xs: tuple(sorted(set(xs))),
    "argsort": lambda xs: tuple(sorted(range(len(xs)), key=xs.__getitem__)),
    "counts": lambda xs, keys: tuple(xs.count(key) for key in keys),
    "prefix": lambda xs: (0, *accumulate(xs)),
    "vceildiv": lambda xs, n: tuple((v + n - 1) // n for v in xs),
    "vsub": lambda xs, ys: tuple(x - y for x, y in zip(xs, ys, strict=True)),
    "scale": lambda xs, n: tuple(v * n for v in xs),
    "bisect_right": bisect_right,
    "index_of": lambda xs, v: xs.index(v),
    "iota": lambda n: tuple(range(n)),
    "repeat": lambda value, count: (value,) * count,
    "vquotient": lambda xs, n: tuple(v // n for v in xs),
    "inverse_permutation": lambda xs: tuple(sorted(range(len(xs)), key=xs.__getitem__)),
    "ilog2": lambda n: math.ceil(math.log2(n)),
}


@lru_cache(maxsize=4096)
def parse_expression(text):
    text = re.sub(r"%([A-Za-z_]\w*)", r"\1", text)
    text = re.sub(r"\bmod\b", "%", text)
    text = re.sub(r"\btrue\b", "True", text)
    text = re.sub(r"\bfalse\b", "False", text)
    if " divisible_by " in text:
        left, right = text.split(" divisible_by ", 1)
        text = f"({left}) % ({right}) == 0"
    return ast.parse(text, mode="eval").body


class _UnboundValue(LookupError):
    """The expression needs a definition or partial folding."""


def _bound_value(resolver, key):
    try:
        return resolver.values[key]
    except KeyError:
        raise _UnboundValue(key) from None


@lru_cache(maxsize=4096)
def _value_evaluator(node):
    """Build evaluators for common concrete expressions without folding ASTs."""
    if isinstance(node, ast.Constant):
        return lambda _: node.value
    if isinstance(node, ast.Name):
        return lambda resolver: _bound_value(resolver, node.id)

    if isinstance(node, ast.BinOp):
        op = _BINARY.get(type(node.op))
        left, right = _value_evaluator(node.left), _value_evaluator(node.right)
        if op is not None and left is not None and right is not None:
            return lambda resolver: op(left(resolver), right(resolver))
    if isinstance(node, ast.Subscript):
        source, index = _value_evaluator(node.value), _value_evaluator(node.slice)
        if source is not None and index is not None:
            return lambda resolver: source(resolver)[index(resolver)]
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        compare = _COMPARE.get(type(node.ops[0]))
        left = _value_evaluator(node.left)
        right = _value_evaluator(node.comparators[0])
        if compare is not None and left is not None and right is not None:
            return lambda resolver: bool(compare(left(resolver), right(resolver)))
    if isinstance(node, ast.IfExp):
        test = _value_evaluator(node.test)
        body, other = _value_evaluator(node.body), _value_evaluator(node.orelse)
        if test is not None and body is not None and other is not None:
            return lambda resolver: (body if test(resolver) else other)(resolver)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
    ):
        name = node.func.id
        if name in _FUNCTIONS or name == "has_previous_fragment":
            args = tuple(_value_evaluator(arg) for arg in node.args)
            if all(arg is not None for arg in args):

                def call(resolver):
                    function = resolver.functions.get(name)
                    if function is None:
                        raise _UnboundValue(name)
                    return function(*(arg(resolver) for arg in args))

                return call
    return None


def render(node):
    if isinstance(node, ast.Constant):
        if type(node.value) is bool:
            return "true" if node.value else "false"
        return repr(node.value) if isinstance(node.value, str) else str(node.value)
    if isinstance(node, ast.Name):
        return "%" + node.id
    if isinstance(node, ast.BinOp):
        spelling = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.FloorDiv: "//",
            ast.Div: "/",
            ast.Mod: "mod",
        }
        return f"({render(node.left)} {spelling[type(node.op)]} {render(node.right)})"
    if isinstance(node, ast.BoolOp):
        return (
            "("
            + (" and " if isinstance(node.op, ast.And) else " or ").join(
                render(v) for v in node.values
            )
            + ")"
        )
    if isinstance(node, ast.UnaryOp):
        return (
            "not " if isinstance(node.op, ast.Not) else "-"
        ) + f"({render(node.operand)})"
    if isinstance(node, ast.Compare):
        spelling = {
            ast.Eq: "==",
            ast.NotEq: "!=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
        }
        return (
            "("
            + render(node.left)
            + " "
            + " ".join(
                spelling[type(op)] + " " + render(value)
                for op, value in zip(node.ops, node.comparators)
            )
            + ")"
        )
    if isinstance(node, ast.Subscript):
        return f"{render(node.value)}[{render(node.slice)}]"
    if isinstance(node, ast.Call):
        return node.func.id + "(" + ", ".join(render(v) for v in node.args) + ")"
    raise ValueError(f"unsupported static expression: {ast.dump(node)}")


class Resolver:
    def __init__(self, declarations, parameters, functions=None):
        self.functions = {**_FUNCTIONS, **(functions or {})}
        self.context = declarations
        self.values = dict(parameters)
        self.definitions = {
            v.id: v.expression
            for v in (*declarations.bindings, *declarations.predicates)
        }
        for parameter in declarations.parameters:
            value = self.values[parameter.id]
            if (
                parameter.dtype in (A.DataType.INDEX, A.DataType.INT32)
                and type(value) is not int
            ):
                raise ValueError(f"{parameter.id}: expected integer")
            if parameter.lower is not None and value < self.value(parameter.lower):
                raise ValueError(f"{parameter.id}: below declared range")
            if parameter.upper not in (None, "*") and value > self.value(
                parameter.upper
            ):
                raise ValueError(f"{parameter.id}: above declared range")
        for constraint in declarations.constraints:
            if self.value(constraint) is not True:
                raise ValueError(f"unsatisfied static constraint: {constraint}")

    def at(self, values, functions=None):
        """Bind iteration indices without revalidating invariant parameters."""
        result = object.__new__(Resolver)
        result.context = self.context
        result.definitions = self.definitions
        result.values = {**self.values, **values}
        result.functions = (
            {**self.functions, **functions} if functions else self.functions
        )
        return result

    def expression(self, text):
        return self.fold(parse_expression(str(text)))

    def value(self, text):
        if type(text) in (int, float, bool):
            return text
        if text in ("inf", "-inf"):
            return (
                A.ConstantValue.POSITIVE_INFINITY
                if text == "inf"
                else A.ConstantValue.NEGATIVE_INFINITY
            )
        key = text[1:] if text.startswith("%") else text
        if key in self.values:
            return self.values[key]
        expression = parse_expression(text)
        evaluate = _value_evaluator(expression)
        if evaluate is not None:
            try:
                return evaluate(self)
            except _UnboundValue:
                pass
        node = self.fold(expression)
        if not isinstance(node, ast.Constant):
            raise ValueError(f"unresolved static expression: {text}")
        return node.value

    def scalar(self, text):
        node = self.expression(text)
        return node.value if isinstance(node, ast.Constant) else render(node)

    def fold(self, node):
        if isinstance(node, ast.Constant):
            return node
        if isinstance(node, (ast.List, ast.Tuple)):
            return ast.Constant(
                tuple(self.value(render(self.fold(v))) for v in node.elts)
            )
        if isinstance(node, ast.IfExp):
            condition = self.fold(node.test)
            if isinstance(condition, ast.Constant):
                return self.fold(node.body if condition.value else node.orelse)
            return ast.IfExp(condition, self.fold(node.body), self.fold(node.orelse))
        if isinstance(node, ast.Subscript):
            source, subscript = self.fold(node.value), self.fold(node.slice)
            if isinstance(source, ast.Constant) and isinstance(subscript, ast.Constant):
                return ast.Constant(source.value[subscript.value])
            return ast.Subscript(source, subscript, ast.Load())
        if isinstance(node, ast.Name):
            if node.id in self.values:
                return ast.Constant(self.values[node.id])
            if node.id in self.definitions:
                resolved = self.expression(self.definitions[node.id])
                return resolved if isinstance(resolved, ast.Constant) else node
            return node
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = self.fold(node.left), self.fold(node.right)
            if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
                return ast.Constant(_BINARY[type(node.op)](left.value, right.value))
            return ast.BinOp(left, node.op, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub)):
            value = self.fold(node.operand)
            if isinstance(value, ast.Constant):
                return ast.Constant(
                    not value.value if isinstance(node.op, ast.Not) else -value.value
                )
            return ast.UnaryOp(node.op, value)
        if isinstance(node, ast.BoolOp):
            values = []
            conjunction = isinstance(node.op, ast.And)
            for value in node.values:
                value = self.fold(value)
                if isinstance(value, ast.Constant):
                    if bool(value.value) != conjunction:
                        return ast.Constant(not conjunction)
                else:
                    values.append(value)
            if not values:
                return ast.Constant(conjunction)
            return values[0] if len(values) == 1 else ast.BoolOp(node.op, values)
        if isinstance(node, ast.Compare) and all(
            type(op) in _COMPARE for op in node.ops
        ):
            values = [self.fold(node.left), *(self.fold(v) for v in node.comparators)]
            if all(isinstance(v, ast.Constant) for v in values):
                return ast.Constant(
                    all(
                        _COMPARE[type(op)](left.value, right.value)
                        for op, left, right in zip(node.ops, values, values[1:])
                    )
                )
            return ast.Compare(values[0], node.ops, values[1:])
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
        ):
            if node.func.id not in (*self.functions, "has_previous_fragment"):
                raise ValueError(f"unsupported static function: {node.func.id}")
            values = [self.fold(v) for v in node.args]
            if node.func.id in self.functions and all(
                isinstance(v, ast.Constant) for v in values
            ):
                return ast.Constant(
                    self.functions[node.func.id](*(v.value for v in values))
                )
            return ast.Call(node.func, values, [])
        raise ValueError(f"unsupported static expression: {ast.dump(node)}")

    def materialize_constants(self):
        for definition in (*self.context.bindings, *self.context.predicates):
            value = self.expression(definition.expression)
            if isinstance(value, ast.Constant):
                self.values[definition.id] = value.value
        return self

    def residual(self):
        bindings, predicates = [], []
        for definitions, destination, cls in (
            (self.context.bindings, bindings, A.StaticBinding),
            (self.context.predicates, predicates, A.StaticPredicate),
        ):
            for definition in definitions:
                value = self.expression(definition.expression)
                if not isinstance(value, ast.Constant):
                    destination.append(cls(definition.id, render(value)))
        return A.StaticDeclarations((), tuple(bindings), tuple(predicates), (), ())


def select(nodes, resolver):
    """Select parameter-resolved branches; retain loop-instance-dependent ones."""
    output = []
    active_chain = False
    unresolved = False
    selected = False
    for node in nodes:
        if isinstance(node, A.StaticBranch):
            if node.kind == A.StaticBranchKind.IF:
                active_chain, unresolved, selected = True, False, False
            if not active_chain or selected:
                continue
            condition = (
                resolver.expression(node.condition)
                if node.condition is not None
                else ast.Constant(True)
            )
            if isinstance(condition, ast.Constant) and not condition.value:
                continue
            body = select(node.body, resolver)
            if isinstance(condition, ast.Constant):
                if unresolved:
                    output.append(
                        A.StaticBranch(A.StaticBranchKind.ELSE, None, (), body)
                    )
                else:
                    output.extend(body)
                selected = True
            else:
                kind = A.StaticBranchKind.ELIF if unresolved else A.StaticBranchKind.IF
                output.append(
                    A.StaticBranch(kind, render(condition), node.iterations, body)
                )
                unresolved = True
        elif isinstance(node, A.Operation):
            output.append(replace(node, body=select(node.body, resolver)))
            active_chain = False
        else:
            output.append(node)
            if node.text.strip():
                active_chain = False
    return tuple(output)


def specialize_source(path, parameters):
    """Return a specialized syntax Module and its common resolver."""
    module = syntax.parse(path.read_text())
    root = next(v for v in module.nodes if isinstance(v, A.Operation))
    _, context = declarations(root)
    resolver = Resolver(context, parameters)
    return replace(
        module,
        nodes=tuple(
            replace(v, body=select(v.body, resolver))
            if isinstance(v, A.Operation)
            else v
            for v in module.nodes
        ),
    ), resolver


def source_symbol(path):
    """Read a definition name without prematurely decoding unselected branches."""
    root = next(
        v
        for v in syntax.parse(Path(path).read_text()).nodes
        if isinstance(v, A.Operation)
    )
    return re.search(r"@(\w+)", " ".join(root.header))[1]


def bound_resolver(context, parent):
    """Instantiate a lexical static scope at the final lowering boundary."""
    arguments = {arg.id: parent.value(arg.expression) for arg in context.arguments}
    return Resolver(context, {**parent.values, **arguments})


def iterations(loops, resolver, values):
    if not loops:
        yield values
        return
    loop, *rest = loops
    current = resolver.at(values)
    for value in range(
        current.value(loop.start), current.value(loop.stop), current.value(loop.step)
    ):
        yield from iterations(rest, resolver, {**values, loop.variable: value})
