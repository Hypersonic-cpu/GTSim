"""Reuse instructions and relative dependencies inside regular CTA grids."""

import ast
from dataclasses import dataclass

from parser import ast as A

from .static import parse_expression, render

MAX_CTA_INSTRUCTIONS = 16384


class UnsupportedTemplate(Exception):
    pass


class TemplateLimit(Exception):
    pass


def expression_node(expression):
    return parse_expression(str(expression))


class ExpressionAxes:
    """Track dependencies on the CTA and on indices local to a CTA."""

    def __init__(self, resolver, cta_variable, local_axes):
        self.definitions = resolver.definitions
        self.cta_variable = cta_variable
        self.local_axes = local_axes
        self.axes = {}

    def name_axes(self, name):
        if name == self.cta_variable:
            return True, False
        if name in self.local_axes:
            return False, True
        if name not in self.axes:
            definition = self.definitions.get(name)
            self.axes[name] = (False, False)
            if definition is not None:
                self.axes[name] = self.expression_axes(expression_node(definition))
        return self.axes[name]

    def expression_axes(self, expression):
        names = (
            self.name_axes(node.id)
            for node in ast.walk(expression)
            if isinstance(node, ast.Name)
        )
        cta = local = False
        for cta_axis, local_axis in names:
            cta |= cta_axis
            local |= local_axis
        return cta, local

    def offset_terms(self, expression, sign=1, visiting=frozenset()):
        """Extract the CTA-dependent terms of a separable address expression."""
        cta, local = self.expression_axes(expression)
        if not cta:
            return ()
        if not local:
            return ((sign, render(expression)),)
        if isinstance(expression, ast.Name):
            name = expression.id
            if name in self.definitions and name not in visiting:
                return self.offset_terms(
                    expression_node(self.definitions[name]), sign, visiting | {name}
                )
        if isinstance(expression, ast.BinOp) and isinstance(
            expression.op, (ast.Add, ast.Sub)
        ):
            right_sign = -sign if isinstance(expression.op, ast.Sub) else sign
            return self.offset_terms(
                expression.left, sign, visiting
            ) + self.offset_terms(expression.right, right_sign, visiting)
        raise UnsupportedTemplate


def loop_expressions(loop):
    return loop.start, loop.stop, loop.step


class TemplatePlan:
    def __init__(self, expander, *, waves=False):
        region = expander.region
        pipeline = region.domain.pipeline.loop
        steps = tuple(step for pattern in region.ops for step in pattern.steps)
        outer = {loop.variable for loop in region.domain.loops}
        locals_ = {
            "executor",
            "scope",
            pipeline.variable,
            *(loop.variable for step in steps for loop in step.loops),
        }
        if outer & locals_ or (outer | locals_) & expander.resolver.definitions.keys():
            raise UnsupportedTemplate
        # A predicate may share its name with the CTA-local event query.
        query = expander.resolver.definitions.get("has_previous_fragment")
        if query is not None and query != "has_previous_fragment(%executor)":
            raise UnsupportedTemplate
        locals_.add("has_previous_fragment")
        axes = ExpressionAxes(expander.resolver, region.cta_variable, locals_)

        structure = list(loop_expressions(pipeline))
        for rule in region.dependency_rules:
            structure.append(rule.static_if)
            structure.extend(value for _, value in rule.producer_bindings)
        for step in steps:
            structure.extend((step.guard, step.executor.expression))
            for loop in step.loops:
                structure.extend(loop_expressions(loop))
            if step.region is None:
                structure.extend(step.work_shape)
            elif not waves:
                structure.extend(step.region.shape)
            if step.leading_dim is not None:
                structure.append(step.leading_dim.expression)
            structure.extend(arg.expression for arg in step.static_args)

        self.keys = tuple(
            sorted(
                {
                    node.id
                    for expression in structure
                    for node in ast.walk(expression_node(expression))
                    if isinstance(node, ast.Name) and axes.name_axes(node.id)[0]
                }
            )
        )
        if any(
            name == region.cta_variable or axes.name_axes(name)[1] for name in self.keys
        ):
            raise UnsupportedTemplate

        self.offsets = {}
        self.step_offsets = {}
        for step in steps:
            slots = []
            if step.region is not None:
                expressions = [offset.expression for offset in step.region.offsets]
                if waves:
                    expressions.extend(step.region.shape)
                for expression in expressions:
                    terms = axes.offset_terms(expression_node(expression))
                    if terms:
                        slots.append(self.offsets.setdefault(terms, len(self.offsets)))
                    else:
                        slots.append(-1)
            if any(slot >= 0 for slot in slots):
                if len(step.region.offsets) != 2 or len(step.region.shape) != 2:
                    raise UnsupportedTemplate
                self.step_offsets[id(step)] = tuple(slots)
            else:
                self.step_offsets[id(step)] = ()

    def signature(self, resolver):
        values = tuple(resolver.value(name) for name in self.keys)
        if any(type(value) not in (int, bool) for value in values):
            raise UnsupportedTemplate
        return tuple((type(value), value) for value in values)

    def offsets_at(self, resolver):
        result = []
        for terms in self.offsets:
            value = 0
            for sign, expression in terms:
                part = resolver.value(expression)
                if type(part) is not int:
                    raise UnsupportedTemplate
                value += sign * part
            result.append(value)
        return tuple(result)


@dataclass(frozen=True, slots=True)
class TemplateNode:
    instruction: A.ArchInstruction
    name_prefix: str
    name_tail: str
    offsets: tuple[int, ...]


class CTATemplate:
    def __init__(self, plan, expander, point, resolver, key, offsets, *, first=True):
        self.key = key
        self.offsets = offsets
        self.nodes = []
        self.bounds = {}
        outer_suffix = point_suffix(point)

        def capture(node, step, pattern, step_id):
            if len(self.nodes) >= MAX_CTA_INSTRUCTIONS:
                raise TemplateLimit
            prefix = f"{expander.region.symbol}_{pattern}_{step_id}_"
            stem = node.name.rsplit("_w", 1)[0]
            tail = stem[len(prefix) + len(outer_suffix) :]
            slots = plan.step_offsets[id(step)]
            if any(
                slot >= 0 and type(node.tile[axis]) is not int
                for axis, slot in enumerate(slots)
            ):
                raise UnsupportedTemplate
            self.nodes.append(TemplateNode(node, prefix, tail, slots))
            if slots and step.opcode in (
                A.NativeOpcode.ASYNC_LOAD,
                A.NativeOpcode.TMA_LOAD,
                A.NativeOpcode.TMA_STORE,
            ):
                for axis in range(2):
                    size_slot = slots[axis + 2] if len(slots) == 4 else -1
                    bound = (step.region.tensor, axis, slots[axis], size_slot)
                    start, size = node.tile[axis], node.tile[axis + 2]
                    lo, hi, shortest = self.bounds.get(bound, (start, 0, size))
                    self.bounds[bound] = (
                        min(lo, start),
                        max(hi, start + size),
                        min(shortest, size),
                    )

        if first:
            expander.prepare_cta(0)
        expander.capture_instruction = capture
        try:
            expander.expand_point(point, resolver, 0)
        finally:
            expander.capture_instruction = None

    def shifts(self, offsets, tensors):
        shifts = tuple(
            value - previous for value, previous in zip(offsets, self.offsets)
        )
        shifts += (0,)  # Slot -1 denotes an invariant coordinate.
        for (tensor, axis, slot, size_slot), (lo, hi, shortest) in self.bounds.items():
            delta, growth = shifts[slot], shifts[size_slot]
            if (
                lo + delta < 0
                or shortest + growth <= 0
                or hi + delta + growth > tensors[tensor].shape[axis]
            ):
                raise UnsupportedTemplate
        return shifts

    def emit(self, point, identity, node_base, warp_base, shifts, emit_instruction):
        outer = point_suffix(point)
        for entry in self.nodes:
            node = entry.instruction
            tile = node.tile
            if entry.offsets:
                r, c, *sizes = entry.offsets
                tile = (
                    tile[0] + shifts[r],
                    tile[1] + shifts[c],
                    tile[2] + shifts[sizes[0]] if sizes else tile[2],
                    tile[3] + shifts[sizes[1]] if sizes else tile[3],
                )
            warp = warp_base + node.warp
            emit_instruction(
                A.ArchInstruction(
                    node_base + node.id,
                    f"{entry.name_prefix}{outer}{entry.name_tail}_w{warp}",
                    node.opcode,
                    node.resource,
                    identity,
                    warp,
                    node.tensor,
                    tile,
                    node.dtype,
                    node.leading_dim,
                    tuple(node_base + dep for dep in node.after_issue),
                    tuple(node_base + dep for dep in node.after_complete),
                    node.static_args,
                    node.pipeline_iteration,
                )
            )


def point_suffix(point):
    return "_".join(f"{k}{v}" for k, v in point.items() if k != "executor")
