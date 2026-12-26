"""IR-05-only structured instruction iteration and explicit event resolution."""

from dataclasses import dataclass
from functools import lru_cache
from operator import itemgetter
from parser import ast as A
from .static import Resolver, iterations


@dataclass(slots=True)
class Event:
    executor: int | None
    nodes: tuple[int, ...]


@lru_cache(maxsize=128)
def projection(fields):
    if not fields:
        return lambda _: ()
    get = itemgetter(*fields)
    if len(fields) == 1:
        return lambda values: (get(values),)
    return get


class NativeExpander:
    def __init__(self, region, resolver, tensors):
        self.region, self.resolver, self.tensors = region, resolver, tensors
        self.scope_resolver = resolver
        self.next_node_id = 0
        self.emit_cta_callback = None
        self.emit_instruction_callback = None
        self.capture_instruction = None
        outer = tuple(loop.variable for loop in region.domain.loops)
        self.index_fields = {
            tuple(sorted(outer)),
            tuple(sorted((*outer, region.domain.pipeline.loop.variable))),
        }
        for rule in region.dependency_rules:
            keys = tuple(sorted(key for key, _ in rule.producer_bindings))
            self.index_fields.add(keys)
            self.index_fields.add(tuple(sorted((*keys, "executor"))))
        self.index_fields |= {
            tuple(sorted((*fields, "executor")))
            for fields in tuple(self.index_fields)
            if "executor" not in fields
        }
        self.index = {}
        self.index_projections = {}
        self.rule_index = {}
        for rule in region.dependency_rules:
            for source in rule.sources:
                self.rule_index.setdefault((rule.id, source), []).append(rule)
        self.outer_variables = tuple(loop.variable for loop in region.domain.loops)
        self.pipeline_variable = region.domain.pipeline.loop.variable
        self.patterns = {op.id: op for op in region.ops}
        self.executor_producers = {
            pattern.id
            for pattern in region.ops
            if pattern.steps
            and any(loop.variable == "executor" for loop in pattern.steps[0].loops)
        }
        self.ops_by_scope = {
            scope: tuple(op for op in region.ops if op.scope == scope)
            for scope in A.Scope
        }
        self.warp_bases = {}
        self.next_warp = 0
        for pattern in region.ops:
            for dependency in (
                *pattern.dependencies,
                *(d for step in pattern.steps for d in step.dependencies),
            ):
                if dependency.source not in self.patterns:
                    raise ValueError(
                        f"unknown native event producer: {dependency.source}"
                    )

    def resolver_at(self, values, cta, pattern):
        wave = self.region.domain.loops[1].variable

        def has_previous_fragment(warp):
            return bool(
                self.lookup(pattern.id, {wave: values[wave], "executor": warp}, cta)
            )

        return self.scope_resolver.at(
            {**values, "scope": pattern.scope.value},
            {"has_previous_fragment": has_previous_fragment},
        )

    def producers(self, dependency, values, cta, pattern, resolver):
        rules = self.rule_index.get((dependency.label, dependency.source), ())
        matches = []
        if rules:
            for rule in rules:
                if not resolver.value(rule.static_if):
                    continue
                bindings = {
                    key: resolver.value(expr) for key, expr in rule.producer_bindings
                }
                if (
                    rule.selection == A.Selection.LAST_PER_EXECUTOR
                    and "executor" in values
                ):
                    bindings["executor"] = values["executor"]
                candidates = self.lookup(dependency.source, bindings, cta)
                if rule.selection == A.Selection.LAST_PER_EXECUTOR:
                    if "executor" in bindings:
                        candidates = candidates[-1:]
                    else:
                        latest = {}
                        for event in candidates:
                            latest[event.executor] = event
                        candidates = list(latest.values())
                matches.extend(n for e in candidates for n in e.nodes)
        else:
            bindings = {name: values[name] for name in self.outer_variables}
            if (
                pattern.scope
                == self.patterns[dependency.source].scope
                == A.Scope.PIPELINE
            ):
                bindings[self.pipeline_variable] = values[self.pipeline_variable]
            if "executor" in values and dependency.source in self.executor_producers:
                bindings["executor"] = values["executor"]
            candidates = self.lookup(dependency.source, bindings, cta)
            if not candidates:
                raise ValueError(
                    f"native dependency has no earlier producer: {dependency.source}"
                )
            matches.extend(n for event in candidates for n in event.nodes)
        return matches

    def lookup(self, source, bindings, cta, step=None):
        pattern = self.patterns[source]
        final_step = len(pattern.steps) - 1 if pattern.steps else None
        selected = final_step if step is None else step
        fields = tuple(sorted(bindings))
        key = (cta, source, selected, fields, projection(fields)(bindings))
        return self.index.get(key, ())

    def register(self, pattern, step, cta, values, executor, nodes):
        value_fields = tuple(values)
        projections = self.index_projections.get(value_fields)
        if projections is None:
            available = {*value_fields, "executor"}
            projections = self.index_projections[value_fields] = tuple(
                (fields, projection(fields))
                for fields in self.index_fields
                if available.issuperset(fields)
            )
        if values.get("executor") != executor or "executor" not in values:
            values = {**values, "executor": executor}
        event = Event(executor, nodes)
        for fields, project in projections:
            key = (cta, pattern, step, fields, project(values))
            self.index.setdefault(key, []).append(event)

    def dependencies(self, dependencies, values, cta, pattern, resolver):
        issue, complete = [], []
        for dependency in dependencies:
            target = issue if dependency.phase == A.Phase.ISSUE else complete
            target.extend(self.producers(dependency, values, cta, pattern, resolver))
        return issue, complete

    def pattern(self, pattern, values, cta):
        if not pattern.steps:
            resolver = self.resolver_at(values, cta, pattern)
            _, complete = self.dependencies(
                pattern.dependencies, values, cta, pattern, resolver
            )
            self.register(pattern.id, None, cta, values, None, tuple(complete))
            return
        for step_id, step in enumerate(pattern.steps):
            for point in iterations(step.loops, self.scope_resolver, values):
                resolver = self.resolver_at(point, cta, pattern)
                if not resolver.value(step.guard):
                    continue
                executor = resolver.value(step.executor.expression)
                scheduled_executor = point.get("executor", executor)
                dependency_resolver = resolver
                if "executor" not in point or scheduled_executor != executor:
                    point = {**point, "executor": executor}
                    dependency_resolver = resolver.at({"executor": executor})
                issue, complete = self.dependencies(
                    step.dependencies, point, cta, pattern, dependency_resolver
                )
                for previous in step.input_steps:
                    outer = {name: point[name] for name in self.outer_variables}
                    if pattern.scope == A.Scope.PIPELINE:
                        outer[self.pipeline_variable] = point[self.pipeline_variable]
                    events = self.lookup(pattern.id, outer, cta, previous)
                    if not events:
                        raise ValueError(
                            "native input step is missing or forward-referenced"
                        )
                    complete.extend(n for e in events for n in e.nodes)
                if step.region is None:
                    tensor = None
                    offsets = (0, 0)
                    shape = tuple(resolver.value(v) for v in step.work_shape)
                else:
                    tensor = self.tensors[step.region.tensor]
                    offsets = tuple(
                        resolver.value(v.expression) for v in step.region.offsets
                    )
                    shape = tuple(resolver.value(v) for v in step.region.shape)
                    if step.opcode in (
                        A.NativeOpcode.ASYNC_LOAD,
                        A.NativeOpcode.TMA_LOAD,
                        A.NativeOpcode.TMA_STORE,
                    ) and (
                        len(shape) != 2
                        or any(
                            off < 0 or off + length > limit
                            for off, length, limit in zip(offsets, shape, tensor.shape)
                        )
                    ):
                        raise ValueError(
                            f"native memory region is out of bounds: {step.region.tensor}: {offsets}, {shape}, {tensor.shape}"
                        )
                identity = self.next_node_id
                suffix = "_".join(
                    f"{k}{v}" for k, v in point.items() if k != "executor"
                )
                if scheduled_executor != executor:
                    suffix += f"_iter{scheduled_executor}"
                suffix += "_w" + str(self.warp_bases[cta] + executor)
                instruction = A.ArchInstruction(
                    identity,
                    f"{self.region.symbol}_{pattern.id}_{step_id}_{suffix}",
                    step.opcode.value,
                    step.resource,
                    cta,
                    self.warp_bases[cta] + executor,
                    tensor.id if tensor else None,
                    (*offsets, *shape),
                    step.dtype,
                    resolver.value(step.leading_dim.expression)
                    if step.leading_dim
                    else None,
                    tuple(dict.fromkeys(issue)),
                    tuple(dict.fromkeys(complete)),
                    tuple(
                        (v.id, resolver.value(v.expression)) for v in step.static_args
                    ),
                    point.get(self.pipeline_variable),
                )
                if self.capture_instruction is not None:
                    self.capture_instruction(instruction, step, pattern.id, step_id)
                elif self.emit_instruction_callback is not None:
                    self.emit_instruction_callback(instruction)
                self.next_node_id += 1
                self.register(pattern.id, step_id, cta, point, executor, (identity,))

    def expand(self):
        cta_ids = {}
        for point in iterations(self.region.domain.loops, self.resolver, {}):
            resolver = self.resolver.at(point)
            if any(
                guard.iterations and not resolver.value(guard.condition)
                for guard in self.region.static_ifs
            ):
                continue
            local_cta = point[self.region.cta_variable]
            if local_cta not in cta_ids:
                # Dependency lookups are CTA-local, including across waves.
                self.index.clear()
                identity = len(cta_ids)
                cta_ids[local_cta] = identity
                self.warp_bases[identity] = self.next_warp
                self.next_warp += self.region.resources.warps
                resources = self.region.resources
                cta_record = A.CTA(
                    identity,
                    resolver.value(self.region.sm.expression)
                    if self.region.sm
                    else None,
                    resources.warps,
                    resources.shared_bytes,
                    resources.register_bytes,
                )
                if self.emit_cta_callback is not None:
                    self.emit_cta_callback(cta_record)
            cta = cta_ids[local_cta]
            self.expand_point(point, resolver, cta)

    def prepare_cta(self, cta, node_base=0):
        self.index.clear()
        self.warp_bases[cta] = cta * self.region.resources.warps
        self.next_node_id = node_base

    def expand_point(self, point, resolver, cta):
        pipeline = self.region.domain.pipeline.loop
        outer_scope = resolver.materialize_constants()
        self.scope_resolver = outer_scope
        for pattern in self.ops_by_scope[A.Scope.PROLOGUE]:
            self.pattern(pattern, point, cta)
        for iteration in iterations((pipeline,), outer_scope, point):
            self.scope_resolver = outer_scope.at(iteration).materialize_constants()
            for pattern in self.ops_by_scope[A.Scope.PIPELINE]:
                self.pattern(pattern, iteration, cta)
        self.scope_resolver = outer_scope
        for pattern in self.ops_by_scope[A.Scope.EPILOGUE]:
            self.pattern(pattern, point, cta)

    def expand_to(self, emit_cta, emit_instruction):
        """Expand one region while emitting each record immediately."""
        self.next_node_id = 0
        self.emit_cta_callback = emit_cta
        self.emit_instruction_callback = emit_instruction
        try:
            self.expand()
        finally:
            self.emit_cta_callback = None
            self.emit_instruction_callback = None
