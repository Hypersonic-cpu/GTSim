"""Bounded kernel-local CTA expansion without changing the execution stream."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import chain, islice
import multiprocessing
import os

from parser import ast as A

from .cta_template import (
    CTATemplate,
    ExpressionAxes,
    MAX_CTA_INSTRUCTIONS,
    TemplateLimit,
    TemplatePlan,
    UnsupportedTemplate,
    expression_node,
    loop_expressions,
)
from .expand_native import NativeExpander
from .static import Resolver, iterations


def expansion_options():
    reuse = os.environ.get("GTSIM_CTA_REUSE", "1")
    workers = int(os.environ.get("GTSIM_CTA_WORKERS", "1"))
    if reuse not in ("0", "1") or workers < 1:
        raise ValueError(
            "CTA reuse must be 0 or 1 and CTA worker count must be positive"
        )
    return reuse == "1", workers


def _range(loop, resolver):
    return range(*(resolver.value(value) for value in loop_expressions(loop)))


def _points(expander):
    region = expander.region
    if not region.domain.loops:
        return None
    first, *remaining = region.domain.loops
    if first.variable != region.cta_variable:
        return None
    axes = ExpressionAxes(expander.resolver, first.variable, set())
    fixed = {}
    for loop in remaining:
        if loop.variable == first.variable or loop.variable in fixed:
            return None
        if any(
            axes.expression_axes(expression_node(value))[0]
            for value in loop_expressions(loop)
        ):
            return None
        values = _range(loop, expander.resolver.at(fixed))
        if len(values) != 1:
            return None
        fixed[loop.variable] = values[0]

    def points():
        for value in _range(first, expander.resolver):
            point = {first.variable: value, **fixed}
            resolver = expander.resolver.at(point)
            if not any(
                guard.iterations and not resolver.value(guard.condition)
                for guard in region.static_ifs
            ):
                yield point

    return points()


def _emit_header(expander, identity, resolver, emit_cta):
    resources = expander.region.resources
    emit_cta(
        A.CTA(
            identity,
            resolver.value(expander.region.sm.expression)
            if expander.region.sm
            else None,
            resources.warps,
            resources.shared_bytes,
            resources.register_bytes,
        )
    )


def _serial_cta(expander, point, resolver, identity, base, emit_instruction):
    expander.prepare_cta(identity, base)
    expander.emit_instruction_callback = emit_instruction
    try:
        expander.expand_point(point, resolver, identity)
    finally:
        expander.emit_instruction_callback = None


def _template(expander, first, second):
    try:
        plan = TemplatePlan(expander)
        resolver = expander.resolver.at(first).materialize_constants()
        key = plan.signature(resolver)
        second_scope = expander.resolver.at(second).materialize_constants()
        if key != plan.signature(second_scope):
            return None, None
        return plan, CTATemplate(
            plan, expander, first, resolver, key, plan.offsets_at(resolver)
        )
    except (UnsupportedTemplate, TemplateLimit, ValueError, TypeError):
        return None, None


def _emit_templates(expander, points, plan, template, emit_cta, emit_instruction):
    base = 0
    for identity, point in enumerate(points):
        resolver = expander.resolver.at(point)
        _emit_header(expander, identity, resolver, emit_cta)
        try:
            resolver.materialize_constants()
            key = plan.signature(resolver)
            shifts = (
                template.shifts(plan.offsets_at(resolver), expander.tensors)
                if key == template.key
                else None
            )
        except (UnsupportedTemplate, ValueError, TypeError):
            shifts = None
        if shifts is None:
            _serial_cta(expander, point, resolver, identity, base, emit_instruction)
            base = expander.next_node_id
        else:
            template.emit(
                point,
                identity,
                base,
                identity * expander.region.resources.warps,
                shifts,
                emit_instruction,
            )
            base += len(template.nodes)
    return base


MAX_WAVES = 64
MAX_WAVE_INSTRUCTIONS = 4 * MAX_CTA_INSTRUCTIONS


def _active_waves(expander, cta):
    region = expander.region
    for point in iterations(region.domain.loops[1:], expander.resolver, cta):
        scope = expander.resolver.at(point)
        if not any(
            guard.iterations and not scope.value(guard.condition)
            for guard in region.static_ifs
        ):
            yield point, scope


def _wave_groups(expander):
    first = expander.region.domain.loops[0]
    for value in _range(first, expander.resolver):
        waves = _active_waves(expander, {first.variable: value})
        head = next(waves, None)
        if head is not None:
            yield head, chain((head,), waves)


def _serial_waves(expander, waves, identity, base, emit_instruction):
    expander.prepare_cta(identity, base)
    expander.emit_instruction_callback = emit_instruction
    try:
        for point, scope in waves:
            expander.expand_point(point, scope, identity)
    finally:
        expander.emit_instruction_callback = None


def _wave_replay(expander, plan, waves, cache):
    key = tuple(
        (tuple(point.items())[1:], plan.signature(scope.materialize_constants()))
        for point, scope in waves
    )
    offsets = [plan.offsets_at(scope) for _, scope in waves]
    if key not in cache:
        templates = []
        for i, (point, scope) in enumerate(waves):
            templates.append(
                CTATemplate(plan, expander, point, scope, key, offsets[i], first=i == 0)
            )
            if expander.next_node_id > MAX_WAVE_INSTRUCTIONS:
                raise TemplateLimit
        if len(cache) == 2:
            del cache[next(iter(cache))]
        cache[key] = templates
    return [
        (template, template.shifts(offset, expander.tensors))
        for template, offset in zip(cache[key], offsets)
    ]


def _emit_waves(expander, plan, emit_cta, emit_instruction):
    # Capture all waves in order so event IDs can refer to earlier waves.
    cache = {}
    base = 0
    for identity, (first, group) in enumerate(_wave_groups(expander)):
        _emit_header(expander, identity, first[1], emit_cta)
        waves = list(islice(group, MAX_WAVES + 1))
        replay = None
        if len(waves) <= MAX_WAVES:
            try:
                replay = _wave_replay(expander, plan, waves, cache)
            except (UnsupportedTemplate, TemplateLimit, ValueError, TypeError):
                pass
        if replay is None:
            _serial_waves(
                expander, chain(waves, group), identity, base, emit_instruction
            )
            base = expander.next_node_id
        else:
            warp = identity * expander.region.resources.warps
            for (point, _), (template, shifts) in zip(waves, replay):
                template.emit(point, identity, base, warp, shifts, emit_instruction)
            base += sum(len(template.nodes) for template, _ in replay)
    return base


_worker_expander = None


def _initialize_worker(region, context, values, tensors):
    global _worker_expander
    _worker_expander = NativeExpander(region, Resolver(context, values), tensors)


def _expand_group(expander, point, identity, base, emit_instruction, multi):
    if multi:
        variable = expander.region.cta_variable
        waves = _active_waves(expander, {variable: point[variable]})
        _serial_waves(expander, waves, identity, base, emit_instruction)
    else:
        scope = expander.resolver.at(point)
        _serial_cta(expander, point, scope, identity, base, emit_instruction)


def _expand_worker(point, identity, multi):
    expander = _worker_expander
    expander.warp_bases.clear()
    nodes = []

    def collect(node):
        if len(nodes) == (MAX_WAVE_INSTRUCTIONS if multi else MAX_CTA_INSTRUCTIONS):
            raise TemplateLimit
        nodes.append(node)

    try:
        _expand_group(expander, point, identity, 0, collect, multi)
    except TemplateLimit:
        return None
    return nodes


def _emit_parallel(
    expander, points, workers, emit_cta, emit_instruction, *, multi=False
):
    tensors = {
        step.region.tensor: expander.tensors[step.region.tensor]
        for op in expander.region.ops
        for step in op.steps
        if step.region is not None
    }
    args = (
        expander.region,
        expander.resolver.context,
        expander.resolver.values,
        tensors,
    )
    jobs = enumerate(points)
    pending = deque()
    base = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_worker,
        initargs=args,
    ) as pool:

        def submit(job):
            identity, point = job
            pending.append((job, pool.submit(_expand_worker, point, identity, multi)))

        for job in islice(jobs, workers):
            submit(job)
        # Emit in launch order while limiting outstanding CTA results to the pool size.
        while pending:
            (identity, point), future = pending.popleft()
            nodes = future.result()
            del future
            job = next(jobs, None)
            if job is not None:
                submit(job)
            resolver = expander.resolver.at(point)
            _emit_header(expander, identity, resolver, emit_cta)
            if nodes is None:
                _expand_group(expander, point, identity, base, emit_instruction, multi)
                base = expander.next_node_id
                continue
            for node in nodes:
                emit_instruction(
                    replace(
                        node,
                        id=base + node.id,
                        after_issue=tuple(base + dep for dep in node.after_issue),
                        after_complete=tuple(base + dep for dep in node.after_complete),
                    )
                )
            base += len(nodes)
            del nodes
    return base


def expand_ctas(expander, emit_cta, emit_instruction, reuse, workers):
    force_workers = workers > 1 and os.environ.get("GTSIM_CTA_FORCE_WORKERS") == "1"
    if reuse or workers > 1:
        try:
            points = _points(expander)
        except (ValueError, TypeError, OverflowError):
            points = None
        loops = expander.region.domain.loops
        if (
            points is None
            and len(loops) > 1
            and loops[0].variable == expander.region.cta_variable
            and len({loop.variable for loop in loops}) == len(loops)
        ):
            if reuse and not force_workers:
                try:
                    plan = TemplatePlan(expander, waves=True)
                except (UnsupportedTemplate, ValueError, TypeError):
                    pass
                else:
                    return _emit_waves(expander, plan, emit_cta, emit_instruction)
            if workers > 1:
                heads = (head[0] for head, _ in _wave_groups(expander))
                return _emit_parallel(
                    expander, heads, workers, emit_cta, emit_instruction, multi=True
                )
        if points is not None:
            prefix = tuple(islice(points, workers if force_workers else 2))
            if force_workers and len(prefix) == workers:
                return _emit_parallel(
                    expander, chain(prefix, points), workers, emit_cta, emit_instruction
                )
            if len(prefix) >= 2:
                if reuse:
                    plan, template = _template(expander, *prefix[:2])
                    if template is not None:
                        return _emit_templates(
                            expander,
                            chain(prefix, points),
                            plan,
                            template,
                            emit_cta,
                            emit_instruction,
                        )
                if workers > 1:
                    pipeline = expander.region.domain.pipeline.loop
                    # Amortize worker startup and transfer on substantial CTAs.
                    scope = expander.resolver.at(prefix[0]).materialize_constants()
                    if len(_range(pipeline, scope)) >= 32:
                        return _emit_parallel(
                            expander,
                            chain(prefix, points),
                            workers,
                            emit_cta,
                            emit_instruction,
                        )
    expander.expand_to(emit_cta, emit_instruction)
    return expander.next_node_id
