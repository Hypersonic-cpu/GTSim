"""IR-03 → IR-04: select target patterns without resolving macros or loops."""

from dataclasses import replace
from parser import ast as A
from .bind import bind_data_types
from .static import EMPTY, Resolver, bound_resolver
from .nvidia.hopper import lower_region


def bind_launch_geometry(region, program_static):
    """Resolve geometry used during architecture lowering, keeping CTA indices symbolic."""
    config = region.config
    sizes = (
        *config.tile_shape,
        *config.matrix_shape,
        config.stages,
        config.warps,
        config.consumer_warps,
        config.producer_warp,
        config.warpgroup,
        *(
            s
            for buffer in region.buffers
            for s in (buffer.slots, buffer.bytes_per_slot)
        ),
    )
    if all(isinstance(size, int) for size in sizes):
        return region
    root = bound_resolver(program_static, Resolver(EMPTY, {}))
    arguments = {arg.id: root.value(arg.expression) for arg in region.static.arguments}
    static = region.static
    if not arguments.get("__program_guard", True):
        static = replace(static, parameters=(), constraints=())
    resolver = Resolver(static, {**root.values, **arguments})
    config = replace(
        config,
        tile_shape=tuple(resolver.value(size) for size in config.tile_shape),
        matrix_shape=tuple(resolver.value(size) for size in config.matrix_shape),
        **{
            name: resolver.value(getattr(config, name))
            for name in (
                "stages",
                "warps",
                "consumer_warps",
                "producer_warp",
                "warpgroup",
            )
        },
    )
    buffers = tuple(
        replace(
            buffer,
            slots=resolver.value(buffer.slots),
            bytes_per_slot=resolver.value(buffer.bytes_per_slot),
        )
        for buffer in region.buffers
    )
    ops = []
    for op in region.ops:
        if op.kind in (A.OpKind.COPY, A.OpKind.STORE) and op.region:
            rows, columns = op.region.shape
            if isinstance(columns, str) and columns.isidentifier():
                width = resolver.scalar(f"%{columns}")
                if isinstance(width, int):
                    op = replace(op, region=replace(op.region, shape=(rows, width)))
        ops.append(op)
    return bind_data_types(
        replace(region, config=config, buffers=buffers, ops=tuple(ops)), resolver
    )


def lower_flow(flow):
    return A.ArchIR(
        flow.symbol,
        flow.static,
        flow.tensors,
        tuple(
            lower_region(
                bind_launch_geometry(
                    replace(region, static=replace(flow.static, arguments=()))
                    if region.static == EMPTY
                    else region,
                    flow.static,
                )
            )
            for region in flow.regions
        ),
        flow.stream,
        flow.outputs,
    )
