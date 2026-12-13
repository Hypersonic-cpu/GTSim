"""Render independent AST fields to assembly; no original source text is used."""

from . import ast as A
from .static import emit as static_declarations


def enum(value):
    return value.value if hasattr(value, "value") else value


def names(values, prefix):
    return ", ".join(prefix + v for v in values)


def tensor(value, layout=False, symbolic=False):
    shape = "x".join(
        ("%" if symbolic and isinstance(d, str) else "") + str(d) for d in value.shape
    )
    return (
        f"tensor<{shape}x{enum(value.dtype)}"
        + (f", {enum(value.layout)}" if layout and value.layout else "")
        + ">"
    )


def index(value):
    return value.expression


def region(value):
    return f"@{value.tensor}[{', '.join(index(x) for x in value.offsets)}]<{'x'.join(map(str, value.shape))}>"


def operand(value):
    return (
        "%"
        + enum(value.producer)
        + (".prev" if value.iteration_delta < 0 else "")
        + (
            f"<{'zero' if value.initial == 0 else enum(value.initial)}>"
            if value.initial is not None
            else ""
        )
    )


def _flowop(op):
    role = op.id
    deps = (
        " after["
        + ", ".join(
            f"@{enum(d.source)}.{enum(d.phase)}:{d.label}" for d in op.dependencies
        )
        + "]"
        if op.dependencies
        else ""
    )
    reads = "reads[" + ", ".join(operand(v) for v in op.operands) + "]"
    capabilities = (
        " requires<" + ", ".join(op.capabilities) + ">" if op.capabilities else ""
    )
    event = f"!{op.event} = " if op.event else ""
    slot = (
        f"%{op.slot.buffer}.s({op.slot.stage.iteration.index.expression} mod {op.slot.stage.modulus})"
        if op.slot
        else ""
    )
    if op.kind == A.OpKind.ACQUIRE:
        return f"flow.acquire @{op.id} scope<{enum(op.scope)}> slots[{slot}]{deps}"
    if op.kind == A.OpKind.RELEASE:
        return f"flow.release @{op.id} slots[{slot}]{deps}"
    if op.kind == A.OpKind.COPY:
        result = op.results[0]
        ty = "x".join(map(str, result.shape)) + "x" + enum(result.dtype)
        return (
            f"%{role}, "
            + event
            + f"flow.load_async @{op.id} {region(op.region)}"
            + (f" to {op.destination}" if op.destination else "")
            + " by %producer"
            + (f" slots[{slot}]" if slot else "")
            + f"{deps}{capabilities} : tensor<{ty}>"
        )
    if op.kind == A.OpKind.MATRIX:
        result = op.results[0]
        ty = "x".join(map(str, result.shape)) + "x" + enum(result.dtype)
        return (
            (f"%{role}, {event}" if event else f"%{role} = ")
            + f"flow.matmul @{op.id} {reads}"
            + (f" on_tile<{region(op.region)}>" if op.region else "")
            + f" by %matrix{deps}{capabilities} : tensor<{ty}>"
        )
    return (
        event
        + f"flow.store_async @{op.id} {reads}"
        + (f" cast<{enum(op.cast)}>" if op.cast else "")
        + f" to {region(op.region)} by %producer{deps}{capabilities}"
    )


def flowop(op):
    if op.kind == A.OpKind.COMPUTE:
        text = f"%{op.id} = flow.compute @{op.id} opcode<{enum(op.compute_opcode)}>"
        text += " reads[" + ", ".join(operand(v) for v in op.operands) + "]"
        if op.dependencies:
            text += (
                " after["
                + ", ".join(
                    f"@{d.source}.{d.phase.value}:{d.label}" for d in op.dependencies
                )
                + "]"
            )
        result = op.results[0]
        text += f" : tensor<{'x'.join(map(str, result.shape))}x{enum(result.dtype)}>"
    else:
        text = _flowop(op)
    if "scope<" not in text:
        text += f" scope<{op.scope.value}>"
    for loop in op.iterations:
        text += f" iterate<%{loop.variable} = 0 to {loop.stop}>"
    if op.work_shape:
        text += f" work<{'x'.join(map(str, op.work_shape))}>"
    if op.guard != "true":
        text += f" static.if<{op.guard}>"
    if op.static_args:
        text += (
            " static.args<"
            + ", ".join(v.id + "=" + v.expression for v in op.static_args)
            + ">"
        )
    return text


def prog(ir):
    lines = [f"prog.program @{ir.symbol} {{"]
    lines += static_declarations(ir.static)
    for t in ir.tensors:
        lines.append(
            f"  prog.tensor @{t.id} : {tensor(t, symbolic=True)} storage<{enum(t.tier)}>"
            + (" external" if t.external else "")
            + (" readonly" if t.read_only else "")
        )
    launches = {v.id: v for v in ir.launches}
    for stream in ir.streams:
        lines.append(f"  prog.stream @{stream} ordered {{")
        for command in ir.commands:
            if command.kind == A.CommandKind.LAUNCH:
                inv = launches[command.target]
                lhs = names(inv.outputs, "%") + ", " + names(inv.events, "!")
                begin = len(lines)
                lines += [
                    f"    {lhs} = prog.launch @{inv.id}",
                    f"        implementation<@{inv.implementation}>",
                    f"        inputs[{names(inv.inputs, '@')} ] outputs[{names(inv.outputs, '@')} ]".replace(
                        " ]", "]"
                    ),
                    "        attrs{"
                    + ", ".join(f"{k}={v}" for k, v in inv.attributes)
                    + "}",
                ]
                if inv.guard:
                    lines[begin:] = [
                        "    static.if <" + inv.guard.condition + "> {",
                        *("  " + line for line in lines[begin:]),
                        "    }",
                    ]
            else:
                lines.append(
                    f"    prog.synchronize @{command.target} after[{names(command.after, '!')}]"
                )
        lines.append("  }")
    lines += [
        f"  prog.return {names(ir.returns, '@')} after[{names(ir.return_after, '!')}]",
        "}",
    ]
    return "\n".join(lines) + "\n"


def flow_region(ir):
    lines = [
        f"flow.region @{ir.symbol} schedule<{ir.schedule_id}> target<{ir.mapping.target}>"
        + (f" origin<@{ir.origin}>" if ir.origin else "")
        + f" inputs[{names(ir.inputs, '@')}] outputs[{names(ir.outputs, '@')}]"
        + f" after[{names(ir.after, '@')}] {{"
    ]
    lines += static_declarations(ir.static)
    lines += [
        f"  flow.tensor @{t.id} : {tensor(t, layout=True, symbolic=True)}"
        for t in ir.tensors
    ]
    p = ir.config
    lines += [
        f"  flow.schedule_config tile({'x'.join(map(str, p.tile_shape))}) stages({p.stages})",
        f"      warps({p.warps}) consumer_warps({p.consumer_warps})",
        f"      producer_warp({p.producer_warp}) warpgroup({p.warpgroup})",
        f"      matrix_tile({'x'.join(map(str, p.matrix_shape))})",
    ]
    lines += [
        f"  flow.loop @{loop.id} %{loop.variable} = {loop.start} to {loop.stop} step {loop.step}"
        for loop in ir.domain.loops
    ]
    for rule in ir.dependency_rules:
        sources = ", ".join(f"@{source}.{enum(rule.phase)}" for source in rule.sources)
        bindings = ", ".join(
            f"%{key} = {value}" for key, value in rule.producer_bindings
        )
        declaration = f"flow.dependency_rule @{rule.id} from[{sources}] at[{bindings}] select<{enum(rule.selection)}>"
        if rule.static_if == "true":
            lines.append("  " + declaration)
        else:
            lines += [f"  static.if <{rule.static_if}> {{", "    " + declaration, "  }"]
    lines += [
        f"  flow.executor %{executor.id} role<{enum(executor.role)}> organization<{enum(executor.organization)}>"
        for executor in ir.executors
    ]
    lines += [
        f"  flow.buffer %{buffer.id} slots({buffer.slots}) access<{enum(buffer.access)}> : bytes_per_slot<{buffer.bytes_per_slot}>"
        for buffer in ir.buffers
    ]
    lines += [
        f"  flow.buffer_view %{view.id} of %{view.buffer} offset<{view.offset}> : buffer<{'x'.join(map(str, view.shape))}x{enum(view.dtype)}>"
        for view in ir.buffer_views
    ]
    for branch in ir.static_ifs:
        lines.append(
            f"  flow.guard @{branch.id} condition<{branch.condition}> scope[{names(branch.iterations, '%')}]"
        )
    pipeline_ops = [i for i, op in enumerate(ir.ops) if op.scope == A.Scope.PIPELINE]
    start = pipeline_ops[0] if pipeline_ops else 0
    stop = pipeline_ops[-1] + 1 if pipeline_ops else 0
    lines += ["  " + flowop(op) for op in ir.ops[:start]]
    pipe = ir.domain.pipeline
    lines += [
        f"  flow.pipeline @{pipe.id} %{pipe.loop.variable} = {pipe.loop.start} to {pipe.loop.stop} step {pipe.loop.step} depth({pipe.depth})",
        "      generation_counts_per_wave["
        + ", ".join(map(str, pipe.stage.generation_counts_per_wave))
        + "] {",
    ]
    lines += ["    " + flowop(op) for op in ir.ops[start:stop]]
    lines += ["  }", *("  " + flowop(op) for op in ir.ops[stop:])]
    lines.append("}")
    if ir.mapping_symbol:
        m = ir.mapping
        lines += [
            "",
            f"mapping.program @{ir.mapping_symbol} flow<@{ir.symbol}>",
            f"    target<{m.target}> placement<{enum(m.placement)}> {{",
        ]
        for executor, unit in m.execute:
            name = next(value.id for value in ir.executors if value.role == executor)
            cap = "bulk_copy" if executor == A.ExecutorRole.PRODUCER else "matrix.mma"
            lines.append(f"  map.execute @{name} capability<{cap}> -> @{unit}")
        lines += [
            f"  map.store @{buffer} -> @{enum(storage)}" for buffer, storage in m.store
        ]
        lines += [
            f"  map.route @input_route capability<{cap}> @{enum(src)} -> @{enum(dst)} via<@tma_route>"
            for src, dst, cap in m.routes
        ] + ["}"]
    return "\n".join(lines) + "\n"


def flow(ir):
    header = f"flow.program @{ir.symbol}"
    if ir.stream:
        header += f" stream<@{ir.stream}>"
    header += f" outputs[{names(ir.outputs, '@')}] {{"
    lines = [header, *static_declarations(ir.static)]
    lines += [
        f"  flow.tensor @{t.id} : {tensor(t, layout=True, symbolic=True)}"
        + (f" storage<{enum(t.tier)}>" if t.tier else "")
        + (" external" if t.external else "")
        + (" readonly" if t.read_only else "")
        for t in ir.tensors
    ]
    for region in ir.regions:
        lines.extend("  " + line for line in flow_region(region).rstrip().splitlines())
    return "\n".join([*lines, "}"]) + "\n"


def serialize(ir):
    if isinstance(ir, A.ProgIR):
        return prog(ir)
    if isinstance(ir, A.FlowIR):
        return flow(ir)
    if isinstance(ir, A.ArchIR):
        from .native import write as write_arch

        return write_arch(ir)
    from .json_codec import dumps

    return dumps(ir)
