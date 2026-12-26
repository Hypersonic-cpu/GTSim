"""Link ordered invocations into one structured FlowIR, using supplied schedules."""

from dataclasses import replace
from pathlib import Path
from parser import ast as A, parse_file
from .static import EMPTY, Resolver, bound_resolver, source_symbol
from .bind import bind_data_types, bind_tensors


def compile_program(program_path, parameters, kernel_paths):
    program = parse_file(program_path)
    static = replace(
        program.static,
        # Program constants may provide defaults for launch overrides.
        # Remove overridden definitions so later materialization cannot
        # shadow the explicit value with the source default.
        bindings=tuple(
            binding
            for binding in program.static.bindings
            if binding.id not in parameters
        ),
        arguments=tuple(
            A.StaticBinding(name, repr(value)) for name, value in parameters.items()
        ),
    )
    root = bound_resolver(static, Resolver(EMPTY, {}))
    program = bind_data_types(program, root)
    (stream,) = program.streams
    kernels = {}
    for path in sorted(set(map(Path, kernel_paths))):
        symbol = source_symbol(path)
        if symbol in kernels:
            raise ValueError(
                f"duplicate FlowIR symbol @{symbol} in {kernels[symbol]} and {path}"
            )
        kernels[symbol] = path
    tensors = {tensor.id: tensor for tensor in program.tensors}
    invocations = {inv.id: inv for inv in program.launches}
    regions, events, produced = [], {}, {t.id for t in program.tensors if t.external}
    for command in program.commands:
        if command.kind == A.CommandKind.SYNCHRONIZE:
            if command.target != stream or any(
                event not in events for event in command.after
            ):
                raise ValueError(
                    "synchronization references an unavailable stream/event"
                )
            continue
        if command.kind != A.CommandKind.LAUNCH:
            raise ValueError(
                f"unsupported ordered-stream command: {command.kind.value}"
            )
        invocation = invocations[command.target]
        if not set(invocation.inputs) <= produced:
            raise ValueError(f"input has no preceding producer: {invocation.id}")
        if invocation.implementation not in kernels:
            raise ValueError(
                f"{invocation.id}: unknown FlowIR symbol @{invocation.implementation}"
            )
        flow = parse_file(kernels[invocation.implementation])
        (kernel,) = flow.regions
        from .nvidia.gqa import attention_signature, specialize_attention

        kernel = attention_signature(
            kernel, len(invocation.inputs), len(invocation.outputs)
        )
        if (len(kernel.inputs), len(kernel.outputs)) != (
            len(invocation.inputs),
            len(invocation.outputs),
        ):
            raise ValueError(
                f"{invocation.id}: tensor arity differs from FlowIR kernel signature"
            )
        bindings = dict(
            zip(
                (*kernel.inputs, *kernel.outputs),
                (*invocation.inputs, *invocation.outputs),
            )
        )
        arguments = tuple(
            A.StaticBinding(name, expr) for name, expr in invocation.attributes
        )
        region = bind_tensors(
            replace(
                kernel,
                static=replace(
                    flow.static,
                    bindings=tuple(
                        binding
                        for binding in flow.static.bindings
                        if binding.id not in {arg.id for arg in arguments}
                    ),
                    arguments=arguments,
                ),
            ),
            bindings,
        )
        if invocation.guard:
            region = replace(
                region,
                static=replace(
                    region.static,
                    arguments=region.static.arguments
                    + (A.StaticBinding("__program_guard", invocation.guard.condition),),
                ),
                static_ifs=region.static_ifs
                + (A.StaticIf(invocation.id, "%__program_guard", ()),),
            )
        region = specialize_attention(
            region, root, tensors, invocation.inputs, invocation.outputs
        )
        regions.append(
            replace(
                region,
                symbol=invocation.id,
                mapping_symbol=invocation.id + "_mapping",
                after=(regions[-1].symbol,) if regions else (),
            )
        )
        events.update((event, invocation.id) for event in invocation.events)
        produced.update(invocation.outputs)
    if (
        not set(program.returns) <= produced
        or not set(program.return_after) <= events.keys()
    ):
        raise ValueError("return references unavailable tensors/events")
    return A.FlowIR(
        program.symbol,
        static,
        program.tensors,
        tuple(regions),
        stream,
        program.returns,
    )
