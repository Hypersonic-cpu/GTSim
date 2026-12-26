"""Shared scheduled SIMD, reduction, SFU and memory instruction selection."""

from parser import ast as A
from .hopper import index, dimension


def select_vector(op, flow):
    steps = []
    copy_warp = next(
        (
            argument.expression
            for argument in op.static_args
            if argument.id == "copy_warp"
        ),
        flow.config.producer_warp,
    )
    compute_executor = (
        index("%executor")
        if any(loop.variable == "executor" for loop in op.iterations)
        else index(0)
    )
    if op.kind in (A.OpKind.COPY, A.OpKind.STORE):
        leading = None  # Filled from the declaration by the target-region pass.
        dtype = op.results[0].dtype if op.results else op.cast
        dependencies = op.dependencies
        if op.kind == A.OpKind.STORE:
            steps.append(
                A.NativeStep(
                    A.NativeOpcode.SHARED_STORE,
                    A.ExecutionResource.STORE,
                    compute_executor,
                    op.iterations,
                    op.region,
                    dtype,
                    None,
                    dependencies,
                    (),
                    (),
                    op.guard,
                    op.static_args,
                )
            )
            opcode, resource, dependencies, inputs = (
                A.NativeOpcode.TMA_STORE,
                A.ExecutionResource.STORE,
                (),
                (0,),
            )
        else:
            opcode, resource, inputs = (
                A.NativeOpcode.ASYNC_LOAD
                if "async_copy" in op.capabilities
                else A.NativeOpcode.TMA_LOAD,
                A.ExecutionResource.LOAD,
                (),
            )
        steps.append(
            A.NativeStep(
                opcode,
                resource,
                index(copy_warp),
                op.iterations,
                op.region,
                dtype,
                leading,
                dependencies,
                inputs,
                (),
                op.guard,
                op.static_args,
            )
        )
    else:
        opcode = op.compute_opcode
        resource = opcode.compute_resource
        steps.append(
            A.NativeStep(
                opcode,
                resource,
                compute_executor,
                op.iterations,
                None,
                op.results[0].dtype,
                None,
                op.dependencies,
                (),
                op.work_shape or op.results[0].shape,
                op.guard,
                op.static_args,
            )
        )
    return A.NativePattern(op.id, op.scope, tuple(steps), op.dependencies)
