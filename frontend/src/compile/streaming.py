"""Kernel-at-a-time frontend producer and the Unix framed transport.

The producer keeps the bound ArchIR and a compact launch plan. Native
instructions are emitted directly from ``NativeExpander.expand_to`` when the
GTSim process asks for one launch; no program-wide execution graph is built.
"""

from dataclasses import asdict, dataclass, replace
import json
import socket
import struct
from typing import Any

from parser import ast as A
from .cta_expansion import expand_ctas, expansion_options
from .expand_native import NativeExpander
from .static import EMPTY, Resolver, bound_resolver
from .opt.prefetch import PageBudget, spans

PIPELINES = {
    A.ExecutionResource.LOAD: "LD",
    A.ExecutionResource.STORE: "ST",
    A.ExecutionResource.MATRIX: "Tensor",
    A.ExecutionResource.ARITHMETIC: "SIMD",
    A.ExecutionResource.SPECIAL_FUNCTION: "SFU",
    A.ExecutionResource.SHUFFLE: "SHFL",
}


PROTOCOL_VERSION = 1
_BATCH_PREFIX = b'{"type":"InstructionBatch","instructions":['
_BATCH_SUFFIX = b"]}"
_BATCH_OVERHEAD = len(_BATCH_PREFIX) + len(_BATCH_SUFFIX)
_encode_json = json.JSONEncoder(separators=(",", ":")).encode


class SocketFramedTransport:
    """Length-prefixed JSON transport matching runtime/stream_protocol.h."""

    def __init__(self, sock, max_frame=1 << 20):
        self.sock = sock
        self.max_frame = max_frame

    def send(self, message_type, **fields):
        self._send_payload(_encode_json({"type": message_type, **fields}).encode())

    def send_instruction_batch(self, records):
        self._send_payload(_BATCH_PREFIX + b",".join(records) + _BATCH_SUFFIX)

    def _send_payload(self, payload):
        if not payload or len(payload) > self.max_frame:
            raise ValueError("stream message exceeds frame limit")
        self.sock.sendall(struct.pack("<I", len(payload)) + payload)

    def receive(self):
        header = self._read_exact(4)
        (length,) = struct.unpack("<I", header)
        if not length or length > self.max_frame:
            raise ValueError("invalid stream frame length")
        message = json.loads(self._read_exact(length))
        if not isinstance(message, dict) or not message.get("type"):
            raise ValueError("stream message has no type")
        return message

    def _read_exact(self, count):
        result = bytearray()
        while len(result) < count:
            part = self.sock.recv(count - len(result))
            if not part:
                raise EOFError("GTSim stream closed")
            result.extend(part)
        return bytes(result)


@dataclass(frozen=True)
class LaunchPlan:
    launch_id: str
    stream_id: str
    arch_region_index: int
    tensor_bindings: tuple[tuple[int, int], ...]
    sequence: int
    read_aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProgramPlan:
    stream_id: str
    tensors: tuple[dict, ...]
    commands: tuple[dict, ...]
    launches: tuple[LaunchPlan, ...]
    prefetches: tuple[dict, ...] = ()
    symbol: str = "program"
    launch_overhead_cycles: int = 0


def _tensor_record(tensor):
    result = {
        "id": tensor.id,
        "name": tensor.name,
        "shape": list(tensor.shape),
        "strides": list(tensor.strides),
        "dtype": tensor.dtype.value,
        "tier": tensor.tier.value,
        "preloaded": tensor.preloaded,
        "read_only": tensor.read_only,
    }
    if tensor.tile_major is not None:
        result["tile_major"] = asdict(tensor.tile_major)
    return result


def make_program_plan(source_program, arch, regions, tensors, prefetch=None):
    """Build compact runtime metadata directly from source/ArchIR.

    No complete execution graph or legacy manifest dictionary is constructed. A
    launch sequence is the only cross-kernel dependency because the runner
    owns one ordered stream and retains at most one active DAG.
    """
    streams = tuple(getattr(source_program, "streams", (arch.stream,)))
    if len(streams) != 1 or not streams[0]:
        raise ValueError("streaming execution supports exactly one stream")
    stream = streams[0]
    region_indices = {region.symbol: i for i, region in enumerate(regions)}
    origin_launches = getattr(prefetch, "origin_launches", None) or {}

    def children(launch_id):
        return tuple(
            child
            for child in origin_launches.get(launch_id, (launch_id,))
            if child in region_indices
        )

    source_commands = tuple(getattr(source_program, "commands", ()))
    command_launches = tuple(
        child
        for command in source_commands
        if command.kind == A.CommandKind.LAUNCH
        for child in children(command.target)
    )
    launch_ids = command_launches or tuple(region.symbol for region in regions)
    if set(launch_ids) != set(region_indices) or len(launch_ids) != len(region_indices):
        raise ValueError("single-stream command order must match active ArchIR regions")
    launches = []
    for sequence, launch_id in enumerate(launch_ids):
        launches.append(
            LaunchPlan(
                launch_id,
                stream,
                region_indices[launch_id],
                tuple((tensor.id, tensor.id) for tensor in tensors),
                sequence,
            )
        )
    commands = []
    for command in source_commands:
        if command.kind == A.CommandKind.LAUNCH:
            commands.extend(
                {"kind": "LaunchKernel", "target": child}
                for child in children(command.target)
            )
        elif command.kind == A.CommandKind.SYNCHRONIZE:
            if command.target and command.target != stream:
                raise ValueError("cross-stream synchronize is unsupported")
            commands.append({"kind": "StreamSynchronize", "target": command.target})
        elif command.kind == A.CommandKind.RECORD_EVENT:
            commands.append({"kind": "RecordEvent", "target": command.target})
        elif command.kind == A.CommandKind.WAIT_EVENT:
            commands.append({"kind": "WaitEvent", "target": command.target})
    if not commands:
        commands = [
            {"kind": "LaunchKernel", "target": launch_id} for launch_id in launch_ids
        ] + [{"kind": "StreamSynchronize", "target": stream}]
    prefetches = []
    if prefetch is not None:
        tensor_ids = {tensor.name: tensor.id for tensor in tensors}
        for item in prefetch.queue:
            record = {
                "id": item.id,
                "tensor": tensor_ids[item.span.tensor],
                "offset": item.span.offset,
                "bytes": item.span.bytes,
            }
            if item.buffer is not None:
                record["buffer"] = asdict(item.buffer)
            prefetches.append(record)
        users = {}
        for item in prefetch.queue:
            for name in item.consumers:
                users.setdefault(name, []).append(item.id)
        launches = [
            replace(launch, read_aliases=tuple(users.get(launch.launch_id, ())))
            for launch in launches
        ]
        enqueue = {}
        release = {}
        for item in prefetch.queue:
            enqueue.setdefault(item.enqueue_at, []).append(item.id)
            release.setdefault(item.consumers[-1], []).append(item.id)
        expanded = []
        launch_index = 0
        for command in commands:
            if command["kind"] == "LaunchKernel":
                target = command["target"]
                expanded.extend(
                    {"kind": "QueuePrefetch", "target": item}
                    for item in enqueue.get(launch_index, ())
                )
                expanded.append(command)
                expanded.extend(
                    {"kind": "Release", "target": item}
                    for item in release.get(target, ())
                )
                launch_index += 1
            else:
                expanded.append(command)
        commands = expanded
    return ProgramPlan(
        stream,
        tuple(_tensor_record(tensor) for tensor in tensors),
        tuple(commands),
        tuple(launches),
        tuple(prefetches),
        arch.symbol,
        0,
    )


class ExecutionIRProducer:
    def __init__(self, arch_ir, plan: ProgramPlan, options=None):
        self.arch_ir = arch_ir
        self.plan = plan
        self.options = options or {}
        self._active_launch = None
        self.cta_reuse, self.cta_workers = expansion_options()

    def emit_program_manifest(self, writer):
        writer.send(
            "ProgramBegin",
            protocol_version=PROTOCOL_VERSION,
            stream_id=self.plan.stream_id,
            symbol=self.plan.symbol,
            launch_overhead_cycles=self.plan.launch_overhead_cycles,
            **(
                {"complete_at_last_node": True}
                if self.options.get("complete_at_last_node")
                else {}
            ),
            **(
                {"prioritize_hbf_demand": True}
                if self.options.get("prioritize_hbf_demand")
                else {}
            ),
            **{
                key: self.options[key]
                for key in ("ideal_read_role", "ideal_launch_suffix")
                if self.options.get(key)
            },
            **(
                {"measure_operations": self.options["measure_operations"]}
                if self.options.get("measure_operations")
                else {}
            ),
            **(
                {"measure_memory_operations": self.options["measure_memory_operations"]}
                if self.options.get("measure_memory_operations")
                else {}
            ),
        )
        roles = self.options.get("tensor_roles", {})
        for tensor in self.plan.tensors:
            role = roles.get(tensor["name"])
            writer.send(
                "TensorDef",
                **{k: v for k, v in tensor.items() if k != "record"},
                **({"role": role} if role else {}),
            )
        contexts = self.options.get("hbf_read_contexts", {})
        tensor_ids = {tensor["name"]: tensor["id"] for tensor in self.plan.tensors}
        for launch in self.plan.launches:
            context = contexts.get(launch.launch_id)
            hbf_context = {"hbf_read_context": context[:2]} if context else {}
            if context and len(context) == 4:
                hbf_context["hbf_lookahead_tensors"] = [
                    tensor_ids[name] for name in context[2:]
                ]
            writer.send(
                "LaunchDef",
                id=launch.launch_id,
                stream_id=launch.stream_id,
                sequence=launch.sequence,
                tensor_bindings=[list(pair) for pair in launch.tensor_bindings],
                read_aliases=list(launch.read_aliases),
                **hbf_context,
            )
        for prefetch in self.plan.prefetches:
            writer.send(
                "PrefetchDef",
                **{k: v for k, v in prefetch.items() if k != "record"},
            )
        for command in self.plan.commands:
            writer.send(
                "CommandDef",
                kind=command["kind"],
                target=command.get("target", ""),
                after=command.get("after", []),
            )
        writer.send("ProgramReady", protocol_version=PROTOCOL_VERSION)

    def emit_kernel(self, launch_id: str, writer) -> None:
        if self._active_launch is not None:
            raise RuntimeError("concurrent kernel expansion is forbidden")
        launch = next((x for x in self.plan.launches if x.launch_id == launch_id), None)
        if launch is None:
            raise KeyError(launch_id)
        self._active_launch = launch_id
        try:
            region = self.arch_ir.regions[launch.arch_region_index]
            root = bound_resolver(
                self.arch_ir.static, Resolver(EMPTY, {})
            ).materialize_constants()
            arguments = {
                arg.id: root.value(arg.expression) for arg in region.static.arguments
            }
            values = {**root.values, **arguments}
            resolver = Resolver(
                replace(region.static, parameters=(), constraints=()), values
            ).materialize_constants()
            tensors = []
            for value in self.arch_ir.tensors:
                shape = tuple(root.value(d) for d in value.shape)
                tensors.append(
                    A.KernelTensor(
                        len(tensors),
                        value.id,
                        shape,
                        _strides(shape),
                        value.dtype,
                        value.tier or A.MemorySpace.HBM,
                        value.external,
                        value.read_only,
                        self.options.get("layouts", {}).get(value.id),
                    )
                )
            by_name = {tensor.name: tensor for tensor in tensors}
            writer.send(
                "KernelBegin",
                launch_id=launch.launch_id,
                stream_id=launch.stream_id,
                sequence=launch.sequence,
                tensor_bindings=[list(pair) for pair in launch.tensor_bindings],
                read_aliases=list(launch.read_aliases),
            )
            ctas = []
            loads = []
            collect_prefetch_loads = (
                self.options.get("prefetch_windows", True)
                and self.options.get("prefetch_config") is not None
                and self.options.get("prefetch_bases") is not None
            )
            prefetch_tensors = (
                {
                    tensor.id
                    for tensor in tensors
                    if tensor.tier == A.MemorySpace.HBF
                    and tensor.preloaded
                    and tensor.read_only
                }
                if collect_prefetch_loads
                else ()
            )
            lookahead = self.options.get("lookahead_regions", {}).get(launch_id)
            access_counts = self.options.get("tensor_accesses")
            if access_counts is not None:
                access_counts = access_counts.setdefault(launch_id, {})
            consumers = []
            store_areas = {}
            instruction_batch = []
            instruction_batch_bytes = _BATCH_OVERHEAD
            batch_limit = min(256 * 1024, getattr(writer, "max_frame", 256 * 1024))
            send_batch = getattr(writer, "send_instruction_batch", None)

            def flush_instructions():
                nonlocal instruction_batch_bytes
                if not instruction_batch:
                    return
                if send_batch is not None:
                    send_batch(instruction_batch)
                else:
                    writer.send(
                        "InstructionBatch",
                        instructions=[
                            json.loads(record) for record in instruction_batch
                        ],
                    )
                instruction_batch.clear()
                instruction_batch_bytes = _BATCH_OVERHEAD

            # A kernel's output contract is the set of tensors it actually
            # stores.  Program-level returns may omit intermediates (e.g. H in
            # a two-GEMM chain), so using ArchIR.outputs here would reject a
            # valid intermediate kernel.
            output_ids = set()

            def emit_cta(cta):
                flush_instructions()
                ctas.append(cta)
                writer.send(
                    "CTA",
                    id=cta.id,
                    sm=cta.sm,
                    warps=cta.warps,
                    shared_bytes=cta.shared_bytes,
                    register_bytes=cta.register_bytes,
                )

            def emit_instruction(node):
                nonlocal instruction_batch_bytes
                if (
                    access_counts is not None
                    and node.tensor is not None
                    and node.opcode
                    in (A.NativeOpcode.TMA_LOAD.value, A.NativeOpcode.TMA_STORE.value)
                ):
                    key = (
                        "load"
                        if node.opcode == A.NativeOpcode.TMA_LOAD.value
                        else "store"
                    )
                    record = access_counts.setdefault(tensors[node.tensor].name, {})
                    record[key + "_ops"] = record.get(key + "_ops", 0) + 1
                    element_bytes = (
                        2 if node.dtype in (A.DataType.BF16, A.DataType.FP16) else 4
                    )
                    record[key + "_bytes"] = (
                        record.get(key + "_bytes", 0)
                        + element_bytes * node.tile[2] * node.tile[3]
                    )
                instruction = {
                    "id": node.id,
                    "name": node.name,
                    "op": node.opcode,
                    "pipeline": PIPELINES[node.resource],
                    "cta": node.cta,
                    "warp": node.warp,
                    "tensor": node.tensor if node.tensor is not None else 0,
                    "dtype": node.dtype.value,
                    "leading_dim": node.leading_dim or 0,
                    "tile": list(node.tile),
                    "after_issue": list(node.after_issue),
                    "after_complete": list(node.after_complete),
                }
                if node.pipeline_iteration is not None:
                    instruction["pipeline_iteration"] = node.pipeline_iteration
                encoded = _encode_json(instruction).encode()
                instruction_bytes = len(encoded)
                if instruction_bytes + _BATCH_OVERHEAD > batch_limit:
                    raise ValueError("one instruction exceeds batch size limit")
                if len(instruction_batch) >= 512 or (
                    instruction_batch_bytes
                    + instruction_bytes
                    + bool(instruction_batch)
                    > batch_limit
                ):
                    flush_instructions()
                instruction_batch.append(encoded)
                instruction_batch_bytes += instruction_bytes + (
                    1 if len(instruction_batch) > 1 else 0
                )
                if (
                    node.opcode == A.NativeOpcode.TMA_LOAD.value
                    and node.tensor is not None
                ):
                    if lookahead is not None and lookahead.accepts(node.tensor):
                        consumers.append(lookahead.consumer(node))
                    elif node.tensor in prefetch_tensors:
                        loads.append(
                            (
                                node.cta,
                                node.pipeline_iteration,
                                node.id,
                                node.tensor,
                                node.tile,
                            )
                        )
                if (
                    node.opcode == A.NativeOpcode.TMA_STORE.value
                    and node.tensor is not None
                ):
                    store_areas[node.tensor] = (
                        store_areas.get(node.tensor, 0) + node.tile[2] * node.tile[3]
                    )
                    output_ids.add(node.tensor)

            expander = NativeExpander(region, resolver, by_name)
            op_count = expand_ctas(
                expander, emit_cta, emit_instruction, self.cta_reuse, self.cta_workers
            )
            flush_instructions()

            if lookahead is not None:
                lookahead.emit(writer, consumers)
            for window in self._prefetch_windows(loads, ctas, tensors):
                writer.send(
                    "PrefetchWindow",
                    buffer={
                        "slot": window.buffer.slot,
                        "count": window.buffer.count,
                        "epoch": window.buffer.epoch,
                    },
                    consumers=list(window.consumers),
                    ranges=[
                        {"tensor": r.tensor, "offset": r.offset, "bytes": r.bytes}
                        for r in window.ranges
                    ],
                )
            partial = [
                tensor_id
                for tensor_id in output_ids
                if store_areas.get(tensor_id, 0)
                < tensors[tensor_id].shape[0] * tensors[tensor_id].shape[1]
            ]
            writer.send(
                "KernelEnd",
                op_count=op_count,
                cta_count=len(ctas),
                outputs=sorted(output_ids),
                partial_outputs=partial,
            )
        finally:
            self._active_launch = None

    def _prefetch_windows(self, loads, ctas, tensors):
        if not self.options.get("prefetch_windows", True):
            return ()
        config = self.options.get("prefetch_config")
        bases = self.options.get("prefetch_bases")
        if config is None or bases is None:
            return ()
        tensors_by_id = {tensor.id: tensor for tensor in tensors}
        tensor_ids_by_name = {tensor.name: tensor.id for tensor in tensors}
        sizes = {
            tensor.name: (
                tensor.tile_major.storage_elements(tensor.shape)
                if tensor.tile_major
                else tensor.shape[0] * tensor.shape[1]
            )
            * (2 if tensor.dtype in (A.DataType.BF16, A.DataType.FP16) else 4)
            for tensor in tensors
        }
        waves, seen, wave = {}, set(), 0
        for cta in ctas:
            if cta.sm in seen:
                wave += 1
                seen = set()
            seen.add(cta.sm)
            waves[cta.id] = wave
        eligible = [
            item
            for item in loads
            if tensors_by_id[item[3]].tier == A.MemorySpace.HBF
            and tensors_by_id[item[3]].preloaded
            and tensors_by_id[item[3]].read_only
        ]
        eligible.sort(
            key=lambda item: (
                waves[item[0]],
                -1 if item[1] is None else item[1],
                item[0],
                item[2],
            )
        )
        windows, consumers = [], []
        budget = PageBudget(config, bases, len(windows) % config.buffer_count)
        active_wave = None

        def finish():
            if not consumers:
                return
            windows.append(
                A.PrefetchWindow(
                    A.PrefetchBuffer(
                        len(windows) % config.buffer_count,
                        config.buffer_count,
                        len(windows),
                    ),
                    tuple(consumers),
                    tuple(
                        A.PrefetchRange(
                            tensor_ids_by_name[span.tensor], span.offset, span.bytes
                        )
                        for span in spans(budget.pages, sizes, config)
                    ),
                )
            )

        for cta_id, iteration, node_id, tensor_id, tile in eligible:
            tensor = tensors_by_id[tensor_id]
            r, c, h, w = tile
            width = 2 if tensor.dtype in (A.DataType.BF16, A.DataType.FP16) else 4
            pages = set()
            if tensor.tile_major:
                pages.update(
                    (tensor.name, p)
                    for p in tensor.tile_major.pages(tensor.shape[1], r, c, h, w)
                )
            else:
                for row in range(r, r + h):
                    begin = (row * tensor.shape[1] + c) * width
                    end = begin + w * width
                    pages.update(
                        (tensor.name, p)
                        for p in range(
                            begin // config.page_bytes,
                            (end - 1) // config.page_bytes + 1,
                        )
                    )
            current_wave = waves[cta_id]
            if current_wave != active_wave:
                finish()
                consumers = []
                budget = PageBudget(config, bases, len(windows) % config.buffer_count)
                active_wave = current_wave
            if not budget.add(pages):
                finish()
                consumers = []
                budget = PageBudget(config, bases, len(windows) % config.buffer_count)
                if not budget.add(pages):
                    raise ValueError("one native copy exceeds a prefetch buffer")
            consumers.append(node_id)
        finish()
        return tuple(windows)


def _strides(shape):
    stride, result = 1, []
    for extent in reversed(shape):
        result.append(stride)
        stride *= extent
    return tuple(reversed(result))
