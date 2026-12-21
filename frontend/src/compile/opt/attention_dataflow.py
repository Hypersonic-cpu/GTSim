"""Lower Experiment 004 transformations of one logical decode attention."""

from dataclasses import dataclass, replace

from parser import ast as A, parse_file

from ..bind import bind_data_types
from ..flow_to_arch import lower_flow
from ..nvidia.gqa import specialize_attention
from ..static import EMPTY, Resolver, bound_resolver


@dataclass(frozen=True)
class Dataflow:
    heads: int = 16
    splits: int = 32
    tile: int = 128
    cta_order: str = "head"
    scores: str = "register"
    k_slots: int = 2
    v_slots: int = 2
    v_after: str = "independent"
    k_tier: str = "HBM"
    v_tier: str = "HBM"
    hbf_ahead: int = 0


def dep(source, label="data", phase=A.Phase.COMPLETE):
    return A.Dependency(source, phase, A.DependencyKind.DATA, label)


def tile(tensor, row, col, height, width):
    return A.SymbolicRegion(
        tensor, (A.IndexExpr(row), A.IndexExpr(col)), (height, width), None
    )


def scratch(name, shape):
    return A.Tensor(
        name,
        shape,
        A.DataType.FP32,
        A.MemorySpace.HBM,
        False,
        A.Layout.ROW_MAJOR,
        False,
    )


def all_rows(label, source, phase=A.Phase.COMPLETE):
    return A.DependencyRule(
        label,
        (source,),
        phase,
        A.Selection.ALL,
        "true",
        (("wave", "%wave"), ("k", "%k")),
    )


def bindings(values):
    return tuple(A.StaticBinding(k, repr(v)) for k, v in values.items())


def restrict(region, ops, used_tensors, used_buffers):
    ids = {op.id for op in ops}
    return replace(
        region,
        ops=tuple(
            replace(
                op, dependencies=tuple(d for d in op.dependencies if d.source in ids)
            )
            for op in ops
        ),
        tensors=tuple(t for t in region.tensors if t.id in used_tensors),
        buffers=tuple(b for b in region.buffers if b.id in used_buffers),
        mapping=replace(
            region.mapping,
            store=tuple(b for b in region.mapping.store if b[0] in used_buffers),
        ),
        dependency_rules=tuple(
            replace(rule, sources=tuple(s for s in rule.sources if s in ids))
            for rule in region.dependency_rules
            if any(s in ids for s in rule.sources)
        ),
    )


def map_ctas(region, order):
    if order == "head":
        return region
    variables = {
        "SPLIT": "floordiv(%cta,%HKV*%QB) mod %S",
        "QBLOCK": "floordiv(%cta,%HKV) mod %QB",
        "KVHEAD": "%cta mod %HKV",
    }
    return replace(
        region,
        static=replace(
            region.static,
            bindings=tuple(
                replace(b, expression=variables[b.id]) if b.id in variables else b
                for b in region.static.bindings
            ),
        ),
    )


def schedule_loads(region, candidate, score_input=False):
    """Set the reuse distance for each buffer independently of consumer order."""
    k_source = "delta" if score_input else "qk"
    rewrite = {
        "reuse_k": (candidate.k_slots, k_source),
        "reuse_v": (candidate.v_slots, "pv"),
    }
    rules = tuple(
        replace(
            rule,
            sources=(rewrite[rule.id][1],),
            static_if=f"%k >= {rewrite[rule.id][0]}",
            producer_bindings=(("wave", "%wave"), ("k", f"%k-{rewrite[rule.id][0]}")),
        )
        if rule.id in rewrite
        else rule
        for rule in region.dependency_rules
    )
    trigger = {
        "producer_issue": ("score" if score_input else "qk", A.Phase.ISSUE),
        "probability": ("prob_cast", A.Phase.COMPLETE),
    }.get(candidate.v_after)
    ops = []
    value = None
    for op in region.ops:
        if op.id in ("key", "pad_k") or score_input and op.id == "score":
            op = replace(op, dependencies=(dep(k_source, "reuse_k"),))
        if op.slot:
            slots = (
                candidate.v_slots if op.slot.buffer == "v_stage" else candidate.k_slots
            )
            op = replace(
                op, slot=replace(op.slot, stage=replace(op.slot.stage, modulus=slots))
            )
        if op.id == "value":
            value = op
            if trigger:
                source, phase = trigger
                rules += (all_rows("start_v", source, phase),)
                value = replace(
                    op, dependencies=op.dependencies + (dep(source, "start_v", phase),)
                )
            continue
        if op.id == "pv":
            ops.append(value)
        ops.append(op)
    if value and not any(op.id == "pv" for op in ops):
        raise ValueError("V load is missing its AV consumer")
    buffers = tuple(
        replace(b, slots=candidate.k_slots)
        if b.id == "k_stage"
        else replace(b, slots=candidate.v_slots)
        if b.id == "v_stage"
        else b
        for b in region.buffers
    )
    return replace(region, ops=tuple(ops), buffers=buffers, dependency_rules=rules)


def split_scores(region, score_tensor, candidate):
    by_id = {op.id: op for op in region.ops}
    score_box = tile("Scores", "%QBASE", "%START+%k*%TILE", "R_VALID", "VALID")
    score_out = replace(
        by_id["partial_out"],
        id="write_scores",
        scope=A.Scope.PIPELINE,
        operands=(by_id["score"].results[0].id,),
        dependencies=(dep("score", "score_rows"),),
        region=score_box,
        destination="Scores",
    )
    qk_ids = {"query", "pad_q", "key", "pad_k", "qk", "score"}
    qk = restrict(
        replace(region, tensors=region.tensors + (score_tensor,)),
        tuple(op for op in region.ops if op.id in qk_ids) + (score_out,),
        {"Q", "K", "Scores"},
        {"q", "k_stage", "barriers"},
    )
    # Hold the single score staging buffer until its TMA store completes.
    score_reuse = A.DependencyRule(
        "reuse_scores",
        ("write_scores",),
        A.Phase.COMPLETE,
        A.Selection.ALL,
        "%k > 0",
        (("wave", "%wave"), ("k", "%k-1")),
    )
    qk = replace(
        qk,
        dependency_rules=qk.dependency_rules
        + (score_reuse, all_rows("score_rows", "score")),
        ops=tuple(
            replace(
                op,
                dependencies=op.dependencies + (dep("write_scores", "reuse_scores"),),
            )
            if op.id == "score"
            else op
            for op in qk.ops
        ),
        buffers=qk.buffers
        + (
            A.Buffer(
                "score_store",
                1,
                A.AccessMode.READ_WRITE,
                candidate.heads * candidate.tile * 4,
            ),
        ),
        mapping=replace(
            qk.mapping,
            store=qk.mapping.store + (("score_store", A.MemorySpace.SHARED),),
        ),
    )
    score = replace(
        by_id["key"],
        id="score",
        region=score_box,
        results=by_id["score"].results,
        event="score_ready",
    )
    av = restrict(
        replace(region, tensors=region.tensors + (score_tensor,)),
        tuple(
            score if op.id == "score" else op
            for op in region.ops
            if op.id not in qk_ids - {"score"}
        ),
        {"Scores", "V", "Partial", "LSE", "O"},
        {"k_stage", "v_stage", "barriers"},
    )
    reuse = next(rule for rule in region.dependency_rules if rule.id == "reuse_k")
    av = replace(
        av,
        dependency_rules=av.dependency_rules + (reuse,),
        ops=tuple(
            replace(
                op,
                dependencies=tuple(
                    dep("score") if d.source == "score" else d for d in op.dependencies
                ),
            )
            for op in av.ops
        ),
        buffers=tuple(
            replace(b, bytes_per_slot=candidate.heads * candidate.tile * 4)
            if b.id == "k_stage"
            else b
            for b in av.buffers
        ),
    )
    return schedule_loads(qk, candidate), schedule_loads(
        av, candidate, score_input=True
    )


def direct_output(region):
    out = next(t for t in region.tensors if t.id == "O")
    ops = []
    for op in region.ops:
        if op.id in ("lse_out", "log_sum", "lse"):
            continue
        if op.id == "partial_out":
            op = replace(
                op,
                id="output",
                destination="O",
                cast=out.dtype,
                region=tile("O", "%QBASE", "0", "R_VALID", "D"),
            )
        ops.append(op)
    return restrict(
        region, ops, {"Q", "K", "V", "Scores", "O"}, {b.id for b in region.buffers}
    )


def instantiate(source, lib, model, candidate):
    if (
        candidate.cta_order not in ("head", "split")
        or candidate.scores not in ("register", "HBM")
        or candidate.v_after not in ("independent", "producer_issue", "probability")
        or any(t not in ("HBM", "HBF") for t in (candidate.k_tier, candidate.v_tier))
        or min(candidate.k_slots, candidate.v_slots) < 1
    ):
        raise ValueError("unsupported attention transformation")
    program = parse_file(source)
    (launch,) = program.launches
    static = replace(program.static, arguments=bindings(model))
    root = bound_resolver(static, Resolver(EMPTY, {})).materialize_constants()
    workload = bind_data_types(program, root)
    placement = {
        "K": A.MemorySpace(candidate.k_tier),
        "V": A.MemorySpace(candidate.v_tier),
    }
    tensors = {
        t.id: replace(t, tier=placement.get(t.id, t.tier)) for t in workload.tensors
    }
    hq, batch, splits, dim = model["HQ"], model["B"], candidate.splits, model["D"]
    if splits > 1:
        tensors["Partial"] = scratch("Partial", (batch * hq * splits, dim))
        tensors["LSE"] = scratch("LSE", (batch * hq * splits, 1))
    else:
        # Required when instantiating the common online schedule. These
        # tensors are removed before emitting an unsplit workload.
        tensors["Partial"] = scratch("Partial", (batch * hq, dim))
        tensors["LSE"] = scratch("LSE", (batch * hq, 1))

    def load(name, params, inputs, outputs):
        base = parse_file(lib / "attention/gqa" / name)
        (region,) = base.regions
        from ..nvidia.gqa import attention_signature

        region = attention_signature(region, len(inputs), len(outputs))
        region = replace(
            region,
            static=replace(base.static, arguments=bindings(params)),
            tensors=tuple(tensors[t.id] for t in region.tensors),
        )
        return specialize_attention(
            region, root, tensors, inputs, outputs, allow_unsplit=True
        )

    args = dict(
        model,
        R=candidate.heads,
        S=splits,
        TILE=candidate.tile,
        STAGES=max(candidate.k_slots, candidate.v_slots),
    )
    online = load(
        "fa3_decode.flowir", args, launch.inputs, ("Partial", "LSE")
    )
    online = map_ctas(
        replace(online, tensors=online.tensors + (tensors["O"],)), candidate.cta_order
    )
    if candidate.scores == "HBM":
        stride = (max(model["CONTEXTS"]) + 32) // 32 * 32
        tensors["Scores"] = scratch("Scores", (batch * hq, stride))
        qk, av = split_scores(online, tensors["Scores"], candidate)
        regions = [("qk", qk), ("av", direct_output(av) if splits == 1 else av)]
    else:
        online = schedule_loads(online, candidate)
        regions = [("online", direct_output(online) if splits == 1 else online)]
    if splits == 1:
        del tensors["Partial"], tensors["LSE"]
    else:
        combine = load(
            "attention_split_kv_reduce.flowir",
            dict(B=batch, HQ=hq, D=dim, NUM_SMS=model["NUM_SMS"], S=splits),
            ("Partial", "LSE"),
            launch.outputs,
        )
        combine = replace(
            combine,
            ops=tuple(
                replace(op, region=tile("O", "%cta", "0", 1, "D"))
                if op.id == "output"
                else op
                for op in combine.ops
            ),
        )
        regions.append(("merge", combine))
    ordered = tuple(
        replace(
            r,
            symbol=name,
            mapping_symbol=name + "_mapping",
            after=(regions[i - 1][0],) if i else (),
        )
        for i, (name, r) in enumerate(regions)
    )
    flow = A.FlowIR(
        program.symbol,
        static,
        tuple(tensors.values()),
        ordered,
        program.streams[0],
        program.returns,
    )
    return program, flow, lower_flow(flow)


class AttentionPrefetch:
    """Disjoint contiguous HBF ranges, released by their last TMA consumer."""

    def __init__(self, distance, tensors, range_bytes):
        self.distance = distance
        self.range_bytes = range_bytes
        self.starts = {}
        self.spans = []
        for tensor in tensors:
            self.starts[tensor.id] = len(self.spans), tensor.shape[1] * 2
            size = tensor.shape[0] * tensor.shape[1] * 2
            if size % 128:
                raise ValueError("KV prefetch needs a line-aligned tensor extent")
            self.spans.extend(
                (tensor.id, start, min(range_bytes, size - start))
                for start in range(0, size, range_bytes)
            )

    def accepts(self, tensor):
        return tensor in self.starts

    def consumer(self, node):
        row, col, height, width = node.tile
        base, stride = self.starts[node.tensor]
        if col or width * 2 != stride:
            raise ValueError("KV prefetch expects complete token vectors")
        spans = list(
            range(
                base + row * stride // self.range_bytes,
                base + (row + height - 1) * stride // self.range_bytes + 1,
            )
        )
        # A token vector can straddle a range on non-power-of-two head dims.
        last = base + ((row + height) * stride - 1) // self.range_bytes
        if last > spans[-1]:
            spans.append(last)
        return dict(node=node.id, regions=spans, spans=spans)

    def emit(self, writer, consumers):
        writer.send("LookaheadBegin", distance=self.distance)
        for tensor, offset, size in self.spans:
            writer.send("LookaheadSpan", tensor=tensor, offset=offset, bytes=size)
        for i in range(len(self.spans)):
            writer.send("LookaheadRegion", spans=[i])
        for start in range(0, len(consumers), 64):
            writer.send("LookaheadConsumers", consumers=consumers[start : start + 64])
