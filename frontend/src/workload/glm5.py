"""Generate one ordered GLM-5.2 prefill-window workload for the persistent runner."""

import json
from dataclasses import dataclass

import numpy as np

from .glm5_bind import indexer_parameters, parameters
from .glm5_trace import SelectionTrace, source_layer
from .layers import DENSE_FFN, MOE_FFN, DecoderLayer
from .selection import selection_digest, uniform_ids

ATTENTION_SPLITS = 8


def synthetic_decode_inputs(model, layers, history, attention_seed, router_seed,
                            radix_scans, refinement, *, layer_overlap=None,
                            layer_plan=None, request=0, step=0, capacity=None):
    """Inputs for one decode step of one request, with explicit selector cost."""
    topk = model["index_topk"]
    if capacity is None:
        capacity = history + 1
    if not topk <= history + 1 <= capacity <= model["max_position_embeddings"]:
        raise ValueError("decode history cannot support the requested Top-K or model context")
    layer_plan = layer_plan or checkpoint_layers(model, layers)
    sources = sorted({layer.index_source for layer in layer_plan.values()})
    records = []
    ids = []
    previous = None
    for layer in sources:
        chosen = uniform_ids(attention_seed, "attention", request, step, layer, 0,
                             0, history + 1, topk, previous=previous, overlap=layer_overlap)
        ids.append([chosen])
        records.append(["attention", request, step, layer, 0, chosen])
        previous = chosen
    routes = {}
    for layer, spec in layer_plan.items():
        if spec.ffn != MOE_FFN:
            continue
        chosen = uniform_ids(router_seed, "router", request, step, layer, 0,
                             0, model["n_routed_experts"], model["num_experts_per_tok"])
        routes[layer] = np.array([chosen], dtype=np.int32)
        records.append(["router", request, step, layer, 0, chosen])
    shape = (len(sources), 1)
    trace = SelectionTrace(
        {"context_length": capacity, "inference_stage": "decode"},
        np.array(sources, dtype=np.int32),
        np.array([history], dtype=np.int32),
        np.array(ids, dtype=np.int32),
        np.zeros(shape, dtype=np.int32),
        np.full(shape, history + 1, dtype=np.int32),
        np.full(shape, radix_scans, dtype=np.int32),
        np.full(shape, refinement, dtype=np.int32),
    )
    return trace, routes, records


class Program:
    def __init__(self, name):
        self.name = name
        self.parameters = {}
        self.tensors = {}
        self.roles = {}
        self.launches = []

    def parameter(self, name, dtype, value):
        self.parameters[name] = (dtype, value)
        return "%" + name

    def tensor(self, name, rows, cols, dtype="bf16", tier="HBM", external=False,
               role="activations", shared=False):
        qualifiers = " external readonly" if external else ""
        definition = (
            f"  prog.tensor @{name} : tensor<{rows}x{cols}x{dtype}>"
            f" storage<{tier}>{qualifiers}"
        )
        if name in self.tensors and (
            not shared or self.tensors[name] != definition or self.roles[name] != role
        ):
            raise ValueError(f"Duplicate or inconsistent tensor: {name}")
        self.tensors[name] = definition
        self.roles[name] = role

    def launch(self, name, op, inputs, outputs, implementation=None, **attrs):
        out = ", ".join([*("%" + tensor for tensor in outputs), f"!{name}_done"])
        ins = ", ".join("@" + tensor for tensor in inputs)
        outs = ", ".join("@" + tensor for tensor in outputs)
        attrs = ", ".join(f"{key}={value}" for key, value in attrs.items())
        implementation = implementation or f"{op}_flow"
        self.launches.append(
            f"    {out} = prog.launch @{name}\n"
            f"        implementation<@{implementation}>\n"
            f"        inputs[{ins}] outputs[{outs}]\n"
            f"        attrs{{{attrs}}}"
        )

    def render(self, output):
        last = self.launches[-1].split(" = ", 1)[0].rsplit("!", 1)[1]
        return "\n".join([
            f"prog.program @{self.name} {{", "  static.let %TARGET = 'sm90'",
            *(f"  static.param %{name} : {dtype}"
              for name, (dtype, _) in self.parameters.items()),
            *self.tensors.values(), "  prog.stream @compute ordered {",
            *self.launches, "  }", f"  prog.return @{output} after[!{last}]", "}", "",
        ])

    def bindings(self):
        return {name: value for name, (_, value) in self.parameters.items()}


@dataclass(frozen=True)
class DecodeInvocation:
    request: int
    step: int
    history: int
    steps: int

    @property
    def prefix(self):
        return f"s{self.step}_r{self.request}_"


class GlmBlock:
    def __init__(self, program, model, layer, attention, positions, tier, layout, sms,
                 invocation=None):
        self.p = program
        self.model = model
        self.a = attention
        self.layer = layer
        self.b = len(positions)
        self.positions = positions
        self.layout = layout
        self.tier = tier
        self.sms = sms
        self.h = model["hidden_size"]
        self.hq = model["num_attention_heads"]
        self.latent = model["kv_lora_rank"]
        self.rope = model["qk_rope_head_dim"]
        self.nope = model["qk_nope_head_dim"]
        self.eps = model["rms_norm_eps"]
        self.invocation = invocation
        self.prefix = invocation.prefix if invocation is not None else ""
        self.stage_start = invocation.history if invocation is not None else positions[0]
        self.staged_rows = invocation.steps if invocation is not None else self.b
        self.history_rows = invocation.history if invocation is not None else attention["CONTEXT"]

    def name(self, label):
        return f"{self.prefix}l{self.layer}_{label}"

    def parameter_name(self, label):
        return f"{self.prefix}L{self.layer}_{label}"

    def state_name(self, label):
        if self.invocation is None:
            return self.name(label)
        return f"r{self.invocation.request}_l{self.layer}_{label}"

    def add(self, label, op, inputs, outputs, **attrs):
        self.p.launch(self.name(label), op, inputs, outputs, NUM_SMS=self.sms, **attrs)

    def temp(self, label, rows, cols, dtype="bf16", role="activations"):
        name = self.name(label)
        self.p.tensor(name, rows, cols, dtype=dtype, role=role)
        return name

    def external(self, label, rows, cols, dtype="bf16", tier="HBM", role="weights"):
        name = self.name(label)
        if self.invocation is not None:
            name = f"l{self.layer}_{label}" if role == "weights" else self.state_name(label)
        self.p.tensor(name, rows, cols, dtype=dtype, tier=tier, external=True, role=role,
                      shared=self.invocation is not None)
        return name

    def gemm(self, label, x, rows, k, n):
        output = self.temp(label, rows, n)
        w = self.external(f"w_{label}", k, n)
        implementation = "small_m_gemm_32_flow" if n % 64 else None
        self.add(label, "small_m_gemm", [x, w], [output], implementation=implementation,
                 M=rows, K=k, N=n)
        return output

    def grouped(self, label, x, rows, k, n, experts, ids, amap, cmap, arows):
        output = self.temp(label, rows, n)
        w = self.external(f"w_{label}", experts*k, n)
        self.add(label, "grouped_gemm", [x, w], [output], M=rows, K=k, N=n,
                 E=experts, IDS=ids, A_MAP=amap, C_MAP=cmap, A_ROWS=arows)
        return output

    def norm(self, label, x, width, layernorm=False):
        output = self.temp(label, self.b, width)
        weights = [self.external(f"w_{label}", 1, width)]
        if layernorm:
            weights.append(self.external(f"b_{label}", 1, width))
        self.add(label, "layernorm" if layernorm else "rmsnorm", [x, *weights],
                 [output], ROWS=self.b, WIDTH=width, EPS=self.eps)
        return output

    def residual(self, label, x, y):
        output = self.temp(label, self.b, self.h)
        self.add(label, "residual_add", [x, y], [output], ROWS=self.b, WIDTH=self.h)
        return output

    def split_rotate(self, label, x, heads, plain, first=False):
        left = self.temp(f"{label}_plain", self.b*heads, plain)
        rope = self.temp(f"{label}_rope", self.b*heads, self.rope)
        self.add(label, "rotary_split", [x, "rope_table"], [left, rope],
                 B=self.b, HEADS=heads, PLAIN=plain, ROTARY=self.rope,
                 CONTEXT=self.a["CONTEXT"], ROTARY_FIRST=int(first),
                 POSITIONS=f"%{self.prefix}POSITIONS")
        return left, rope

    def join(self, label, a, left, b, right, rows):
        output = self.temp(label, rows, left+right)
        self.add(label, "join_rows", [a, b], [output], ROWS=rows, LEFT=left, RIGHT=right)
        return output

    def append(self, label, x, width, size, quant_channels, scale_groups, role):
        staged = self.state_name(label)
        self.p.tensor(staged, self.staged_rows, size//4, "int32", role=role,
                      shared=self.invocation is not None)
        offset = self.invocation.step if self.invocation is not None else 0
        self.add(label, "mla_kv_append", [x], [staged], ROWS=self.b, WIDTH=width,
                 ENTRY_BYTES=size, QUANT_CHANNELS=quant_channels, SCALE_GROUPS=scale_groups,
                 CAPACITY=self.staged_rows, ROW_OFFSET=offset)
        return staged

    def project_mla(self, x):
        q_rank = self.model["q_lora_rank"]
        q_a = self.norm("q_a_norm", self.gemm("q_a", x, self.b, self.h, q_rank), q_rank)
        q_b = self.gemm("q_b", q_a, self.b, q_rank, self.hq*(self.nope+self.rope))
        q_plain, q_rope = self.split_rotate("query_rope", q_b, self.hq, self.nope)
        rows = self.b*self.hq
        absorbed = self.grouped("q_absorb", q_plain, rows, self.nope, self.latent, self.hq,
                                "%HEAD_IDS", "%HEAD_ROWS_MAP", "%HEAD_ROWS_MAP", rows)
        q = self.join("query", absorbed, self.latent, q_rope, self.rope, rows)

        width = self.latent+self.rope
        kv_a = self.gemm("kv_a", x, self.b, self.h, width)
        kv_plain, kv_rope = self.split_rotate("kv_rope", kv_a, 1, self.latent)
        latent = self.norm("kv_a_norm", kv_plain, self.latent)
        kv = self.join("current_kv", latent, self.latent, kv_rope, self.rope, self.b)
        quant, scales = {"bf16": (0, 0), "packed_fp8": (self.latent, self.latent//128),
                         "raw_fp8": (width, 0)}[self.layout]
        staged = self.append("kv_append", kv, width, self.a["ENTRY_BYTES"],
                             quant, scales, "main_kv_append")
        return q_a, q, staged

    def prepare_index_rows(self, label, x, heads, dim):
        plain, rope = self.split_rotate(f"{label}_rope", x, heads, dim-self.rope, first=True)
        rows = self.b*heads
        joined = self.join(f"{label}_joined", rope, self.rope, plain, dim-self.rope, rows)
        output = self.temp(label, rows, dim)
        self.add(label, "hadamard_rows", [joined], [output], ROWS=rows, WIDTH=dim)
        return output

    def indexer(self, x, q_a, cfg):
        heads, dim = cfg["INDEX_HEADS"], cfg["INDEX_DIM"]
        q = self.gemm("index_q_projection", q_a, self.b, self.model["q_lora_rank"], heads*dim)
        q = self.prepare_index_rows("index_q", q, heads, dim)
        key = self.norm("index_k_norm", self.gemm("index_k_projection", x, self.b, self.h, dim),
                        dim, layernorm=True)
        key = self.prepare_index_rows("index_k", key, 1, dim)
        packed = cfg["INDEX_BYTES"] != 2*dim
        staged = self.append("index_k_append", key, dim, cfg["INDEX_BYTES"],
                             dim if packed else 0, dim//128 if packed else 0,
                             "index_key_append")
        weights = self.gemm("index_weights", x, self.b, self.h, heads)
        context = self.a["CONTEXT"]
        history = self.external("index_history", self.history_rows, cfg["INDEX_BYTES"]//4,
                                "int32", self.tier, "index_key_history")
        score = self.temp("index_scores", self.b, context, "fp32")
        indices = self.temp("indices", self.b, self.a["TOPK"], "int32")
        attr = {key: cfg[key] for key in ("INDEX_HEADS", "INDEX_DIM", "INDEX_BYTES", "SCORE_TILE")}
        for key in ("STARTS", "ENDS", "SCANS", "REFINE"):
            attr[key] = self.p.parameter(self.parameter_name(key), "index_list", cfg[key])
        self.add("index_score", "dsa_index_score", [q, history, weights, staged], [score],
                 QUERIES=self.b, CONTEXT=context, STAGE_START=self.stage_start,
                 HISTORY_ROWS=self.history_rows, STAGED_ROWS=self.staged_rows,
                 **{k: v for k, v in attr.items() if k not in ("SCANS", "REFINE")})
        self.add("index_topk", "dsa_topk", [score], [indices], QUERIES=self.b,
                 CONTEXT=context, TOPK=self.a["TOPK"], SCAN_TILE=cfg["SCAN_TILE"],
                 **{k: attr[k] for k in ("STARTS", "ENDS", "SCANS", "REFINE")})
        return indices

    def attend(self, q, staged, indices, static_ids):
        a = self.a
        history = self.external("kv_history", self.history_rows, a["ENTRY_BYTES"]//4,
                                "int32", self.tier, "main_kv_history")
        prows = self.b*self.hq*a["S"]
        partial = self.temp("partial", prows, self.latent, "fp32")
        lse = self.temp("lse", prows, 1, "fp32")
        self.add("sparse_mla", "sparse_mla", [q, history, indices, staged], [partial, lse],
                 STAGE_START=self.stage_start, HISTORY_ROWS=self.history_rows,
                 STAGED_ROWS=self.staged_rows, IDS=static_ids,
                 **{key: value for key, value in a.items() if key not in ("IDS", "NUM_SMS")})
        combined = self.temp("combined", self.b, self.hq*self.latent)
        self.add("combine", "fa3_gqa_combine", [partial, lse], [combined],
                 B=self.b, HQ=self.hq, D=self.latent, S=a["S"])
        flat = self.temp("latent_heads", self.b*self.hq, self.latent)
        self.add("unfold_heads", "extract", [combined], [flat], B=self.b, HEADS=self.hq,
                 D=self.latent, INPUT_WIDTH=self.hq*self.latent, OFFSET=0)
        value = self.model["v_head_dim"]
        rows = self.b*self.hq
        values = self.grouped("value_up", flat, rows, self.latent, value, self.hq,
                              "%HEAD_IDS", "%HEAD_ROWS_MAP", "%HEAD_ROWS_MAP", rows)
        folded = self.temp("value_heads", self.b, self.hq*value)
        self.add("fold_heads", "fold_heads", [values], [folded],
                 B=self.b, HEADS=self.hq, HEAD_WIDTH=value)
        return self.gemm("attention_output", folded, self.b, self.hq*value, self.h)

    def swiglu(self, label, x, rows, width):
        out = self.temp(label, rows, width)
        self.add(label, "swiglu", [x], [out], ROWS=rows, WIDTH=width)
        return out

    def dense_ffn(self, label, x, width):
        gate = self.gemm(f"{label}_gate_up", x, self.b, self.h, 2*width)
        active = self.swiglu(f"{label}_swiglu", gate, self.b, width)
        return self.gemm(f"{label}_down", active, self.b, width, self.h)

    def moe(self, x, assignments):
        experts = self.model["n_routed_experts"]
        topk = self.model["num_experts_per_tok"]
        width = self.model["moe_intermediate_size"]
        rows = self.b*topk
        labels = assignments.ravel().tolist()
        ids = self.p.parameter(self.parameter_name("ROUTE_IDS"), "index_list", labels)
        logits = self.gemm("router_logits", x, self.b, self.h, experts)
        correct = self.external("router_correction", 1, experts, "fp32")
        selected = self.temp("expert_ids", self.b, topk, "int32")
        probabilities = self.temp("expert_probs", self.b, topk)
        self.add("router", "glm_router_topk", [logits, correct], [selected, probabilities],
                 B=self.b, E=experts, TK=topk, ROUTED_SCALE=self.model["routed_scaling_factor"])
        if self.b == 1:
            act = x
            amap = "%TOKEN_MAP"
            reduce_op = "weighted_direct"
            reduce_inputs = [probabilities]
            cmap = "%ROUTE_SLOTS"
            arows = self.b
        else:
            counts = self.temp("expert_counts", 1, experts, "int32")
            offsets = self.temp("expert_offsets", 1, experts+1, "int32")
            self.add("expert_histogram", "expert_histogram", [selected], [counts, offsets],
                     B=self.b, E=experts, TK=topk)
            act = self.temp("sorted_inputs", rows, self.h)
            expert_slots = self.temp("expert_slots", rows, 3, "int32")
            sorted_probs = self.temp("sorted_probs", rows, 1)
            self.add("expert_gather", "expert_gather", [x, selected, probabilities, offsets],
                     [act, expert_slots, sorted_probs], B=self.b, H=self.h,
                     E=experts, TK=topk, IDS=ids)
            order = sorted(range(rows), key=labels.__getitem__)
            inverse = [0]*rows
            for r, slot in enumerate(order):
                inverse[slot] = r
            amap = cmap = self.p.parameter(self.parameter_name("SORT_MAP"), "index_list", inverse)
            reduce_op = "weighted_grouped"
            reduce_inputs = [probabilities, expert_slots]
            arows = rows
        gate = self.grouped("experts_gate_up", act, rows, self.h, 2*width, experts,
                            ids, amap, cmap, arows)
        active = self.swiglu("experts_swiglu", gate, rows, width)
        out = self.grouped("experts_down", active, rows, width, self.h, experts,
                           ids, cmap, cmap, rows)
        weighted = self.temp("weighted", self.b, self.h)
        self.add("expert_combine", reduce_op, [out, *reduce_inputs], [weighted],
                 B=self.b, H=self.h, TK=topk, IDS=ids)
        shared = self.dense_ffn("shared", x, width*self.model["n_shared_experts"])
        return self.residual("ffn_combined", weighted, shared)


def read_routes(path, model, layers, first_row, queries):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        indices = data["layers"].tolist()
        expert_ids, probabilities = data["expert_ids"], data["expert_probs"]
    if (meta["model"] != model["model"] or not meta["synthetic"]
        or len(indices) != len(set(indices)) or expert_ids.ndim != 3
        or expert_ids.shape != probabilities.shape or expert_ids.shape[0] != len(indices)
        or expert_ids.shape[-1] != model["num_experts_per_tok"]
        or first_row+queries > expert_ids.shape[1]):
        raise ValueError("MoE trace does not cover the requested GLM window")
    result = {}
    for layer in layers:
        if layer < model["first_k_dense_replace"]:
            continue
        if layer not in indices:
            raise ValueError(f"Missing MoE trace for layer {layer}")
        pos = indices.index(layer)
        rows = slice(first_row, first_row+queries)
        ids, probs = expert_ids[pos, rows], probabilities[pos, rows]
        if (not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0)
            or np.any(ids >= model["n_routed_experts"])
            or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)
            or np.any(probs < 0) or not np.allclose(probs.sum(axis=-1), 1)):
            raise ValueError(f"Invalid MoE trace for layer {layer}")
        result[layer] = ids
    return result, meta


def checkpoint_layers(model, layers):
    return {
        layer: DecoderLayer(
            layer, source_layer(model, layer),
            DENSE_FFN if layer < model["first_k_dense_replace"] else MOE_FFN,
            ATTENTION_SPLITS,
        )
        for layer in layers
    }


def assemble(model, trace, routes, layers, row, queries, layout, index_layout, tier, sms,
             *, layer_plan=None):
    if layer_plan is None:
        if not layers or layers != list(range(layers[0], layers[-1]+1)):
            raise ValueError("Select a contiguous layer interval")
        layer_plan = checkpoint_layers(model, layers)
    first = next(iter(layer_plan.values()))
    if first.index_source != first.number:
        raise ValueError("Start at a layer that computes its index")
    _, window = trace.selection(model, first.number, row, queries, index_source=first.number)
    positions = trace.positions[window].tolist()
    if positions != list(range(positions[0], positions[0]+queries)):
        raise ValueError("KV staging requires consecutive query positions")
    phase = trace.metadata["inference_stage"]
    program = decoder_program(
        model, "glm5_decode" if phase == "decode" else "glm5_prefill_window",
        queries, trace.metadata["context_length"],
    )
    output = append_invocation(
        program, model, trace, routes, layer_plan, row, positions, layout, index_layout,
        tier, sms,
    )
    return program, output


def decoder_program(model, name, queries, context):
    program = Program(name)
    hq, topk = (model[key] for key in ("num_attention_heads", "num_experts_per_tok"))
    program.parameter("HEAD_IDS", "index_list", list(range(hq))*queries)
    program.parameter("HEAD_ROWS_MAP", "index_list", list(range(queries*hq)))
    program.parameter("ROUTE_SLOTS", "index_list", list(range(queries*topk)))
    program.parameter("TOKEN_MAP", "index_list", [i//topk for i in range(queries*topk)])
    program.tensor("rope_table", context, model["qk_rope_head_dim"], external=True)
    return program


def append_invocation(program, model, trace, routes, layer_plan, row, positions, layout,
                      index_layout, tier, sms, invocation=None):
    prefix = invocation.prefix if invocation is not None else ""
    queries = len(positions)
    h = model["hidden_size"]
    program.parameter(f"{prefix}POSITIONS", "index_list", positions)
    x = f"{prefix}hidden_input"
    program.tensor(x, queries, h, external=True)
    selections = {}
    for layer, spec in layer_plan.items():
        attn = parameters(model, trace, layer, row, queries, layout, spec.splits, 32, 2, sms,
                          index_source=spec.index_source)
        block = GlmBlock(program, model, layer, attn, positions, tier, layout, sms, invocation)
        attention_in = block.norm("input_norm", x, h)
        q_a, q, staged = block.project_mla(attention_in)
        if spec.index_source == layer:
            idx = indexer_parameters(model, trace, layer, row, queries, index_layout, 256, 1024,
                                     index_source=layer)
            indices = block.indexer(attention_in, q_a, idx)
            static_ids = program.parameter(block.parameter_name("SELECTION"), "index_list", attn["IDS"])
            selections[layer] = indices, static_ids
        indices, static_ids = selections[spec.index_source]
        y = block.residual("attention_residual", x, block.attend(q, staged, indices, static_ids))
        if spec.ffn is None:
            x = y
            continue
        ffn_in = block.norm("post_norm", y, h)
        ffn = (block.dense_ffn("dense", ffn_in, spec.intermediate_size or model["intermediate_size"])
               if spec.ffn == DENSE_FFN else block.moe(ffn_in, routes[layer]))
        x = block.residual("output", y, ffn)
    return x


def assemble_decode(model, layer_plan, layout, index_layout, sms, *, history, requests,
                    steps, attention_seed, router_seed, radix_scans, refinement,
                    layer_overlap=None):
    layers = list(layer_plan)
    if not layers or layer_plan[layers[0]].index_source != layers[0]:
        raise ValueError("Start at a layer that computes its index")
    context = history + steps
    program = decoder_program(model, "glm5_decode", 1, context)
    records = []
    read_contexts = {}
    for step in range(steps):
        for request in range(requests):
            invocation = DecodeInvocation(request, step, history, steps)
            position = history + step
            trace, routes, selected = synthetic_decode_inputs(
                model, layers, position, attention_seed, router_seed, radix_scans,
                refinement, layer_overlap=layer_overlap, layer_plan=layer_plan,
                request=request, step=step, capacity=context,
            )
            records.extend(selected)
            output = append_invocation(
                program, model, trace, routes, layer_plan, 0, [position], layout,
                index_layout, "HBM", sms, invocation,
            )
            for layer in layers:
                read_contexts[f"{invocation.prefix}l{layer}_sparse_mla"] = (
                    step, len(read_contexts),
                )
    return program, output, selection_digest(records), read_contexts



def build(model, trace, routes, layers, row, queries, layout, index_layout, tier, sms):
    program, output = assemble(
        model, trace, routes, layers, row, queries, layout, index_layout, tier, sms
    )
    return program.render(output), program.bindings()
