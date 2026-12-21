"""Generate one ordered GLM-5.2 prefill-window workload for the persistent runner."""

import json
import math
from dataclasses import dataclass

import numpy as np

from .decode_inputs import decode_inputs
from .decoder_block import DecoderBlock
from .glm5_bind import indexer_parameters, parameters
from .glm5_trace import source_layer
from .layers import DENSE_FFN, DSA_SGLANG, MOE_FFN, DecoderLayer
from .placement import aligned_rows
from .program import Program
from .selection import SelectionHistory

ATTENTION_SPLITS = 8


@dataclass(frozen=True)
class DecodeStep:
    step: int
    history: int
    steps: int
    index_key_alignment: int = 1
    histories: tuple[int, ...] = ()

    @property
    def prefix(self):
        return f"s{self.step}_"


class MlaBlock(DecoderBlock):
    def __init__(
        self,
        program,
        model,
        layer,
        attention,
        positions,
        tier,
        layout,
        sms,
        invocation=None,
    ):
        super().__init__(
            program, model, layer, len(positions), sms,
            prefix=invocation.prefix if invocation is not None else "",
            persistent=invocation is not None,
        )
        self.a = attention
        self.layout = layout
        self.tier = tier
        self.hq = model["num_attention_heads"]
        self.latent = model["kv_lora_rank"]
        self.rope = model["qk_rope_head_dim"]
        self.nope = model["qk_nope_head_dim"]
        self.invocation = invocation
        self.positions = positions
        self.stage_start = (
            invocation.history if invocation is not None else positions[0]
        )
        self.stage_starts = invocation.histories if invocation and invocation.histories else [self.stage_start] * self.b
        self.requests = self.b if invocation is not None else 1
        self.staged_rows = (
            self.b * invocation.steps if invocation is not None else self.b
        )
        self.history_rows = (
            self.b * invocation.history
            if invocation is not None
            else attention["CONTEXT"]
        )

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
        self.p.tensor(
            staged,
            self.staged_rows,
            size // 4,
            "int32",
            role=role,
            shared=self.invocation is not None,
        )
        offset = self.invocation.step if self.invocation is not None else 0
        self.add(
            label,
            "mla_kv_append",
            [x],
            [staged],
            ROWS=self.b,
            WIDTH=width,
            ENTRY_BYTES=size,
            QUANT_CHANNELS=quant_channels,
            SCALE_GROUPS=scale_groups,
            CAPACITY=self.staged_rows,
            ROW_OFFSET=offset,
            ROW_STRIDE=self.invocation.steps if self.invocation else 1,
        )
        return staged

    def project_mla(self, x):
        q_rank = self.model["q_lora_rank"]
        q_width = self.hq * (self.nope + self.rope)
        if q_rank is None:
            q_a = None
            q_b = self.gemm("query_projection", x, self.b, self.h, q_width)
        else:
            q_a = self.norm("q_a_norm", self.gemm("q_a", x, self.b, self.h, q_rank), q_rank)
            q_b = self.gemm("q_b", q_a, self.b, q_rank, q_width)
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
        q = self.gemm(
            "index_q_projection", q_a, self.b, self.model["q_lora_rank"], heads * dim
        )
        q = self.prepare_index_rows("index_q", q, heads, dim)
        key = self.norm(
            "index_k_norm",
            self.gemm("index_k_projection", x, self.b, self.h, dim),
            dim,
            layernorm=True,
        )
        key = self.prepare_index_rows("index_k", key, 1, dim)
        packed = cfg["INDEX_BYTES"] != 2 * dim
        staged = self.append(
            "index_k_append",
            key,
            dim,
            cfg["INDEX_BYTES"],
            dim if packed else 0,
            dim // 128 if packed else 0,
            "index_key_append",
        )
        weights = self.gemm("index_weights", x, self.b, self.h, heads)
        context = self.a["CONTEXT"]
        history_rows = self.history_rows
        if self.invocation is not None:
            history_rows = self.b * aligned_rows(
                self.invocation.history, cfg["INDEX_BYTES"], self.invocation.index_key_alignment,
            )
        history = self.external(
            "index_history",
            history_rows,
            cfg["INDEX_BYTES"] // 4,
            "int32",
            self.tier,
            "index_key_history",
        )
        score = self.temp("index_scores", self.b, context, "fp32")
        indices = self.temp("indices", self.b, self.a["TOPK"], "int32")
        attr = {
            key: cfg[key]
            for key in ("INDEX_HEADS", "INDEX_DIM", "INDEX_BYTES", "SCORE_TILE")
        }
        for key in ("STARTS", "ENDS", "SCANS", "REFINE"):
            attr[key] = self.p.parameter(
                self.parameter_name(key), "index_list", cfg[key]
            )
        self.add(
            "index_score",
            "dsa_index_score",
            [q, history, weights, staged],
            [score],
            QUERIES=self.b,
            CONTEXT=context,
            STAGE_STARTS=self.p.parameter(self.parameter_name("INDEX_STAGE_STARTS"),
                                          "index_list", list(self.stage_starts)),
            HISTORY_ROWS=history_rows,
            STAGED_ROWS=self.staged_rows,
            REQUESTS=self.requests,
            **{k: v for k, v in attr.items() if k not in ("SCANS", "REFINE")},
        )
        self.add(
            "index_topk",
            "dsa_topk",
            [score],
            [indices],
            QUERIES=self.b,
            CONTEXT=context,
            TOPK=self.a["TOPK"],
            SCAN_TILE=cfg["SCAN_TILE"],
            **{k: attr[k] for k in ("STARTS", "ENDS", "SCANS", "REFINE")},
        )
        return indices

    def sglang_attention(self, q, history, staged, indices, static_ids, spec):
        if self.layout != "bf16":
            raise ValueError("SGLang Hopper DSA profile requires BF16 KV")
        a = self.a
        prefill = self.invocation is None and a["PHASE"] != "decode"
        lengths = [min(a["TOPK"], p + 1) for p in self.positions]
        tiles = [(length + spec.tile - 1) // spec.tile for length in lengths]
        if min(tiles) < 1:
            raise ValueError("DSA query must have at least one visible key")
        head_tile = min(spec.head_tile, self.hq)
        head_tiles = (self.hq + head_tile - 1) // head_tile
        cap = spec.splits or 1
        if not prefill and spec.splits == 0 and max(tiles) > 4 and 5 * head_tiles < 4 * self.sms:
            limit = min(128, self.sms, max(tiles))
            waves = [head_tiles * n / self.sms for n in range(1, limit + 1)]
            efficiencies = [work / math.ceil(work) for work in waves]
            cap = next(i for i, value in enumerate(efficiencies, 1)
                       if value >= 0.85 * max(efficiencies))
        blocks_per_sm = max(1, (11 * sum(tiles) * head_tiles + 10 * self.sms - 1) // (10 * self.sms))
        splits = [1] * self.b if prefill or self.b > 992 else [
            min(cap, (count + blocks_per_sm - 1) // blocks_per_sm) for count in tiles
        ]
        order = list(range(self.b))
        if not prefill and spec.runtime_tiles:
            order.sort(key=lambda query: -((tiles[query] + splits[query] - 1) // splits[query]))
        max_splits = max(splits)
        split_counts = self.p.parameter(self.parameter_name("SPLITS"), "index_list", splits)
        combined = self.temp("combined", self.b, self.hq * self.latent)
        inputs = [q, history, staged, indices]
        outputs = [combined]
        if not prefill:
            lengths_tensor = self.external("fa3_lengths", self.b, 1, "int32", role="attention_metadata")
            metadata = self.temp("fa3_schedule", self.b, 4, "int32", role="attention_metadata")
            self.add("fa3_prepare_scheduler", "fa3_prepare_scheduler",
                     [lengths_tensor], [metadata], B=self.b)
            inputs.append(metadata)
        if max_splits > 1:
            prows = self.b * self.hq * max_splits
            partial = self.temp("partial", prows, self.latent, "fp32")
            lse = self.temp("lse", prows, 1, "fp32")
            outputs = [partial, lse, combined]
        attr = {
            name: self.p.parameter(self.parameter_name(name), "index_list", values)
            for name, values in (
                ("CONTEXTS", [length - 1 for length in lengths]),
                ("QUERY_ORDER", order),
                ("HISTORY_BASES", [i % self.requests * (self.history_rows // self.requests) for i in range(self.b)]),
                ("STAGE_BASES", [i % self.requests * (self.staged_rows // self.requests) for i in range(self.b)]),
                ("STAGE_STARTS", list(self.stage_starts)),
            )
        }
        self.add(
            "sparse_mla", "fa3_decode", inputs, outputs,
            B=self.b, HQ=self.hq, HKV=1, D=self.latent, R=head_tile,
            S=max_splits, SPLITS=split_counts, TILE=spec.tile, STAGES=spec.stages,
            TOPK=a["TOPK"], IDS=static_ids, ROPE=self.rope,
            HISTORY_ROWS=self.history_rows, STAGED_ROWS=self.staged_rows,
            WORDS=a["ENTRY_BYTES"] // 4,
            RUNTIME_TILES=int(spec.runtime_tiles and not prefill),
            **attr,
        )
        self.p.attention_work_items[self.name("sparse_mla")] = [
            query for query in order
            for _ in range(head_tiles * splits[query])
        ]
        if max_splits > 1:
            valid_counts = [
                (count + per_split - 1) // per_split
                for count, split in zip(tiles, splits)
                for per_split in [(count + split - 1) // split]
            ]
            valid = self.p.parameter(self.parameter_name("VALID_SPLITS"), "index_list", valid_counts)
            self.add("combine", "attention_split_kv_reduce", [partial, lse], [combined],
                     B=self.b, HQ=self.hq, D=self.latent, S=max_splits, SPLITS=split_counts, VALID_SPLITS=valid)
        return combined

    def attend(self, q, staged, indices, static_ids, *, dense=False, spec=None):
        a = self.a
        history = self.external(
            "kv_history",
            self.history_rows,
            a["ENTRY_BYTES"] // 4,
            "int32",
            self.tier,
            "main_kv_history",
        )
        if spec is not None and spec.attention == DSA_SGLANG and not dense:
            combined = self.sglang_attention(q, history, staged, indices, static_ids, spec)
        else:
            prows = self.b * self.hq * a["S"]
            partial = self.temp("partial", prows, self.latent, "fp32")
            lse = self.temp("lse", prows, 1, "fp32")
            self.add(
                "dense_mla" if dense else "sparse_mla",
                "sparse_mla",
                [q, history, indices, staged],
                [partial, lse],
                STAGE_START=self.stage_start,
                HISTORY_ROWS=self.history_rows,
                STAGED_ROWS=self.staged_rows,
                REQUESTS=self.requests,
                IDS=static_ids,
                DENSE=int(dense),
                **{key: value for key, value in a.items() if key not in ("IDS", "NUM_SMS", "PHASE")},
            )
            combined = self.temp("combined", self.b, self.hq * self.latent)
            self.add(
                "combine",
                "attention_split_kv_reduce",
                [partial, lse],
                [combined],
                B=self.b,
                HQ=self.hq,
                D=self.latent,
                S=a["S"],
            )
        flat = self.temp("latent_heads", self.b * self.hq, self.latent)
        self.add(
            "unfold_heads",
            "extract",
            [combined],
            [flat],
            B=self.b,
            HEADS=self.hq,
            D=self.latent,
            INPUT_WIDTH=self.hq * self.latent,
            OFFSET=0,
        )
        value = self.model["v_head_dim"]
        rows = self.b * self.hq
        values = self.grouped(
            "value_up",
            flat,
            rows,
            self.latent,
            value,
            self.hq,
            "%HEAD_IDS",
            "%HEAD_ROWS_MAP",
            "%HEAD_ROWS_MAP",
            rows,
        )
        folded = self.temp("value_heads", self.b, self.hq * value)
        self.add(
            "fold_heads",
            "fold_heads",
            [values],
            [folded],
            B=self.b,
            HEADS=self.hq,
            HEAD_WIDTH=value,
        )
        return self.gemm("attention_output", folded, self.b, self.hq * value, self.h)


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


def checkpoint_layers(model, layers, splits=ATTENTION_SPLITS):
    return {
        layer: DecoderLayer(
            layer, source_layer(model, layer),
            DENSE_FFN if layer < model["first_k_dense_replace"] else MOE_FFN,
            splits,
        )
        for layer in layers
    }


def assemble(model, trace, routes, layers, row, queries, layout, index_layout, tier, sms,
             *, layer_plan=None, gemm_schedules=None):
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
        queries, trace.metadata["context_length"], gemm_schedules,
    )
    output = append_invocation(
        program, model, trace, routes, layer_plan, row, positions, layout, index_layout,
        tier, sms,
    )
    return program, output


def decoder_program(model, name, queries, context, gemm_schedules=None):
    program = Program(name, gemm_schedules)
    hq = model["num_attention_heads"]
    program.parameter("HEAD_IDS", "index_list", list(range(hq))*queries)
    program.parameter("HEAD_ROWS_MAP", "index_list", list(range(queries*hq)))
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
        attn = parameters(model, trace, layer, row, queries, layout, spec.splits, spec.tile,
                          spec.stages, sms, index_source=spec.index_source,
                          variable=spec.attention == DSA_SGLANG)
        attn["PHASE"] = trace.metadata["inference_stage"]
        block = MlaBlock(program, model, layer, attn, positions, tier, layout, sms, invocation)
        attention_in = block.norm("input_norm", x, h)
        q_a, q, staged = block.project_mla(attention_in)
        if spec.index_source == layer:
            idx = indexer_parameters(model, trace, layer, row, queries, index_layout,
                                     spec.score_tile, spec.scan_tile, index_source=layer)
            indices = block.indexer(attention_in, q_a, idx)
            static_ids = program.parameter(block.parameter_name("SELECTION"), "index_list", attn["IDS"])
            selections[layer] = indices, static_ids
        indices, static_ids = selections[spec.index_source]
        y = block.residual("attention_residual", x, block.attend(q, staged, indices, static_ids, spec=spec))
        if spec.ffn is None:
            x = y
            continue
        ffn_in = block.norm("post_norm", y, h)
        ffn = (block.dense_ffn("dense", ffn_in, spec.intermediate_size or model["intermediate_size"])
               if spec.ffn == DENSE_FFN else block.moe(ffn_in, routes[layer]))
        x = block.residual("output", y, ffn)
    return x


def assemble_decode(
    model,
    layer_plan,
    layout,
    index_layout,
    sms,
    *,
    history,
    requests,
    steps,
    providers,
    radix_scans,
    refinement,
    index_key_alignment=1,
    gemm_schedules=None,
):
    layers = list(layer_plan)
    if not layers or layer_plan[layers[0]].index_source != layers[0]:
        raise ValueError("Start at a layer that computes its index")
    histories = (history,) * requests if isinstance(history, int) else tuple(history)
    if len(histories) != requests or any(type(n) is not int or n < 1 for n in histories):
        raise ValueError("one positive initial context length is required per request")
    if any(spec.attention != DSA_SGLANG for spec in layer_plan.values()) and (
        len(set(histories)) != 1 or min(histories) + 1 < model["index_topk"]
    ):
        raise ValueError("variable and short contexts require the SGLang DSA path")
    history = max(histories)
    context = history + steps
    program = decoder_program(model, "glm5_decode", requests, context, gemm_schedules)
    selections = SelectionHistory(providers)
    read_contexts = {}
    for step in range(steps):
        invocation = DecodeStep(step, history, steps, index_key_alignment, histories)
        positions = [size + step for size in histories]
        trace, routes = decode_inputs(
            model, layer_plan, positions, context, requests, step, selections,
            radix_scans[step] if isinstance(radix_scans, list) else radix_scans,
            refinement[step] if isinstance(refinement, list) else refinement,
        )
        output = append_invocation(
            program,
            model,
            trace,
            routes,
            layer_plan,
            0,
            positions,
            layout,
            index_layout,
            "HBM",
            sms,
            invocation,
        )
        for layer in layers:
            read_contexts[f"{invocation.prefix}l{layer}_sparse_mla"] = (
                step,
                len(read_contexts),
            )
    return program, output, selections.records, read_contexts



def build(model, trace, routes, layers, row, queries, layout, index_layout, tier, sms):
    program, output = assemble(
        model, trace, routes, layers, row, queries, layout, index_layout, tier, sms
    )
    return program.render(output), program.bindings()
