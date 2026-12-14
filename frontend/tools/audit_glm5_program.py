"""Verify generated GLM launch order, token addresses, traffic and modeled compute."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from math import prod
from pathlib import Path

import numpy as np

from compile.expand_native import NativeExpander
from compile.static import EMPTY, Resolver, bound_resolver
from workload.glm5_trace import MODEL_PATH, load_model, load_trace, sha256, source_layer
from parser import ast as A
from run_qwen_simulations import plan_program


def ceildiv(a, b):
    return (a + b - 1) // b


def access_bytes(op):
    return (
        op.tile[2]
        * op.tile[3]
        * ({A.DataType.BF16: 2, A.DataType.FP32: 4, A.DataType.INT32: 4}[op.dtype])
    )


def audit(workload, trace_path, model_path):
    model = load_model(model_path)
    trace = load_trace(trace_path, model)
    manifest = json.loads((workload / "workload.json").read_text())
    params_path = workload / "params.json"
    layers = manifest["layers"]
    source = workload / (
        "one_block.progir" if len(layers) == 1 else "indexshare_block.progir"
    )
    for path, key in (
        (source, "program_sha256"),
        (params_path, "params_sha256"),
        (trace_path, "trace_sha256"),
        (model_path, "model_sha256"),
    ):
        if sha256(path) != manifest[key]:
            raise ValueError(f"Workload hash mismatch for {path.name}")
    params = json.loads(params_path.read_text())
    lib = MODEL_PATH.parents[2] / "lib"
    program, regions, arch, _, tensors, _ = plan_program(source, lib, params)
    root = bound_resolver(arch.static, Resolver(EMPTY, {})).materialize_constants()
    named = {t.name: t for t in tensors}
    by_id = {t.id: t.name for t in tensors}
    launches = {invocation.id: invocation for invocation in program.launches}
    layers_full = [layer for layer in layers if source_layer(model, layer) == layer]
    score_layers = [r.symbol for r in regions if r.origin == "dsa_index_score"]
    topk_layers = [r.symbol for r in regions if r.origin == "dsa_topk"]
    order = [r.symbol for r in regions]
    if (
        score_layers != [f"l{layer}_index_score" for layer in layers_full]
        or topk_layers != [f"l{layer}_index_topk" for layer in layers_full]
        or len(order) != len(set(order))
        or any(r.after != (order[i - 1],) for i, r in enumerate(regions) if i)
    ):
        raise ValueError("Unexpected full indexer placement or launch order")
    positions = params["POSITIONS"]
    queries = len(positions)
    row = trace.positions.tolist().index(positions[0])
    expected = {}
    for layer in layers:
        anchor = source_layer(model, layer)
        grouped = launches[f"l{layer}_sparse_mla"]
        if grouped.inputs[1:] != (
            f"l{layer}_kv_history",
            f"l{anchor}_indices",
            f"l{layer}_kv_append",
        ):
            raise ValueError(f"Unexpected IndexShare or KV bindings in layer {layer}")
        if order.index(f"l{anchor}_index_topk") >= order.index(grouped.id):
            raise ValueError(f"Layer {layer} read selection before it was produced")
        source_idx, window = trace.selection(model, layer, row, queries)
        ids = trace.indices[source_idx, window]
        if params[f"L{anchor}_SELECTION"] != ids.ravel().tolist():
            raise ValueError(f"Selection mismatch at layer {layer}")
        if layer >= model["first_k_dense_replace"]:
            routes = np.asarray(params[f"L{layer}_ROUTE_IDS"]).reshape(queries, -1)
            if (
                routes.shape[1] != model["num_experts_per_tok"]
                or np.any(np.diff(np.sort(routes, axis=-1), axis=-1) == 0)
                or np.any(routes < 0)
                or np.any(routes >= model["n_routed_experts"])
            ):
                raise ValueError(f"Invalid expert assignments in layer {layer}")
        expected[layer] = (
            ids,
            trace.starts[source_idx, window],
            trace.ends[source_idx, window],
            trace.radix_scans[source_idx, window],
        )

    audit_regions = {"sparse_mla", "dsa_index_score", "dsa_topk", "mla_kv_append"}
    report = {}
    logical_gemm_flops = 0
    for region in regions:
        args = {arg.id: root.value(arg.expression) for arg in region.static.arguments}
        if region.origin in ("small_m_gemm", "grouped_gemm"):
            a, weight = (named[name] for name in launches[region.symbol].inputs)
            (out,) = (named[name] for name in launches[region.symbol].outputs)
            m, k, n = (args[key] for key in ("M", "K", "N"))
            if (
                a.shape[-1] != k
                or weight.shape != (k * args.get("E", 1), n)
                or out.shape != (m, n)
            ):
                raise ValueError(
                    f"Incorrect GEMM tensor dimensions for {region.symbol}"
                )
            logical_gemm_flops += 2 * m * k * n
        if region.origin not in audit_regions:
            continue
        layer = int(region.symbol.split("_", 1)[0][1:])
        ids, starts, ends, scans = expected[layer]
        expander = NativeExpander(
            region,
            Resolver(
                replace(region.static, parameters=(), constraints=()),
                {**root.values, **args},
            ).materialize_constants(),
            named,
        )
        reads = defaultdict(list)
        writes = defaultdict(list)
        flops = 0

        def visit(op):
            nonlocal flops
            if op.opcode == A.NativeOpcode.MATRIX.value:
                flops += 2 * op.tile[-2] * op.tile[-1] * 16
            if op.opcode == A.NativeOpcode.TMA_LOAD.value:
                reads[by_id[op.tensor]].append(op)
            elif op.opcode == A.NativeOpcode.TMA_STORE.value:
                writes[by_id[op.tensor]].append(op)

        expander.expand_to(lambda _: None, visit)
        if region.origin == "sparse_mla":
            observed = defaultdict(list)
            for op in reads[f"l{layer}_kv_history"]:
                observed[op.cta // args["S"]].append(op.tile[0])
            for op in reads[f"l{layer}_kv_append"]:
                observed[op.cta // args["S"]].append(op.tile[0] + positions[0])
            for query in range(queries):
                if sorted(observed[query]) != ids[query].tolist():
                    raise ValueError(
                        f"Wrong sparse KV row addresses at layer {layer}, query {query}"
                    )
            hbm = sum(map(access_bytes, reads[f"l{layer}_kv_append"]))
            history = sum(map(access_bytes, reads[f"l{layer}_kv_history"]))
            if history + hbm != ids.size * args["ENTRY_BYTES"]:
                raise ValueError(f"Sparse KV byte mismatch at layer {layer}")
            tiles = ids.size // args["TILE"]
            width = args["KV_RANK"] + args["ROPE"]
            heads = args["HQ"]
            logical = 2 * ids.size * heads * (width + args["KV_RANK"])
            padded = (
                2
                * tiles
                * ceildiv(heads, 64)
                * 64
                * (
                    ceildiv(width, 16) * 16 * ceildiv(args["TILE"], 64) * 64
                    + ceildiv(args["TILE"], 16) * 16 * ceildiv(args["KV_RANK"], 64) * 64
                )
            )
            details = {"history_kv_bytes": history, "staged_kv_bytes": hbm}
        elif region.origin == "dsa_index_score":
            scores = {op.cta: op.tile[0] for op in writes[f"l{layer}_index_scores"]}
            intervals = defaultdict(list)
            padded = 0
            for label, shift in (
                ("index_history", 0),
                ("index_k_append", positions[0]),
            ):
                for op in reads[f"l{layer}_{label}"]:
                    row_at = op.tile[0] + shift
                    intervals[scores[op.cta]].append((row_at, row_at + op.tile[2]))
                    if op.tile[3] * 4 != args["INDEX_BYTES"]:
                        raise ValueError("Wrong index key entry width")
            for query in range(queries):
                cursor = starts[query]
                for begin, end in sorted(intervals[query]):
                    if begin != cursor:
                        raise ValueError("Gap or overlap in index-key reads")
                    cursor = end
                if cursor != ends[query]:
                    raise ValueError(
                        "Index key reads exceed or truncate the causal interval"
                    )
            dim, heads = args["INDEX_DIM"], args["INDEX_HEADS"]
            scores_written = writes[f"l{layer}_index_scores"]
            for op in scores_written:
                padded += int(
                    2
                    * ceildiv(heads, 64)
                    * 64
                    * ceildiv(op.tile[3], 64)
                    * 64
                    * ceildiv(dim, 16)
                    * 16
                )
            logical = int(2 * np.sum(ends - starts) * heads * dim)
            details = {
                "valid_index_keys": int(np.sum(ends - starts)),
                "index_key_bytes": int(np.sum(ends - starts) * args["INDEX_BYTES"]),
            }
        elif region.origin == "dsa_topk":
            observed = sum(map(access_bytes, reads[f"l{layer}_index_scores"]))
            expected_bytes = int(np.sum((ends - starts) * scans) * 4)
            output_bytes = sum(map(access_bytes, writes[f"l{layer}_indices"]))
            if observed != expected_bytes or output_bytes != ids.size * 4:
                raise ValueError("Radix score or output byte mismatch")
            padded = logical = 0
            details = {"score_reads_bytes": observed, "indices_bytes": output_bytes}
        else:
            written = sum(map(access_bytes, writes[region.symbol]))
            if written != queries * args["ENTRY_BYTES"]:
                raise ValueError(f"Incorrect staging write size for {region.symbol}")
            padded = logical = 0
            details = {"staged_bytes": written}
        if flops != padded:
            raise ValueError(
                f"Matrix instruction FLOPs differ from tiling model in {region.symbol}"
            )
        report[region.symbol] = {
            **details,
            "logical_matmul_flops": logical,
            "issued_matmul_flops": padded,
        }

    footprint = Counter()
    for tensor in tensors:
        footprint[tensor.tier.value] += prod(tensor.shape) * (
            2 if tensor.dtype == A.DataType.BF16 else 4
        )
    return {
        "layers": layers,
        "queries": queries,
        "launches": len(order),
        "logical_projection_and_ffn_flops": logical_gemm_flops,
        "tensor_bytes_by_tier": footprint,
        "kernels": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    print(json.dumps(audit(args.workload, args.trace, args.model), indent=2))


if __name__ == "__main__":
    main()
