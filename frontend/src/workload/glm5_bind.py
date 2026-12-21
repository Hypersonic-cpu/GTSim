"""Bind a window of the GLM selection trace for the Sparse MLA microbenchmark."""

from .glm5_trace import kv_entry_bytes


def parameters(model, trace, layer, first_row, queries, layout, splits, tile, stages, sms,
               *, index_source=None, variable=False):
    if not variable and (min(splits, tile, stages, sms) < 1 or tile % 16 or model["index_topk"] % (splits * tile)):
        raise ValueError("Top-K must be divisible by splits × tile, with tiles divisible by 16")
    source, rows = trace.selection(model, layer, first_row, queries, index_source=index_source)
    return {
        "QUERIES": queries,
        "CONTEXT": trace.metadata["context_length"],
        "HQ": model["num_attention_heads"],
        "KV_RANK": model["kv_lora_rank"],
        "ROPE": model["qk_rope_head_dim"],
        "QK_SCALE_DIM": model["qk_nope_head_dim"] + model["qk_rope_head_dim"],
        "ENTRY_BYTES": kv_entry_bytes(model, layout),
        "TOPK": model["index_topk"],
        "IDS": trace.indices[source, rows].ravel().tolist(),
        "S": splits, "TILE": tile, "STAGES": stages, "NUM_SMS": sms,
    }


def indexer_parameters(model, trace, layer, first_row, queries, layout, score_tile, scan_tile,
                       *, index_source=None):
    if trace.radix_scans is None:
        raise ValueError("Regenerate the selection archive with the radix timing footprint")
    source, rows = trace.selection(model, layer, first_row, queries, index_source=index_source)
    dim = model["index_head_dim"]
    if layout == "bf16":
        key_bytes = 2 * dim
    elif layout == "fp8":
        if dim % 128:
            raise ValueError("FP8 keys require complete 128-element scale groups")
        key_bytes = dim + 4 * (dim // 128)
    else:
        raise ValueError(f"unsupported index key layout: {layout}")
    return {
        "INDEX_HEADS": model["index_n_heads"], "INDEX_DIM": dim, "INDEX_BYTES": key_bytes,
        "SCORE_TILE": score_tile, "SCAN_TILE": scan_tile,
        "STARTS": trace.starts[source, rows].tolist(), "ENDS": trace.ends[source, rows].tolist(),
        "SCANS": trace.radix_scans[source, rows].tolist(),
        "REFINE": trace.radix_refinement[source, rows].tolist(),
    }
