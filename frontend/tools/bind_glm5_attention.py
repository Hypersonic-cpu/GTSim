"""Bind a window of the GLM selection trace for the Sparse MLA microbenchmark."""

import argparse
import json
from pathlib import Path

from glm5_trace import MODEL_PATH, kv_entry_bytes, load_model, load_trace


def parameters(model, trace, layer, first_row, queries, layout, splits, tile, stages, sms):
    source, rows = trace.selection(model, layer, first_row, queries)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--layout", choices=("bf16", "packed_fp8", "raw_fp8"), required=True)
    parser.add_argument("--queries", type=int, default=1)
    parser.add_argument("--first-row", type=int, default=0)
    parser.add_argument("--splits", type=int, default=8)
    parser.add_argument("--tile", type=int, default=32)
    parser.add_argument("--stages", type=int, default=2)
    parser.add_argument("--sms", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.splits, args.tile, args.stages, args.sms) <= 0:
        parser.error("splits, tile, stages, and SM count must be positive")
    model = load_model(args.model)
    trace = load_trace(args.trace, model)
    bindings = parameters(model, trace, args.layer, args.first_row, args.queries,
                          args.layout, args.splits, args.tile, args.stages, args.sms)
    args.output.write_text(json.dumps(bindings, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
