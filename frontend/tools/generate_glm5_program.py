"""Generate one ordered GLM-5.2 prefill-window workload for the persistent runner."""

import argparse
import json
from pathlib import Path

from workload.glm5 import ATTENTION_SPLITS, build, read_routes
from workload.glm5_trace import MODEL_PATH, load_model, load_trace, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("moe", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--first-layer", type=int, default=6)
    parser.add_argument("--layers", type=int, choices=(1, 4, 8), required=True)
    parser.add_argument("--first-row", type=int, default=0)
    parser.add_argument("--queries", type=int, required=True)
    parser.add_argument(
        "--layout", choices=("bf16", "packed_fp8", "raw_fp8"), required=True
    )
    parser.add_argument("--index-layout", choices=("bf16", "fp8"), default="fp8")
    parser.add_argument("--history-tier", choices=("HBM", "HBF"), default="HBM")
    parser.add_argument("--sms", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.queries < 1 or args.first_row < 0 or args.sms < 1:
        parser.error(
            "Require positive query count and SM count, and a nonnegative first row"
        )
    model = load_model(args.model)
    trace = load_trace(args.trace, model)
    layers = list(range(args.first_layer, args.first_layer + args.layers))
    routes, route_metadata = read_routes(
        args.moe, model, layers, args.first_row, args.queries
    )
    program, params = build(
        model,
        trace,
        routes,
        layers,
        args.first_row,
        args.queries,
        args.layout,
        args.index_layout,
        args.history_tier,
        args.sms,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / (
        "one_block.progir" if args.layers == 1 else "indexshare_block.progir"
    )
    source.write_text(program)
    (args.out / "params.json").write_text(
        json.dumps(params, separators=(",", ":")) + "\n"
    )
    manifest = {
        "model": model["model"],
        "trace_sha256": sha256(args.trace),
        "moe_sha256": sha256(args.moe),
        "model_sha256": sha256(args.model),
        "request_count": trace.metadata["request_count"],
        "inference_stage": "prefill",
        "context_length": trace.metadata["context_length"],
        "positions": params["POSITIONS"],
        "layers": layers,
        "layout": args.layout,
        "index_layout": args.index_layout,
        "history_tier": args.history_tier,
        "attention_splits": ATTENTION_SPLITS,
        "moe_routing": route_metadata,
        "program_sha256": sha256(source),
        "params_sha256": sha256(args.out / "params.json"),
    }
    (args.out / "workload.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(source)


if __name__ == "__main__":
    main()
