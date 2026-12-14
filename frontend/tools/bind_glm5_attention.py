"""Bind a window of the GLM selection trace for the Sparse MLA microbenchmark."""

import argparse
import json
from pathlib import Path

from workload.glm5_bind import indexer_parameters, parameters
from workload.glm5_trace import MODEL_PATH, load_model, load_trace, source_layer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument(
        "--layout", choices=("bf16", "packed_fp8", "raw_fp8"), required=True
    )
    parser.add_argument("--with-indexer", action="store_true")
    parser.add_argument("--index-layout", choices=("bf16", "fp8"), default="fp8")
    parser.add_argument("--score-tile", type=int, default=256)
    parser.add_argument("--scan-tile", type=int, default=1024)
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
    bindings = parameters(
        model,
        trace,
        args.layer,
        args.first_row,
        args.queries,
        args.layout,
        args.splits,
        args.tile,
        args.stages,
        args.sms,
    )
    if args.with_indexer:
        if source_layer(model, args.layer) != args.layer:
            parser.error("attach an indexer only to its full layer")
        if args.score_tile <= 0 or args.score_tile % 64 or args.scan_tile <= 0:
            parser.error(
                "score tile must be a positive multiple of 64 and scan tile positive"
            )
        bindings.update(
            indexer_parameters(
                model,
                trace,
                args.layer,
                args.first_row,
                args.queries,
                args.index_layout,
                args.score_tile,
                args.scan_tile,
            )
        )
    args.output.write_text(json.dumps(bindings, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
