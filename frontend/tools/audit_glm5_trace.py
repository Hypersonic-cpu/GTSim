"""Audit compact GLM-5.2 trace semantics and optionally verify scores independently."""

import argparse
import json
from pathlib import Path

import numpy as np

from workload.glm5_trace import MODEL_PATH, load_model, load_trace, sha256
from prepare_glm5_trace import load_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument(
        "--scores", type=Path, help="Verify every Top-K row against raw scores"
    )
    args = parser.parse_args()
    model = load_model(args.model)
    trace = load_trace(args.trace, model)
    meta = trace.metadata
    rows_checked = 0
    if args.scores:
        for i, layer in enumerate(trace.layers):
            scores, starts, ends, positions, record = load_record(
                args.scores,
                meta["request_id"],
                meta["context_length"],
                int(layer),
                meta["index_topk"],
            )
            if (
                record["sha256"] != meta["source_records"][str(layer)]["sha256"]
                or not np.array_equal(trace.positions, positions)
                or not np.array_equal(trace.starts[i], starts)
                or not np.array_equal(trace.ends[i], ends)
            ):
                raise ValueError(f"Source discrepancy at layer {layer}")
            for row, (start, end) in enumerate(zip(starts, ends, strict=True)):
                ranked = np.argsort(-scores[row, start:end], kind="stable")
                expected = np.sort(ranked[: meta["index_topk"]]) + start
                if not np.array_equal(expected, trace.indices[i, row]):
                    raise ValueError(f"Top-K mismatch at layer {layer}, row {row}")
                rows_checked += 1
            del scores
    print(
        json.dumps(
            {
                "sha256": sha256(args.trace),
                "inference_stage": meta["inference_stage"],
                "request_count": meta["request_count"],
                "query_positions": len(trace.positions),
                "source_layers": trace.layers.tolist(),
                "raw_topk_rows_checked": rows_checked,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
