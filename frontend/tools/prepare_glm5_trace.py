"""Convert raw GLM-5.2 prefill scores into a provenance-bearing Top-K trace."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from glm5_trace import (
    DATASET, DATASET_REVISION, MODEL_PATH, SCHEMA, SelectionTrace, load_model,
    select_rows, sha256, source_layer, validate,
)


def load_record(dataset, request, context, layer, topk):
    path = dataset / "data" / request / f"L{context}" / f"layer_{layer:02}.safetensors"
    metadata = json.loads(path.with_suffix(".json").read_text())
    if (metadata["trace_id"], metadata["context_length"], metadata["layer_index"],
        metadata["index_topk"]) != (request, context, layer, topk):
        raise ValueError(f"Source metadata mismatch for {path}")
    if path.stat().st_size != metadata["size"] or sha256(path) != metadata["sha256"]:
        raise ValueError(f"Source digest or file size mismatch for {path}")
    with safe_open(path, framework="numpy") as tensors:
        scores = tensors.get_tensor("topk_input")
        starts = tensors.get_tensor("row_starts")
        ends = tensors.get_tensor("valid_lengths")
    positions = np.arange(metadata["query_start"], metadata["query_end"], dtype=np.int32)
    if (scores.dtype != np.float32 or list(scores.shape) != metadata["shape"]
        or scores.shape != (len(positions), context)
        or starts.shape != positions.shape or ends.shape != positions.shape
        or starts.dtype != np.int32 or ends.dtype != np.int32
        or not np.array_equal(ends, positions + 1)
        or np.any(starts < 0) or np.any(ends > context) or np.any(ends - starts < topk)):
        raise ValueError(f"Invalid tensor or causal bounds for {path}")
    return scores, starts, ends, positions, metadata


def prepare(dataset, context, layers, model, revision):
    progress = json.loads((dataset / "manifest/progress.json").read_text())
    request = progress["trace_id"]
    available = {layer for record in progress["batches"]
                 if record["context_length"] == context and record["published"]
                 for layer in record["layers"]}
    topk = model["index_topk"]
    indices, lower, upper, records = [], [], [], {}
    positions = None
    for layer in layers:
        if layer not in available or layer != source_layer(model, layer):
            raise ValueError(f"No full indexer trace for layer {layer} at context {context}")
        scores, starts, ends, query_positions, metadata = load_record(
            dataset, request, context, layer, topk,
        )
        if positions is not None and not np.array_equal(positions, query_positions):
            raise ValueError(f"Query positions are not aligned at layer {layer}")
        positions = query_positions
        indices.append(select_rows(scores, starts, ends, topk))
        lower.append(starts)
        upper.append(ends)
        records[str(layer)] = {key: metadata[key] for key in (
            "sha256", "input_ids_sha256", "rendered_sha256", "source_revision",
            "model_revision", "score_stage",
        )}
        del scores
    for key in ("input_ids_sha256", "rendered_sha256", "source_revision", "model_revision"):
        if len({record[key] for record in records.values()}) != 1:
            raise ValueError(f"Trace records disagree on {key}")
    metadata = {
        "schema": SCHEMA, "model": model["model"], "inference_stage": "prefill",
        "request_id": request, "request_count": 1, "context_length": context,
        "token_id_space": "request_absolute_zero_based", "index_topk": topk,
        "dataset": DATASET, "dataset_revision": revision, "source_records": records,
        "model_config_source": model["config_source"],
    }
    trace = SelectionTrace(metadata, np.array(layers, dtype=np.int32), positions,
                           np.stack(indices), np.stack(lower), np.stack(upper))
    validate(trace, model)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--revision", default=DATASET_REVISION)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output requires an .npz suffix")
    trace = prepare(args.dataset_root, args.context, sorted(set(args.layers)),
                    load_model(args.model), args.revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trace.save(args.output)
    print(f"{args.output} sha256={sha256(args.output)}")


if __name__ == "__main__":
    main()
