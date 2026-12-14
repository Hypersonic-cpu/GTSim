"""Join Top-K completion with each query's first historical KV page use."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from workload.glm5_trace import MODEL_PATH, load_model, source_layer


def samples_for_layer(timing, anchor, layer, splits, page_bytes):
    kernels = {item["id"]: item for item in timing["per_kernel"]}
    outputs = kernels[f"l{anchor}_index_topk"]["memory_operations"]["topk_out"]
    loads = kernels[f"l{layer}_sparse_mla"]["memory_operations"]["kv_row"]
    ready = {}
    for item in outputs:
        row = item["row"]
        ready[row] = max(ready.get(row, -1), item["complete_cycle"])
    if not ready:
        raise ValueError(f"Missing Top-K timestamps for layer {anchor}")
    addresses = {
        name: address
        for by_tensor in timing["tensor_addresses"].values()
        for name, address in by_tensor.items()
    }
    pages = {}
    for item in loads:
        query = item["cta"] // splits
        if (
            item["rows"] != 1
            or item["column"] != 0
            or item["tensor"] != f"l{layer}_kv_history"
        ):
            raise ValueError(f"Expected a full historical KV row at layer {layer}")
        width = item["columns"] * item["element_bytes"]
        address = addresses[item["tensor"]] + item["row"] * width
        for page in range(
            address // page_bytes, (address + width - 1) // page_bytes + 1
        ):
            key = query, page
            issue = item["issue_cycle"]
            if key not in pages or issue < pages[key]:
                pages[key] = issue
    for (query, page), issue in sorted(pages.items()):
        if ready[query] < 0 or issue < ready[query]:
            raise ValueError(
                f"Invalid selector-to-use ordering at layer {layer}, query {query}"
            )
        yield {
            "layer": layer,
            "source_layer": anchor,
            "query": query,
            "page_address": page * page_bytes,
            "selection_ready_cycle": ready[query],
            "demand_issue_cycle": issue,
            "window_cycles": issue - ready[query],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--page-bytes", type=int, default=4096)
    parser.add_argument("--sense-cycles", type=int)
    parser.add_argument("--pages", type=Path, help="Optional per-page JSONL output")
    args = parser.parse_args()
    if args.page_bytes <= 0 or (
        args.sense_cycles is not None and args.sense_cycles < 0
    ):
        parser.error("invalid page size or sense cycles")
    metadata = json.loads((args.workload / "workload.json").read_text())
    timing = json.loads(args.result.read_text())["timing"]
    model = load_model(args.model)
    splits = metadata["attention_splits"]
    samples = [
        item
        for layer in metadata["layers"]
        for item in samples_for_layer(
            timing, source_layer(model, layer), layer, splits, args.page_bytes
        )
    ]
    if args.pages:
        with args.pages.open("w") as stream:
            for item in samples:
                stream.write(json.dumps(item, separators=(",", ":")) + "\n")
    by_layer = defaultdict(list)
    for item in samples:
        by_layer[item["layer"]].append(item["window_cycles"])
    report = {}
    for layer, values in by_layer.items():
        report[str(layer)] = {
            "query_pages": len(values),
            "min_cycles": min(values),
            "median_cycles": median(values),
            "max_cycles": max(values),
        }
        if args.sense_cycles is not None:
            report[str(layer)]["exceeds_sense_fraction"] = sum(
                v > args.sense_cycles for v in values
            ) / len(values)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
