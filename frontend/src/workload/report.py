"""Summarize experiment timing without inferring unavailable device counters."""

from collections import defaultdict
import re


SENSED_ROLES = ("main_kv_history", "index_key_history", "weights", "unclassified")


def coordinates(kernel):
    match = re.fullmatch(r"(?:s([0-9]+)_(?:r([0-9]+)_)?)?l([0-9]+)_(.+)", kernel)
    if not match:
        return None
    step, request, layer, operator = match.groups()
    request_id = int(request) if request is not None else (0 if step is None else None)
    return int(step or 0), request_id, int(layer), operator


def kernel_summary(kernel):
    hbf = kernel["memory"].get("HBF", {})
    counters = hbf.get("counters", {})
    return {
        "kernel": kernel["id"],
        "start_cycle": kernel["start_cycle"],
        "dag_complete_cycle": kernel["device_complete_cycle"],
        "drain_complete_cycle": kernel["complete_cycle"],
        "logical_read_bytes": kernel["tma_load_bytes"],
        "logical_write_bytes": kernel["tma_store_bytes"],
        "tier_traffic": {
            tier: {"read_bytes": data["read_bytes"], "write_bytes": data["write_bytes"]}
            for tier, data in kernel["memory"].items()
        },
        "link_bytes": kernel.get("link_bytes"),
        "nand_senses": counters.get("nand_senses", counters.get("sensed_pages")),
        "nand_sensed_bytes": counters.get("sensed_bytes"),
        "nand_sensed_bytes_by_role": {
            role: counters[f"sensed_bytes_{role}"]
            for role in SENSED_ROLES if f"sensed_bytes_{role}" in counters
        } or None,
        "hbf_counters": counters,
        "hbf_queue_gauges": hbf.get("gauges", {}),
    }


def group_totals(kernels):
    def sum_maps(maps):
        totals = defaultdict(int)
        for values in maps:
            for key, value in values.items():
                totals[key] += value
        return dict(totals)

    def total(key):
        values = [kernel[key] for kernel in kernels]
        return None if any(value is None for value in values) else sum(values)

    start = min(kernel["start_cycle"] for kernel in kernels)
    end = max(kernel["drain_complete_cycle"] for kernel in kernels)
    return {
        "start_cycle": start,
        "dag_complete_cycle": max(kernel["dag_complete_cycle"] for kernel in kernels),
        "drain_complete_cycle": end,
        "elapsed_cycles": end - start,
        "logical_read_bytes": total("logical_read_bytes"),
        "logical_write_bytes": total("logical_write_bytes"),
        "nand_senses": total("nand_senses"),
        "nand_sensed_bytes": total("nand_sensed_bytes"),
        "nand_sensed_bytes_by_role": sum_maps(
            kernel["nand_sensed_bytes_by_role"] for kernel in kernels
        ) if all(kernel["nand_sensed_bytes_by_role"] is not None for kernel in kernels) else None,
        "link_bytes": sum_maps(kernel["link_bytes"] for kernel in kernels)
        if all(kernel["link_bytes"] is not None for kernel in kernels) else None,
        "hbf_counters": sum_maps(kernel["hbf_counters"] for kernel in kernels),
    }


def selector_windows(kernels, workload):
    measured = {}
    for kernel in kernels:
        if (location := coordinates(kernel["id"])) is not None:
            measured[location] = (kernel["id"], kernel.get("memory_operations", {}))
    output = []
    for (step, request, layer, operator), (kernel_id, operations) in measured.items():
        if operator != "sparse_mla" or layer not in workload.get("index_sources", {}):
            continue
        source = workload["index_sources"][layer]
        splits = workload["splits"][layer]
        work_items = workload.get("attention_work_items", {}).get(kernel_id)
        _, topk = measured.get((step, request, source, "index_topk"), ("", {}))
        selected = {}
        for op in topk.get("topk_out", ()):
            selected[op["row"]] = max(op["complete_cycle"], selected.get(op["row"], -1))
        first = {}
        for op in (sample for name in ("kv_row", "new_row", "cached", "staged")
                   for sample in operations.get(name, ())):
            query = work_items[op["cta"]] if work_items is not None else op["cta"] // splits
            issue = op["issue_cycle"]
            first[query] = min(issue, first.get(query, issue))
        if selected.keys() != first.keys():
            raise ValueError(
                f"layer {layer} has unmatched Top-K or gather measurements"
            )
        for query, issue in sorted(first.items()):
            if query not in selected:
                continue
            ready = selected[query]
            if issue < ready:
                raise ValueError(
                    f"layer {layer} query {query} gathered before Top-K completion"
                )
            output.append(
                {
                    "step": step,
                    "request": query if request is None else request,
                    "layer": layer,
                    "index_source": source,
                    "query": 0 if request is None else query,
                    "cycles": issue - ready,
                }
            )
    return output


def summarize(timing, workload):
    kernels = [kernel_summary(kernel) for kernel in timing["per_kernel"]]
    layers, steps = defaultdict(list), defaultdict(list)
    for kernel in kernels:
        if (location := coordinates(kernel["kernel"])) is not None:
            step, request, layer, _ = location
            layers[step, request, layer].append(kernel)
            steps[step].append(kernel)
    return {
        "total_cycles": timing["total_cycles"],
        "phase": workload.get("phase"),
        "model": workload.get("model"),
        "scope": workload.get("scope"),
        "logical_allocated_bytes": timing.get("logical_allocated_bytes"),
        "reserved_bytes": timing.get("reserved_bytes"),
        "link_bytes": timing.get("link_bytes"),
        "kernels": kernels,
        "layers": [
            {"step": step, "request": request, "layer": layer, **group_totals(items)}
            for (step, request, layer), items in layers.items()
        ],
        "steps": [{"step": step, **group_totals(items)} for step, items in steps.items()],
        "selector_to_gather": selector_windows(timing["per_kernel"], workload),
    }
