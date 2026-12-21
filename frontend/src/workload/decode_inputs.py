"""Bind logical selections and selector costs to the decoder's batched rows."""

import numpy as np

from .glm5_trace import SelectionTrace
from .layers import MOE_FFN
from .selection import SelectionQuery


def decode_inputs(
    model,
    layer_plan,
    positions,
    capacity,
    requests,
    step,
    selection,
    radix_scans,
    refinement,
):
    top_k = model["index_topk"]
    if not 1 <= min(positions) + 1 <= max(positions) + 1 <= capacity <= model["max_position_embeddings"]:
        raise ValueError(
            "decode history cannot support the requested Top-K or model context"
        )
    sources = sorted({layer.index_source for layer in layer_plan.values()})
    indices = {layer: [] for layer in sources}
    routes = {layer: [] for layer, spec in layer_plan.items() if spec.ffn == MOE_FFN}
    for request, position in enumerate(positions):
        for layer in sources:
            count = min(top_k, position + 1)
            chosen = selection.select(
                    SelectionQuery(
                        "attention",
                        request,
                        step,
                        layer,
                        0,
                        0,
                        position + 1,
                        count,
                    )
                )
            indices[layer].append((*chosen, *([-1] * (top_k - count))))
        for layer in routes:
            routes[layer].append(
                selection.select(
                    SelectionQuery(
                        "router",
                        request,
                        step,
                        layer,
                        0,
                        0,
                        model["n_routed_experts"],
                        model["num_experts_per_tok"],
                        model.get("n_group", 1),
                        model.get("topk_group", 1),
                    )
                )
            )
    shape = (len(sources), requests)
    trace = SelectionTrace(
        {"context_length": capacity, "inference_stage": "decode"},
        np.array(sources, dtype=np.int32),
        np.asarray(positions, dtype=np.int32),
        np.array(list(indices.values()), dtype=np.int32),
        np.zeros(shape, dtype=np.int32),
        np.broadcast_to(np.asarray(positions, dtype=np.int32) + 1, shape),
        np.broadcast_to(np.asarray(radix_scans, dtype=np.int32), shape),
        np.broadcast_to(np.asarray(refinement, dtype=np.int32), shape),
    )
    return trace, {
        layer: np.array(rows, dtype=np.int32) for layer, rows in routes.items()
    }
