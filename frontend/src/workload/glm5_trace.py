"""Compact GLM-5.2 trace format and model-dependent trace binding."""

from dataclasses import dataclass
from hashlib import sha256 as sha256_hasher
import json
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[3] / "configs/software/glm5/model.json"
SCHEMA = "gtsim.glm5-selection.v1"
DATASET = "https://modelscope.cn/datasets/fxiaoO/Deepseek_sparse_attention_topk_benchmark"
DATASET_REVISION = "81bdb339f6ea1b4ae13adfd2d44cb1047ccdc15b"


def load_model(path=MODEL_PATH):
    model = json.loads(path.read_text())
    if model.get("indexer_mode") == "independent":
        if "indexer_types" in model:
            raise ValueError("An independent indexer model must omit indexer_types")
        model["indexer_types"] = ["full"] * model["num_hidden_layers"]
    pattern = model["indexer_types"]
    if len(pattern) != model["num_hidden_layers"] or pattern[0] != "full":
        raise ValueError("Invalid model indexer pattern")
    if set(pattern) - {"full", "shared"}:
        raise ValueError("Unsupported indexer type")
    return model


def source_layer(model, layer):
    """Look up the full indexer that produces a target layer's selection."""
    pattern = model["indexer_types"]
    if not 0 <= layer < len(pattern):
        raise ValueError(f"Layer {layer} outside model")
    return max(i for i in range(layer + 1) if pattern[i] == "full")


def kv_entry_bytes(model, layout):
    """Return bytes of the MLA row, excluding separate DSA index keys."""
    latent, rope = model["kv_lora_rank"], model["qk_rope_head_dim"]
    if layout == "bf16":
        return 2 * (latent + rope)
    if layout == "raw_fp8":
        return latent + rope
    if layout == "packed_fp8":
        groups, remainder = divmod(latent, 128)
        if remainder:
            raise ValueError("Packed FP8 requires complete 128-element groups")
        return latent + 4 * groups + 2 * rope
    raise ValueError(f"Unsupported MLA KV layout: {layout}")


def sha256(path):
    with path.open("rb") as stream:
        digest = sha256_hasher()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def select_rows(scores, starts, ends, topk):
    """Return token IDs in ascending order, breaking score ties by token ID."""
    result = np.empty((len(starts), topk), dtype=np.int32)
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        valid = scores[i, start:end]
        if not np.isfinite(valid).all():
            raise ValueError(f"Nonfinite score in causal range of query row {i}")
        threshold = np.partition(valid, len(valid) - topk)[-topk]
        above = np.flatnonzero(valid > threshold)
        equal = np.flatnonzero(valid == threshold)[:topk - len(above)]
        result[i] = np.sort(np.concatenate((above, equal))) + start
    return result


@dataclass(frozen=True)
class SelectionTrace:
    metadata: dict
    layers: np.ndarray
    positions: np.ndarray
    indices: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    radix_scans: np.ndarray | None = None
    radix_refinement: np.ndarray | None = None

    def selection(self, model, layer, first_row=0, count=None, *, index_source=None):
        """Return a query window and array slice suitable for IR static binding."""
        source = source_layer(model, layer) if index_source is None else index_source
        match = np.flatnonzero(self.layers == source)
        if len(match) != 1:
            raise ValueError(f"Trace is missing source layer {source} for layer {layer}")
        if count is None:
            count = len(self.positions) - first_row
        if first_row < 0 or count <= 0 or first_row + count > len(self.positions):
            raise ValueError("Query window outside trace")
        rows = slice(first_row, first_row + count)
        return int(match[0]), rows

    def save(self, path):
        radix = {} if self.radix_scans is None else {
            "radix_scans": self.radix_scans, "radix_refinement": self.radix_refinement,
        }
        np.savez_compressed(
            path, metadata=json.dumps(self.metadata, sort_keys=True), source_layers=self.layers,
            query_positions=self.positions, sparse_indices=self.indices,
            row_starts=self.starts, valid_lengths=self.ends, **radix,
        )


def validate(trace, model):
    meta = trace.metadata
    if (meta["schema"], meta["model"], meta["inference_stage"],
        meta["token_id_space"], meta["request_count"], meta["index_topk"]) != (
        SCHEMA, model["model"], "prefill", "request_absolute_zero_based", 1,
        model["index_topk"],
    ):
        raise ValueError("Unexpected trace schema, model, or inference semantics")
    if trace.layers.ndim != 1 or trace.positions.ndim != 1:
        raise ValueError("Expected one-dimensional layer and position arrays")
    nlayers, nqueries = len(trace.layers), len(trace.positions)
    expected = (nlayers, nqueries)
    arrays = (trace.layers, trace.positions, trace.indices, trace.starts, trace.ends)
    if any(a.dtype != np.int32 for a in arrays):
        raise ValueError("Expected INT32 trace arrays")
    if (not nlayers or not nqueries or trace.indices.shape != (*expected, meta["index_topk"])
        or trace.starts.shape != expected or trace.ends.shape != expected):
        raise ValueError("Inconsistent trace shapes")
    if np.any(np.diff(trace.layers) <= 0) or any(
        layer != source_layer(model, layer) for layer in trace.layers
    ):
        raise ValueError("Expected distinct full indexer layers in ascending order")
    if (np.any(np.diff(trace.positions) <= 0)
        or np.any(trace.ends != trace.positions + 1)
        or not 0 < meta["context_length"] <= model["max_position_embeddings"]
        or np.any(trace.starts < 0) or np.any(trace.ends > meta["context_length"])
        or np.any(trace.ends - trace.starts < meta["index_topk"])):
        raise ValueError("Invalid causal token ranges or query sequence")
    if (trace.radix_scans is None) != (trace.radix_refinement is None):
        raise ValueError("Radix provenance requires both arrays")
    if trace.radix_scans is not None and (
        any(a.dtype != np.int32 or a.shape != expected
            for a in (trace.radix_scans, trace.radix_refinement))
        or np.any((trace.radix_scans != 2) & (trace.radix_scans != 6))
        or np.any(trace.radix_refinement < 0)
    ):
        raise ValueError("Invalid legacy radix timing footprint")
    if (np.any(np.diff(trace.indices, axis=-1) <= 0)
        or np.any(trace.indices[..., 0] < trace.starts)
        or np.any(trace.indices[..., -1] >= trace.ends)):
        raise ValueError("Indices must be unique, sorted and within each valid interval")


def load_trace(path, model):
    with np.load(path, allow_pickle=False) as data:
        trace = SelectionTrace(
            json.loads(data["metadata"].item()), data["source_layers"],
            data["query_positions"], data["sparse_indices"], data["row_starts"],
            data["valid_lengths"], data.get("radix_scans"), data.get("radix_refinement"),
        )
    validate(trace, model)
    return trace
