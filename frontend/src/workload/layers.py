"""Software layer selection for the modeled decoder implementations."""

from dataclasses import dataclass
import re


DSA_MLA = "dsa_mla.split_kv"
DSA_SGLANG = "dsa_mla.sglang_hopper_bf16"
DENSE_FFN = "dense_swiglu.gemm_chain"
MOE_FFN = "moe_swiglu.grouped_gemm"


@dataclass(frozen=True)
class DecoderLayer:
    number: int
    index_source: int
    ffn: str | None
    splits: int = 8
    intermediate_size: int | None = None
    attention: str = DSA_MLA
    tile: int = 32
    stages: int = 2
    runtime_tiles: bool = False
    head_tile: int = 64
    score_tile: int = 256
    scan_tile: int = 1024


def layer_number(value):
    match = re.fullmatch(r"l([0-9]+)", value) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f"expected a layer ID such as l0, got {value!r}")
    return int(match[1])


def fields(value, allowed, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    if unknown := value.keys() - allowed:
        raise ValueError(f"{label} has unsupported fields: {sorted(map(str, unknown))}")
    return value


def decoder_layers(specs, model):
    if not isinstance(specs, list) or not specs:
        raise ValueError("software.layers must contain at least one decoder layer")
    layers = {}
    for spec in specs:
        spec = fields(spec, {"id", "attention", "ffn"}, "layer")
        label = spec["id"]
        number = layer_number(label)
        if number >= model["num_hidden_layers"] or (layers and number <= next(reversed(layers))):
            raise ValueError(f"{label}: layers must be in model order and within the checkpoint")

        attention = fields(spec["attention"], {"implementation", "parameters", "inputs"}, label)
        implementation = attention["implementation"]
        if implementation not in (DSA_MLA, DSA_SGLANG):
            raise ValueError(f"{label}: unsupported Attention implementation")
        default_tile = 64 if implementation == DSA_SGLANG else 32
        allowed = {"splits", "tile", "stages", "runtime_tiles", "head_tile", "score_tile", "scan_tile"} if implementation == DSA_SGLANG else {"splits"}
        parameters = fields(attention.get("parameters", {}), allowed, label)
        splits = parameters.get("splits", 0 if implementation == DSA_SGLANG else 8)
        tile = parameters.get("tile", default_tile)
        stages = parameters.get("stages", 2)
        runtime_tiles = parameters.get("runtime_tiles", implementation == DSA_SGLANG)
        head_tile = parameters.get("head_tile", 64)
        score_tile = parameters.get("score_tile", 256)
        scan_tile = parameters.get("scan_tile", 1024)
        if (type(head_tile) is not int or not 1 <= head_tile <= 64
            or type(score_tile) is not int or score_tile <= 0 or score_tile % 16
            or type(scan_tile) is not int or scan_tile <= 0):
            raise ValueError(f"{label}: invalid head or indexer tile")
        if (type(splits) is not int or splits < 0 or type(tile) is not int
            or tile < 16 or tile % 16 or type(stages) is not int or stages < 1
            or type(runtime_tiles) is not bool):
            raise ValueError(f"{label}: invalid Attention geometry")
        if implementation == DSA_MLA and (
            splits == 0 or model["index_topk"] % (splits * tile)
        ):
            raise ValueError(f"{label}: Top-K must be divisible by splits × tile")

        inputs = fields(attention.get("inputs", {}), {"indices"}, label)
        source = number
        if "indices" in inputs:
            reference = inputs["indices"]
            if not isinstance(reference, str) or not reference.endswith(".attention.indices"):
                raise ValueError(f"{label}: indices must reference an earlier indexer output")
            source = layer_number(reference.removesuffix(".attention.indices"))
            if source not in layers or layers[source].index_source != source:
                raise ValueError(f"{label}: indices must reference an earlier indexer output")

        ffn = None
        width = None
        if spec.get("ffn") is not None:
            config = fields(spec["ffn"], {"implementation", "parameters"}, label)
            ffn = config["implementation"]
            if ffn not in (DENSE_FFN, MOE_FFN):
                raise ValueError(f"{label}: unsupported FFN implementation")
            parameters = fields(config.get("parameters", {}),
                                {"intermediate_size"} if ffn == DENSE_FFN else set(), label)
            width = parameters.get("intermediate_size")
            if width is not None and (type(width) is not int or width <= 0 or width % 32):
                raise ValueError(f"{label}: intermediate_size must be a positive multiple of 32")
        layers[number] = DecoderLayer(
            number, source, ffn, splits, width, implementation, tile, stages,
            runtime_tiles, head_tile, score_tile, scan_tile,
        )
    return layers
