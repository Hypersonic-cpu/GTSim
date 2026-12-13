"""Software layer selection for the modeled decoder implementations."""

from dataclasses import dataclass
import re


DSA_MLA = "dsa_mla.split_kv"
DENSE_FFN = "dense_swiglu.gemm_chain"
MOE_FFN = "moe_swiglu.grouped_gemm"


@dataclass(frozen=True)
class DecoderLayer:
    number: int
    index_source: int
    ffn: str | None
    splits: int = 8
    intermediate_size: int | None = None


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
        if attention["implementation"] != DSA_MLA:
            raise ValueError(f"{label}: unsupported Attention implementation")
        parameters = fields(attention.get("parameters", {}), {"splits"}, label)
        splits = parameters.get("splits", 8)
        if type(splits) is not int or splits < 1 or model["index_topk"] % (splits * 32):
            raise ValueError(f"{label}: Top-K must be divisible by splits × 32")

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
        layers[number] = DecoderLayer(number, source, ffn, splits, width)
    return layers
