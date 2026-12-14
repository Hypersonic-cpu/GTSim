"""Bind the memory placement of workload tensors and padded request slices."""

from math import gcd


def resolve_placement(declared):
    tiers = dict(declared)
    index_key_alignment = 1
    if isinstance(spec := tiers.get("index_key_history"), dict):
        if spec.keys() != {"tier", "request_alignment_bytes"}:
            raise ValueError(
                "index_key_history placement requires tier and request_alignment_bytes"
            )
        alignment = spec["request_alignment_bytes"]
        if spec["tier"] != "HBF" or type(alignment) is not int or alignment < 1:
            raise ValueError(
                "request_alignment_bytes requires positive byte alignment in HBF"
            )
        tiers["index_key_history"] = spec["tier"]
        index_key_alignment = alignment
    if any(tier not in ("HBM", "HBF") for tier in tiers.values()):
        raise ValueError("tensor placement tiers must be HBM or HBF")
    return tiers, index_key_alignment


def aligned_rows(rows, row_bytes, alignment_bytes):
    multiple = alignment_bytes // gcd(alignment_bytes, row_bytes)
    return (rows + multiple - 1) // multiple * multiple
