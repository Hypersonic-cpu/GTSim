"""Generate deterministic synthetic routing assignments for GLM model layers."""

import argparse
import json
from pathlib import Path

import numpy as np

from workload.glm5_trace import MODEL_PATH, load_model, sha256


def generate(model, layers, query_count, distribution, seed, exponent):
    experts = model["n_routed_experts"]
    topk = model["num_experts_per_tok"]
    if not 0 < topk <= experts or query_count < 1 or seed < 0:
        raise ValueError("Invalid routing dimensions, query count, or seed")
    if (
        not layers
        or len(set(layers)) != len(layers)
        or any(
            not model["first_k_dense_replace"] <= layer < model["num_hidden_layers"]
            for layer in layers
        )
    ):
        raise ValueError("Select distinct MoE layers from the configured model")
    if distribution == "uniform":
        weights = np.ones(experts)
    elif distribution == "skewed" and np.isfinite(exponent) and exponent > 0:
        weights = np.arange(1, experts + 1, dtype=np.float64) ** -exponent
    else:
        raise ValueError("Invalid routing distribution or exponent")
    weights /= weights.sum()
    ids = np.empty((len(layers), query_count, topk), dtype=np.int32)
    # Equal weights for the selected experts isolate routing skew from output mixing.
    probs = np.full(ids.shape, 1.0 / topk, dtype=np.float32)
    for i, layer in enumerate(layers):
        rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([seed, layer]))
        )
        for query in range(query_count):
            ids[i, query] = rng.choice(experts, size=topk, replace=False, p=weights)
    return ids, probs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--queries", type=int, required=True)
    parser.add_argument("--distribution", choices=("uniform", "skewed"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exponent", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output requires an .npz suffix")
    model = load_model(args.model)
    ids, probs = generate(
        model, args.layers, args.queries, args.distribution, args.seed, args.exponent
    )
    metadata = {
        "schema": "gtsim.moe-routing.v1",
        "model": model["model"],
        "synthetic": True,
        "distribution": args.distribution,
        "seed": args.seed,
        "exponent": args.exponent,
        "numpy_version": np.__version__,
        "model_config_sha256": sha256(args.model),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        metadata=json.dumps(metadata, sort_keys=True),
        layers=np.array(args.layers, dtype=np.int32),
        expert_ids=ids,
        expert_probs=probs,
    )
    print(f"{args.output} sha256={sha256(args.output)}")


if __name__ == "__main__":
    main()
