#!/usr/bin/env python3
"""Run one transformed Experiment 004 Q projection-free decode workload."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

from compile.opt.attention_dataflow import AttentionPrefetch, Dataflow, instantiate
from compile.opt.partition import _yaml_scalars, memory_topology
from compile.opt.prefetch import PrefetchPlan
from compile.static import EMPTY, Resolver, bound_resolver
from compile.streaming import _strides
from parser import ast as A, serialize_file
from run_qwen_simulations import run_streaming_interface


LIB = Path("frontend/lib")
SOURCE = Path("frontend/asm/qwen3/experiments/attention_dataflow.progir")
MODEL = Path("configs/software/qwen3/qwen3-235b-a22b-b1.json")
ARCH = Path("configs/v0.1.0/h100-sxm.yaml")


class UnsupportedDataflow(ValueError):
    pass


def compile_case(model_file, context, candidate, memory, smem_limit):
    params = json.loads(model_file.read_text())
    model = {k: params[k] for k in ("B", "HQ", "HKV", "D", "NUM_SMS")}
    model["CONTEXTS"] = [context] * model["B"]
    topology = memory_topology(memory)
    if topology not in ("FullHBM", "CoLocated"):
        raise ValueError("attention DSE requires FullHBM or CoLocated")
    if topology == "FullHBM" and "HBF" in (candidate.k_tier, candidate.v_tier):
        raise ValueError("FullHBM cannot route a statically HBF-resident KV tensor")
    program, flow, arch = instantiate(SOURCE, LIB, model, candidate)
    root = bound_resolver(arch.static, Resolver(EMPTY, {})).materialize_constants()
    tensors = tuple(
        A.KernelTensor(
            i,
            t.id,
            shape,
            _strides(shape),
            t.dtype,
            t.tier,
            t.external,
            t.read_only,
            None,
        )
        for i, t in enumerate(arch.tensors)
        for shape in [tuple(root.value(d) for d in t.shape)]
    )
    resources = {}
    for region in arch.regions:
        usage = region.resources
        if usage.shared_bytes > smem_limit or usage.register_bytes > 256 * 1024:
            raise ValueError(f"{region.symbol} exceeds SMEM or register budget")
        resources[region.symbol] = asdict(usage)
    metadata = dict(
        candidate=asdict(candidate),
        model=model,
        resources=resources,
        placement={t.name: t.tier.value for t in tensors},
        native_tensor_accesses={},
        visible_kv_tokens=context + 1,
        smem_limit=smem_limit,
    )
    lookahead = {}
    if candidate.hbf_ahead:
        profile = _yaml_scalars(memory)
        if not (
            profile.get("hbf.backend") == "hbfine"
            and profile.get("hbf.controller.geometry") == "grouped_planes"
            and profile.get("hbf.controller.enable_read_sram")
            and profile.get("hbf.prefetch_engine.enabled")
        ):
            raise UnsupportedDataflow(
                "HBF prefetch requires the grouped HBFine SRAM path"
            )
        hbf = {t.name: t for t in tensors if t.tier == A.MemorySpace.HBF}
        if not hbf:
            raise UnsupportedDataflow(
                "HBF prefetch needs statically HBF-resident K or V"
            )
        heads_per_kv = model["HQ"] // model["HKV"]
        ctas = (
            model["B"]
            * model["HKV"]
            * candidate.splits
            * ((heads_per_kv + candidate.heads - 1) // candidate.heads)
        )
        if ctas > model["NUM_SMS"]:
            raise UnsupportedDataflow("HBF prefetch supports one producer CTA per SM")
        if (
            candidate.scores == "register"
            and len(hbf) > 1
            and candidate.v_after != "independent"
        ):
            raise UnsupportedDataflow(
                "combined HBF prefetch requires independent K and V loads"
            )
        for region in arch.regions:
            names = {t.id for t in region.tensors}
            sources = tuple(t for name, t in hbf.items() if name in names)
            if not sources:
                continue
            prefetch = AttentionPrefetch(candidate.hbf_ahead, sources, 16 * 1024)
            if len(prefetch.spans) > int(profile["hbf.prefetch_engine.queue_capacity"]):
                raise UnsupportedDataflow(
                    "KV prefetch exceeds the descriptor queue capacity"
                )
            lookahead[region.symbol] = prefetch
    return program, flow, arch, tensors, metadata, lookahead


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--candidate", default="{}")
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--architecture", type=Path, default=ARCH)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smem-limit", type=int, default=227 * 1024)
    parser.add_argument("--fingerprint")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--save-ir", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = args.out / "compile_summary.json"
    candidate = Dataflow(**json.loads(args.candidate))
    try:
        program, flow, arch, tensors, metadata, lookahead = compile_case(
            args.model, args.context, candidate, args.memory, args.smem_limit
        )
    except ValueError as error:
        status = (
            "UNSUPPORTED" if isinstance(error, UnsupportedDataflow) else "INFEASIBLE"
        )
        summary.write_text(
            json.dumps(dict(status=status, reason=str(error)), indent=2) + "\n"
        )
        return 78
    summary.write_text(json.dumps(dict(status="SUCCESS", **metadata), indent=2) + "\n")
    if args.save_ir:
        serialize_file(flow, args.out / "attention.flowir")
        serialize_file(arch, args.out / "attention.nvir")
    if args.preflight:
        return 0
    simulation = SimpleNamespace(
        **vars(args),
        source=SOURCE,
        lib=LIB,
        params=args.model,
        context_length=args.context,
        prefetch="on" if lookahead else "off",
        max_frame=1 << 20,
        max_cycles=10**9,
        focus_launch=None,
        focus_expert=None,
        gemm_bm=None,
        gemm_bn=None,
        gemm_bk=None,
        gemm_stages=None,
        sram_policy=None,
    )
    plan = PrefetchPlan(
        flow,
        (),
        origin_launches={
            program.launches[0].id: tuple(region.symbol for region in arch.regions)
        },
    )
    run_streaming_interface(
        simulation,
        metadata["model"],
        program,
        arch.regions,
        arch,
        plan,
        tensors,
        {},
        None,
        {},
        metadata["placement"],
        compile_metadata=metadata,
        producer_options=dict(
            prefetch_windows=False,
            complete_at_last_node=True,
            prioritize_hbf_demand=bool(lookahead),
            lookahead_regions=lookahead,
            measure_operations=[
                "qk",
                "pv",
                "key",
                "value",
                "score",
                "probability",
                "write_scores",
                "normalize",
            ],
            tensor_accesses=metadata["native_tensor_accesses"],
        ),
        provenance_extra=dict(
            candidate_fingerprint=args.fingerprint, attention_dataflow=asdict(candidate)
        ),
    )
    result = json.loads((args.out / "result.json").read_text())
    timing = result["timing"]
    if (
        timing["total_cycles"] <= 0
        or [k["id"] for k in timing["per_kernel"]] != [r.symbol for r in arch.regions]
        or timing["total_cycles"] != timing["per_kernel"][-1]["device_complete_cycle"]
    ):
        raise RuntimeError("missing or incomplete native attention timing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
