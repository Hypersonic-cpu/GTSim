# One Qwen3-30B-A3B MoE decode block

`one_block.progir` is the actual textual workload. `b1.json` and `b16.json` supply
all dimensions, context lengths, routing traces, hardware SM count and split count.
Batch size and routing are not hardcoded in the compiler. The default sample
inputs use one new token per request, 10K–32K heterogeneous histories, BF16 and
one ordered stream. There is no prefill, LM head, sampling or extra decode step.

The model values follow the [official Qwen configuration](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json)
and the [Transformers Qwen3 MoE implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py).
The shared FlowIR library defines kernel implementations. This program declares
tensors, parameters, kernel invocations, and static variant branches.

The attention residual is materialized once, consumed by post-attention RMSNorm,
and used again by the final MoE residual addition. Input Q/K head normalization
precedes half-layout RoPE; V is only extracted. Cache storage is packed contiguous
request/head regions with separate valid lengths, including the new token.
Expert weights are packed by expert ID, but only selected expert regions are read.
Top-K routing work is still executed before consuming the supplied routing trace.

B=1 selects direct experts. B>1 selects histogram/scan, stable assignment gather
and grouped Small-M execution. `S` independently selects split attention and an
explicit LSE-combination kernel. The sample split counts are configuration values,
not a measured optimal dispatch policy.

## Qwen3-235B-A22B

Use the same one-block Program with `qwen3-235b-a22b-b1.json`. The
[official configuration](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json)
specifies hidden size 4096, 64 query heads, four KV heads, head dimension 128,
and 128 experts with Top-8 routing and intermediate size 1536. The combined
expert Gate/Up projection has shape 4096 × 3072 per expert. The model has 94
layers, and this Program describes one block. The sample uses a synthetic
routing trace, a 10,000-token history and four attention splits.

Use `one_block.progir` for all-HBM placement or the HBF placement options for
read-only weights. Q, K/V cache, attention results and intermediate activations
are in HBM in both programs.

## Compilation

```sh
PYTHONPATH=frontend/src python3 -m compile.run_text \
  frontend/asm/qwen3/one_block.progir --lib frontend/lib \
  --params configs/software/qwen3/b16.json
```

`--emit-ir --out DIR` optionally emits compact FlowIR/ArchIR. Full DAG
serialization is not part of this path. Per-kernel expansion preserves the
source Program's complete ordered block and avoids retaining all expanded
graphs at once.

The independent CPU operator oracle is `frontend/tools/qwen_semantic_oracle.py`;
`audit_qwen_addresses.py` checks request/head/split/expert association and position
operands directly on structured Native IR. Neither claims numerical Transformer
execution by GTSim. See the [Qwen experiment results](../../../docs/experiments/qwen3/results.md).

The current corrected schedules and completed reruns are documented in
[`issue-aligned-results.md`](../../../docs/experiments/qwen3/issue-aligned-results.md). `results.md` retains the
initial comparison before the IR-only synchronization/precision correction.

## Run the simulator

The textual program executes through the stream-only C++ runner without saving
giant kernel DAG files. A Unix socket transfers each materialized kernel as
bounded `InstructionBatch` messages. The compact manifest, source hashes,
simulator log and result JSON are retained. Each case runs a full block on its
own persistent GPU state; different cases are independent experiments.

Build the runner if needed:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target gtsim_program --parallel
```

Run the two batch configurations sequentially:

```sh
for batch in 1 16; do
  PYTHONPATH=frontend/src python3 frontend/tools/run_qwen_simulations.py \
    --params "frontend/asm/qwen3/b${batch}.json" \
    --runner build/gtsim_program \
    --architecture configs/v0.1.0/h100-sxm.yaml \
    --memory configs/v0.1.0/memory_full_hbm-0F5M.yaml \
    --out "validation/results/text-qwen/new-b${batch}"
done
```

Use fresh output directories for reruns. `result.json` contains global kernel
cycle intervals, memory traffic and graph counts. `provenance.json` records
binary, configuration and source hashes. The historical four-run comparison
scripts are available at the `legacy-frontend` tag.
