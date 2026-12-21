# GLM-5.2 workload inputs

`configs/software/glm5/model.json` records the dimensions and per-layer indexer pattern from a
pinned Z.ai model configuration. The main MLA KV payload is 1,152 bytes per
token per layer in BF16, 656 bytes in packed FP8 (FP8 latent, BF16 RoPE and
four FP32 scales), or 576 bytes in raw FP8. The DSA index-key store is
separate. The workload must select a layout explicitly.

Use the GLM-5.2 scores from the
[ModelScope benchmark](https://modelscope.cn/datasets/fxiaoO/Deepseek_sparse_attention_topk_benchmark)
at revision `81bdb339f6ea1b4ae13adfd2d44cb1047ccdc15b`. Download
`manifest/progress.json` and the `.json` and `.safetensors` files under
`data/<trace_id>/L131072/` for layers `06` and `10`. Keep the directory
structure. Raw data and generated traces can stay outside the repository.

From the repository root, with `pip install -e 'frontend[glm-trace]'`:

```sh
python3 frontend/tools/prepare_glm5_trace.py "$dataset" --context 131072 \
  --layers 6 10 --output /tmp/glm-128k.npz
python3 frontend/tools/audit_glm5_trace.py /tmp/glm-128k.npz --scores "$dataset"
python3 frontend/tools/generate_moe_trace.py --layers 6 7 8 9 --queries 256 \
  --distribution skewed --seed 42 --output /tmp/glm-moe.npz
```

Selections are INT32 arrays indexed by source layer, query position and
Top-K slot. IDs are zero-based absolute token positions within the request.
Scores are restricted to the valid causal interval; equal scores at the
cutoff select lower token IDs first. Each row stores the selected IDs in
ascending token order. This ordering belongs to the trace format; kernel
issue order comes from the workload IR. Query positions are recorded
separately from the request count. The source contains one prefill request,
with 256 captured query positions per sampled context. The archive records
the dataset revision and per-layer source hashes. The audit reports the
archive hash and can independently check every row against the raw scores.

Layers 7–9 use the Top-K IDs from layer 6 and retain their own MLA KV.
Layers 11–13 follow the same pattern with layer 10. The synthetic MoE archive
supplies unique expert IDs per query and normalized equal mixture weights.
Uniform and Zipf-like sampling change expert load, with independent seeded
random streams for each layer.

## Trace-driven Sparse MLA

The standalone program takes projected Q, historical KV and selections as
inputs. It counts the index tensor load, one indirect KV row load per
selection, split MLA math and the output combine. The timing schedule is a
GTSim reference schedule awaiting GPU microbenchmark calibration. Its raw
KV tensor uses 32-bit storage words to represent the requested MLA format.

```sh
python3 frontend/tools/bind_glm5_attention.py /tmp/glm-128k.npz --layer 6 \
  --layout packed_fp8 --sms 132 --output /tmp/glm-mla-params.json
PYTHONPATH=frontend/src python3 -m compile.run_text \
  frontend/asm/glm5/sparse_attention.progir --lib frontend/lib \
  --params /tmp/glm-mla-params.json
```

## Indexer scoring and Top-K

`dsa_attention.progir` adds index-key reads, weighted ReLU scoring, and Top-K
ahead of the same trace-driven MLA. Bind the workload with `--with-indexer`
at a full indexer layer. This input starts at projected Q, index Q and
index head weights.

The compact archive records a per-row scan count and candidate refinement
work estimated from the threshold score distribution for the
[SGLang legacy radix selector](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/aot/include/sgl_kernel/dsa/legacy_radix_topk.cuh).
The reference schedule accounts for coarse histogram/scan traffic,
overflow rescans, refinement work and the index write. Atomic contention
and exact device instruction timing still require calibration. Exact
selection IDs come from the independently audited offline Top-K.

## Ordered GLM blocks

The unified experiment runner can consume the same prepared archives. Set
`software: configs/software/glm5/indexshare_prefill.yaml` and supply the
archives under `inputs.attention_selection` and `inputs.expert_routing`, each
with `provider: trace` and a `path`. The runner labels these inputs as
`prefill_replay` and saves the resolved window and archive hashes.

Generate a single layer, layers 6–9, or layers 6–13 with
`generate_glm5_program.py`. For multi-layer runs the same simulator session
executes all launches. Each full indexer writes its own selection tensor,
and later layers in that group consume it while reading their own KV.

```sh
python3 frontend/tools/generate_moe_trace.py --layers 6 7 8 9 10 11 12 13 \
  --queries 256 --distribution uniform --seed 42 --output /tmp/glm-moe.npz
PYTHONPATH=frontend/src python3 frontend/tools/generate_glm5_program.py \
  /tmp/glm-128k.npz /tmp/glm-moe.npz --queries 2 --layers 4 \
  --layout packed_fp8 --sms 132 --out /tmp/glm-four-layer
PYTHONPATH=frontend/src python3 frontend/tools/audit_glm5_program.py \
  /tmp/glm-four-layer /tmp/glm-128k.npz
PYTHONPATH=frontend/src python3 frontend/tools/run_qwen_simulations.py \
  --source /tmp/glm-four-layer/indexshare_block.progir \
  --params /tmp/glm-four-layer/params.json --runner build/gtsim_program \
  --architecture configs/v0.1.0/h100-sxm.yaml \
  --memory configs/v0.1.0/memory_full_hbm-0F5M.yaml --out /tmp/glm-four-layer/run
```

The input window is a contiguous slice of one real prefill request. Main
KV and index keys generated in that window occupy independent mutable HBM
staging tensors for each relevant layer; the immutable history defaults to
HBM and can be placed in HBF with `--history-tier HBF`. The causal bounds
are carried into the indexer score and Top-K regions. The program manifest
records positions, layouts, input hashes, and the MoE trace seed and
distribution. Synthetic assignments determine the expert weight addresses
of the timing replay.

Layer weights are modeled in BF16. The audit reports total logical tensor
capacity by tier, as well as logical and padded instruction FLOPs. The
eight-layer program requires a larger abstract address space than a
physical 80-GiB H100. The H100 execution profile provides timing parameters
for that validation; it does not establish the capacity of a physical system.

To record per-query selector-to-use windows, pass
`--measure-memory-operation topk_out --measure-memory-operation kv_row`
to the streaming runner and run `report_glm5_selector_windows.py` with the
workload directory and resulting `result.json`. Each sample measures the
first history-page TMA issue in a query after the producing Top-K row
completed. For an IndexShare layer the producer is its earlier full
indexer layer. Run with `--pages` to save individual page timestamps for
comparison with controller misses.
## SGLang Hopper BF16 profile

`configs/software/glm5/sglang_hopper_bf16.yaml` selects the BF16 DSA
path for Layer 6. Use it with `decoder.pre_norm_residual` for decode or
select the same layer implementation with `glm5.trace_window` for prefill.
Decode accepts either `initial_context_length` or a list
`initial_context_lengths` with one value per request.

The layer parameters control the compute schedule.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `splits` | 0 | FA3 automatic Split-KV, with 1 requesting direct output and larger values setting the split ceiling |
| `tile`, `head_tile` | 64, 64 | Tokens and query heads in an attention tile |
| `stages` | 2 | Shared-memory pipeline depth |
| `runtime_tiles` | true | Select runtime work-tile claiming for decode |
| `score_tile`, `scan_tile` | 256, 1024 | Indexer scoring tile and Top-K scan tile |

The shared FA3 FlowIR uses packed dense TMA reads for ordinary attention
and warp-issued, indexed asynchronous reads for MLA. The sparse prefill
specialization uses one query and head tile per CTA, a direct epilogue,
and no scheduler-preparation launch. Decode can use the reusable
`attention_split_kv_reduce` kernel. Prepared split counts and trace
addresses are supplied by the frontend. The prepare launch models metadata
traffic and work, and the simulator claims the next work tile when its
current tile retires.
