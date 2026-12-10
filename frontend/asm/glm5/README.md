# GLM-5.2 workload inputs

`model.json` records the dimensions and per-layer indexer pattern from a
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
