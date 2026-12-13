# GLM-5.2 HBFWeave initial comparison

## Setup

The replay uses GLM-5.2 layer 6 from the 131,072-token ModelScope prefill
trace. The four-query result covers positions 130816–130819 of one
request, with 2,048 selections per query. Main historical KV uses packed
FP8 at 656 bytes per token per layer. The complete DSA path uses a
separate 132-byte FP8 history entry per index key. All simulated times use
the GTSim H100 profile at 1.98 GHz.

All cases use five HBM stacks with the same HBM profile. Full-HBM keeps
history in HBM. Both HBF cases use the same cascaded FlashLab HBFSim
geometry with six stacks, 15 dies per stack, 32 planes per die, 4 KiB
pages and 4 µs sense latency. HBF-Naive uses the new online FIFO
controller with no KV cache. HBFWeave-Style uses Ready-plane scheduling
and a 208 MiB per-stack, 16-way KV page cache. The FIFO cache ablation has
the same cache with FIFO replacing Ready-plane. All HBF configurations
merge concurrent requests for the same page and disable prefetch. Index
keys bypass the KV cache. The 512 GB/s per-stack transfer model covers
decoded bytes sent to the host. The 50 ns and 640 GB/s cache timing models
the fast-memory access and fill.

## Sparse MLA

Only the sparse MLA kernel runs in this comparison. The selector inputs
are the offline Top-K IDs, so the table excludes selector and projection
time.

| Configuration | Cycles | Time at 1.98 GHz | Physical HBF senses | Mean arrival-to-sense |
|---|---:|---:|---:|---:|
| Full-HBM | 39,725 | 20.06 µs | — | — |
| HBF-Naive | 135,894 | 68.63 µs | 1,583 | 3.632 µs |
| HBF + cache + FIFO | 134,785 | 68.07 µs | 1,360 | 4.029 µs |
| HBFWeave-Style | 91,027 | 45.97 µs | 1,360 | 0.358 µs |

HBFWeave-Style takes 33.0% fewer cycles than HBF-Naive and 2.29× the
Full-HBM cycles. Adding the cache to FIFO saves 14.1% of NAND senses and
0.8% of cycles. With the cache held fixed, Ready-plane saves 32.5% of
cycles and leaves the sense count unchanged. Both cache configurations
report zero evictions. These runs start cold and cover one prefill group,
so there is no evidence here on the history-based replacement rule or
its decode hit rate. Arrival-to-sense is measured per physical NAND
operation and includes native command setup.

## Reproduction

Prepare the trace and MoE archive as described in
[the GLM workload guide](../../frontend/asm/glm5/README.md). The trace
archive used here has SHA-256
`f6522dc8dd782abd2f8f2ca91d2fdca8522b3af377650f599a77b39cabe8414b`.
The HBF implementation is in commit `7d7b527`. The initial Sparse MLA
results were recorded from the implementation working tree before this
commit. The subsequent complete DSA and HBF layer runs use the committed
implementation.

Set `trace`, `moe`, `runner` and `out` to local paths. Run from the GTSim
repository root with the frontend package and its trace dependencies
available.

```sh
for tier in HBM HBF; do
  python3 frontend/tools/generate_glm5_program.py "$trace" "$moe" \
    --layers 1 --queries 4 --layout packed_fp8 --history-tier "$tier" \
    --sms 132 --out "$out/$tier"
done
for case in full-hbm hbf-naive hbf-weave-fifo hbf-weave; do
  tier=HBF
  memory="configs/memconf/glm5/$case.yaml"
  if [ "$case" = full-hbm ]; then
    tier=HBM
    memory=configs/memconf/0F5M_channels.yaml
  fi
  python3 frontend/tools/run_qwen_simulations.py \
    --source "$out/$tier/one_block.progir" --params "$out/$tier/params.json" \
    --hbf-read-contexts "$out/$tier/hbf_read_contexts.json" \
    --runner "$runner" --architecture configs/v0.1.0/h100-sxm.yaml \
    --memory "$memory" --focus-launch l6_sparse_mla --out "$out/$case"
done
```

For the complete layer use `--queries 1` and omit `--focus-launch`. The
one-query layer uses the uniform MoE archive with seed 42. The runner
writes workload and simulator provenance alongside the per-kernel
cycle, memory, and cache reports.

For the four-query DSA comparison, bind the standalone DSA program and
set its staging boundary to the first replayed position. Q, index Q,
head weights, and the current query group’s KV and index keys are
provided as HBM inputs. The timing includes the score scan, Top-K,
sparse MLA, and combine. The simulator uses the audited IDs for indirect
KV accesses.

```sh
python3 frontend/tools/bind_glm5_attention.py "$trace" --layer 6 --queries 4 \
  --layout packed_fp8 --with-indexer --sms 132 --output "$out/dsa-params.json"
sed 's/static.let %STAGE_START = %CONTEXT/static.let %STAGE_START = 130816/' \
  frontend/asm/glm5/dsa_attention.progir > "$out/dsa-staged.progir"
printf '%s\n' '{"KV":"HBF","Keys":"HBF"}' > "$out/dsa-hbf-placements.json"
for case in full-hbm hbf-naive hbf-weave-fifo hbf-weave; do
  memory="configs/memconf/glm5/$case.yaml"
  if [ "$case" = full-hbm ]; then
    memory=configs/memconf/0F5M_channels.yaml
    set --
  else
    set -- --tensor-placements "$out/dsa-hbf-placements.json"
  fi
  python3 frontend/tools/run_qwen_simulations.py \
    --source "$out/dsa-staged.progir" --params "$out/dsa-params.json" \
    --runner "$runner" --architecture configs/v0.1.0/h100-sxm.yaml \
    --memory "$memory" "$@" --out "$out/dsa-$case"
done
```
