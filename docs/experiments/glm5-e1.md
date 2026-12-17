# GLM-5.2 E1 · Decode bottleneck breakdown

This experiment measures one block of GLM-5.2 layers 6–9 under static batched decode. Layer 6 computes the scores and selects the Top-K. Layers 7–9 share the selection and read their own Main KV. Each layer includes attention projections and MoE. Each request advances one token per step. BF16 weights and activations stay in HBM, along with live KV and index-key appends. The read-only history uses packed FP8 Main KV and FP8 index keys. This is a four-layer mechanism study with a 128 GiB abstract HBM address space at the timing of one HBM stack.

## Run

Run from the repository root with a built `gtsim_program` and the frontend's Python trace dependencies. Supply a layer-6 radix characterization archive with `metadata`, `ids`, `starts`, `ends`, `overflow`, and `reads`. The local experiment uses `HBF-Special/experiments/dsa-topk/results/raw/radix/L131072/layer_06.npz`. The runner records the upstream trace metadata and SHA-256. The archive contains 256 query positions from one GLM-5.2 prefill request.

```sh
PYTHONPATH=frontend/src python3 frontend/tools/run_glm5_e1.py \
  --trace "$GLM_LAYER6_ARCHIVE" --runner build/gtsim_program \
  --out build/glm5-e1 --oracles --jobs 4

PYTHONPATH=frontend/src python3 frontend/tools/run_glm5_e1.py \
  --trace "$GLM_LAYER6_ARCHIVE" --runner build/gtsim_program \
  --out build/glm5-e1-low-overlap --variants B3 B4 --batches 32 \
  --reduced-overlap --jobs 2

PYTHONPATH=frontend/src python3 frontend/tools/report_glm5_e1.py build/glm5-e1 \
  --figure build/glm5-e1/breakdown.svg
PYTHONPATH=frontend/src python3 frontend/tools/report_glm5_e1.py build/glm5-e1-low-overlap
```

The plot uses Matplotlib. Both reports write `breakdown.json` with per-step cycles, launch/device breakdown, throughput, observed token/page overlap and HBF counters. `--prepare-only` writes the generated experiment YAML and inputs without running the simulator.

After a matrix exits, rerun its original command with `--resume` to retain completed cases with matching inputs and execution provenance. Use a separate output directory when changing the experiment.

### Four HBF stacks and one HBM stack

Run the same 128K decode block with the five-stack package comparison:

```sh
PYTHONPATH=frontend/src python3 frontend/tools/run_glm5_e1.py \
  --trace "$GLM_LAYER6_ARCHIVE" --runner build/experiment-platform/gtsim_program \
  --out build/e1-4f1m-128k-striped --package 4f1m --batches 1 8 \
  --variants B4 B0 B1 B2 B3 --cache-mib-per-stack 96 --oracles --jobs 14 --resume
```

B0 uses five channelized 16 GiB HBM stacks at 3,100 GB/s aggregate read
bandwidth. B1–B4 use four FlashLab HBF stacks and one channelized 16 GiB
HBM stack at 620 GB/s. The HBF image contains BF16 weights and the FP8
history. Demand weight reads go to HBF. Activations, scores and live
appends use HBM. The three B4 oracles run at both batch sizes.

All four HBF cases stripe adjacent 4 KiB pages across all stacks, then
dies, then planes. B2 adds Ready-plane scheduling to B1. The legacy
Index Key permutation assigned 96 adjacent pages to one stack and die
before switching. The 4F1M profile leaves that permutation disabled so a
256-key score tile can draw on all four stacks. The report includes
measured HBF plane-busy time per stack, grouped by Indexer, Sparse MLA
and other kernels.

The optional B3/B4 page cache resides in the FlashLab controller model.
The command above allocates 96 MiB per HBF stack as an experimental setting.
B1/B2 have zero page cache. HBF has eight dies per stack, 96 planes per die,
4 KiB pages, a 4 µs sense latency and a 768 GB/s read transfer limit per
stack. The online FlashLab adapter uses a static read-only image. The
measured steps keep their appends in HBM throughout and use demand weight
reads. NAND program, KV writeback and HBM weight prefetch require separate
modeling.

| Case | Policy |
| --- | --- |
| B0 | Place all tensors in HBM. The legacy profile uses one abstract HBM stack and the 4F1M comparison uses five HBM stacks. |
| B1 | Place history in FlashLab HBF. Demand FIFO, cache off. |
| B2 | Enable Ready-plane scheduling. The legacy package also permutes complete rows within the Index Key allocation across groups of 96 planes. |
| B3 | Add HBFWeave-lite admission and a configurable per-stack page cache (24 MiB by default, 96 MiB in the 4F1M command above). |
| B4 | Add SparseHBF-lite layer lookahead under the same cache budget. |

The cache proxy uses FlashLab’s 50 ns read latency and 640 GB/s per-stack bandwidth. Its data reads and flash reads both use the per-stack egress link.

Each batch uses the same seed and a nested subset of disjoint eight-row windows. A window supplies Top-K IDs and the modeled selector cost for a synthetic request with independent physical KV and index-key storage. Row-level cost uses two coarse scans and the archived refinement reads, or six scans for stash overflow. MoE routes use a separate synthetic seed. The reduced-overlap case replaces half of each step's repeated token IDs with causal IDs outside the previous selection. This changes the gather inputs while holding Indexer/Top-K workload and MoE routes fixed. The source rows do not establish actual autoregressive reuse or independence between real requests.

The breakdown uses the simulator's explicit dependency path inside the fused Indexer Score and Sparse MLA kernels to attribute exposed key and KV loads. Their remaining device time includes compute and unattributed scheduling/resource stalls. Kernel spans and launch/drain gaps sum to the step time. Report the first two steps separately and average steps 2–7 for the main comparison. The HBF histories are read-only. The report verifies zero physical HBF write traffic and records zero NAND program stall. Erase and GC are outside this experiment.

On top of B4, the read Oracles replace historical reads of just one tensor role with zero-service barriers. They preserve the instruction's dependencies and retain scheduler granularity and HBM append reads. The Top-K Oracle retains the launch boundary and makes the offline exact selection available without selector device work. These perturbations can change scheduling and cache traffic, so the latency deltas should be read as system-level sensitivity.

### Layer 6 Attention

Run just the first decode step through the attention residual. This uses the
first row of the same eight-step trace window as the full E1 case.

```sh
PYTHONPATH=frontend/src python3 frontend/tools/run_glm5_e1.py \
  --trace "$GLM_LAYER6_ARCHIVE" --runner build/gtsim_program \
  --out build/glm5-e1-attention --package 4f1m --attention-only \
  --variants B4 --batches 1 --cache-mib-per-stack 96
```

## Bandwidth sanity check

For the seed-42 input windows and seed-43 uniform router, the measured-step input records activate an average of 32, 228.8 and 651.3 distinct layer/expert pairs at batch 1, 8 and 32. Reading each active routed expert's three BF16 matrices once costs approximately 2.42, 17.28 and 49.17 GB per step. At the fixed 620 GB/s HBM rate, this corresponds to 3.90, 27.86 and 79.31 ms of HBM service if the weights come from HBM. These estimates exclude shared experts, projections and overlap, and help check the simulated weight traffic and interpret end-to-end Oracle gains.

## Preliminary first-layer measurement

Batch 1, cold step 0, through the layer-6 attention residual. This prefix
includes projection, scoring, selection and sparse attention. FFN, the
IndexShare layers and the warmed steps remain outside this measurement.

| Case | Prefix time (ms) |
| --- | ---: |
| B0 | 1.202 |
| B1 | 1.280 |
| B2 | 1.276 |
| B3 | 1.276 |
| B4 | 1.280 |
| B4 with Ideal Indexer Read | 1.201 |
| B4 with Ideal Top-K | 1.017 |
| B4 with Ideal Main KV Read | 1.255 |

Removing Top-K device work reduced this prefix by 20.6%. The Indexer Read
and Main KV Read Oracles reduced it by 6.2% and 2.0%, respectively. This
prefix reproduced cycle-for-cycle across all eight batch-1 cases after the
HBM capacity fix. The four-layer matrix is needed to measure end-to-end
bottlenecks and the cache and lookahead effects across batch sizes.

The first batch-1 row uses the six-scan stash-overflow path. Top-K takes
521,300 cycles (0.263 ms) in all five ordinary cases. The other seven rows in
this batch use two coarse scans plus refinement, so the cold step's Oracle
ranking may overstate Top-K savings across the measured steps. The
non-Oracle kernel spans below include their launch and drain times.

| Case | Indexer score (cycles) | Top-K (cycles) | Sparse MLA (cycles) |
| --- | ---: | ---: | ---: |
| B0 | 67,587 | 521,300 | 41,084 |
| B1 | 168,768 | 521,300 | 94,960 |
| B2 | 176,719 | 521,300 | 78,865 |
| B3 | 176,719 | 521,300 | 79,327 |
| B4 | 176,719 | 521,300 | 86,196 |

B2 lowered cold Sparse MLA latency by 16.9% relative to B1 while its
Indexer score kernel took 4.7% longer. B4's Sparse MLA took 8.7% longer
than B3's on the same cold row. To evaluate the lookahead tradeoff, compare
this cost with the later layers' gather times and the warmed-step totals.

### Batch 8 on the same cold prefix

| Case | Attention prefix (ms) | Indexer score (cycles) | Top-K (cycles) | Sparse MLA (cycles) |
| --- | ---: | ---: | ---: | ---: |
| B0 | 1.613 | 467,269 | 552,703 | 99,423 |
| B1 | 2.203 | 1,222,343 | 552,703 | 512,916 |
| B2 | 2.199 | 1,558,186 | 552,703 | 169,007 |
| B3 | 2.198 | 1,558,186 | 552,703 | 166,469 |
| B4 | 2.215 | 1,558,186 | 552,703 | 200,007 |

At batch 8, B2 removed 343,909 Sparse MLA cycles relative to B1, while the
Indexer score kernel gained 335,843 cycles. The combined policy reduced
this prefix by 0.18%. Within B4, the Indexer score kernel took 2.82 times
the Top-K kernel's time. The Indexer score span includes memory, compute
and scheduling stalls, so its span alone cannot determine the Ideal
Indexer Read Oracle's end-to-end benefit.

The selector mix changes with batch size. In measured steps 2–7, the
source inputs contain at least one six-scan overflow row in 0 of 6 steps
at batch 1, 3 of 6 at batch 8, and all 6 at batch 32. Thus the warm
batch-1 case removes this cold-path outlier, while the larger batches
can still have an overflow row on the batched Top-K kernel's completion
path. The counts describe the input trace. The timed kernel is needed to
determine the effect on latency.

### Batch 1 through the first full layer

| Case | Layer 6 (ms) | After Attention residual (ms) | Layer 7 Attention prefix (ms) |
| --- | ---: | ---: | ---: |
| B0 | 2.546 | 1.344 | 0.705 |
| B1 | 2.624 | 1.344 | 0.732 |
| B2 | 2.620 | 1.344 | 0.724 |
| B3 | 2.620 | 1.344 | 0.724 |
| B4 | 2.624 | 1.344 | 0.707 |
| B4 with Ideal Indexer Read | 2.545 | 1.344 | 0.707 |
| B4 with Ideal Top-K | 2.361 | 1.344 | 0.707 |
| B4 with Ideal Main KV Read | 2.599 | 1.344 | 0.703 |

The post-Attention work, including the MoE, accounts for 51.2% of B4's
first full layer. The three Oracles reduce the full layer latency by
3.0% for Indexer Read, 10.0% for Top-K, and 1.0% for Main KV Read. This
is the cold indexer layer. The following IndexShare layers reuse its
selection and run their own MoE.

B4 takes 6,869 more cycles than B3 through layer 6 and saves 34,483
cycles in layer 7 Attention. In this cold prefix, the successor-layer
gain more than repays the launch-layer overhead, for a net gain of
27,614 cycles (0.014 ms).

Through launch 96 (`s0_l8_fold_heads`), which includes layers 6 and 7
and part of layer 8 Attention, B4 takes 10,048,800 cycles versus
10,109,427 in B1, a 0.60% reduction. The Oracle reductions over B4 at
this same boundary are 5.19% for Top-K, 1.56% for Indexer Read and
1.06% for Main KV Read. Top-K removes the same 521,300 cycles as at
the end of layer 6. Its relative gain falls as layers that reuse the
selection and run their own MoE enter the measurement.

The cold Sparse MLA kernels at layers 6, 7 and 8 take 86,196,
44,844 and 85,262 cycles in B4. In B3 they each take 79,327 cycles.
The three-kernel total falls by 21,679 cycles (9.1%) in B4. The
layer-7 gain is concentrated in a single successor while layers 6
and 8 each incur a cost. This is a per-layer effect within one cold
step. The warmed-step prefetch counters and complete step timings
are needed to assess sustained benefit.

At launch 128 (`s0_l9_value_up`), B4 takes 14,107,620 cycles, a
0.78% reduction relative to B1. The Top-K Oracle still removes 521,300
cycles, now 3.70% of the cumulative latency. The Indexer Read and
Main KV Read Oracles reduce this prefix by 1.11% and 0.82%. This
boundary excludes the remaining layer-9 launches, including its MoE.
