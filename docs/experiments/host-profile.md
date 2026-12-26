# Simulator host time

The C++ instrumentation is enabled by setting `GTSIM_HOST_PROFILE` to the
output JSON path. It samples one in 127 simulated cycles and records
exclusive host elapsed time inside the GPU tick and the memory-only
drain. Keep a separate output path per simulator process.

- Core/L1 covers the SM loop, including scheduling, subpartitions, TMA,
  SRAM and TMEM. Time spent in the timed L2 entry points is charged to L2.
- L2 covers request enqueue, cache processing and response handling.
- ICNT covers device links, memory routing and the per-cycle cluster NoC
  processing. SM-side forwarding outside these sections falls under
  Core/L1.
- HBM and HBF cover backend admission and progression separately.
- Other includes GPU-level completion dispatch and loop bookkeeping.

The percentages describe sampled simulator cycles. Process wall time
also includes graph construction, stream I/O and result reporting. GLM
wall time includes the Python frontend. The samples can include host
preemption, and timer overhead affects the smallest buckets most.

## Reproduce

Build the Release targets `gtsim_gemm`, `gtsim_fa3` and `gtsim_program`.
Use the H100 architecture with `memory_full_hbm-0F5M.yaml` from
`configs/v0.1.0` for 5M. Use
`configs/memconf/comparison/flashlab.yaml` for 1M4F. The profiles use
3,100 and 620 GB/s of HBM read bandwidth, respectively. The second
profile instantiates HBFSim and keeps weights, Main KV, Index Keys
and intermediates in HBM.

```sh
arch=configs/v0.1.0/h100-sxm.yaml
memory=configs/v0.1.0/memory_full_hbm-0F5M.yaml
GTSIM_HOST_PROFILE=gemm.profile.json /usr/bin/time -p \
  build/gtsim_gemm "$arch" --memory-config "$memory" 512 512 512
GTSIM_HOST_PROFILE=fa3.profile.json /usr/bin/time -p \
  build/gtsim_fa3 "$arch" --memory-config "$memory" 1 32 8 128 1024
GTSIM_HOST_PROFILE=q-a.profile.json /usr/bin/time -p \
  build/gtsim_gemm "$arch" --memory-config "$memory" 1 2048 6144 --dtype bf16
```

The GLM-5.2 Attention case is batch 1, Layer 6, 128K context, one
cold decode step and 32 kernels. Generate its YAML using the
[E1 Layer 6 command](glm5-e1.md#layer-6-attention) with
`--prepare-only`. In the generated `B4-b1.yaml`, set `placement: {}`
and point `hardware.memory` to the desired all-HBM profile above.
With the normal frontend Python dependencies, run:

```sh
GTSIM_HOST_PROFILE=attention.profile.json PYTHONPATH=frontend/src \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/time -p \
  python3 frontend/tools/run_experiment.py build/glm5-e1-attention/B4-b1.yaml \
  --runner build/gtsim_program --out build/attention-profile --progress
```

For the supplementary HBF-demand control, copy the 1M4F profile, set
`placement: gemm_b_hbf` and `hbf.flashlab_online_read.scheduler: ready_plane`.
Run the same BF16 `q_a`-shaped GEMM with the modified profile. The
reference GEMM uses its own tile schedule.

## Measured baseline

| Case | Wall, s | CPU, s | GPU cycles | Core / L1 | L2 | ICNT | HBM | HBF | Other | HBF reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attention-1m4f | 272.00 | 271.98 | 2,379,857 | 93.79% | 2.93% | 1.29% | 1.10% | 0.09% | 0.80% | 0 |
| attention-5m | 303.14 | 303.12 | 1,919,212 | 93.94% | 3.55% | 1.24% | 0.42% | 0.00% | 0.84% | 0 |
| fa3-1m4f | 5.27 | 5.26 | 52,605 | 94.11% | 2.52% | 1.01% | 0.86% | 0.06% | 1.44% | 0 |
| fa3-5m | 3.16 | 3.15 | 27,081 | 94.96% | 2.87% | 1.01% | 0.34% | 0.00% | 0.82% | 0 |
| gemm-1m4f | 1.39 | 1.38 | 20,991 | 95.75% | 1.43% | 1.18% | 0.91% | 0.08% | 0.64% | 0 |
| gemm-5m | 0.89 | 0.88 | 13,169 | 95.94% | 1.65% | 1.09% | 0.45% | 0.00% | 0.87% | 0 |
| glm-q-a-1m4f | 9.45 | 9.44 | 141,437 | 94.41% | 1.98% | 1.37% | 1.40% | 0.07% | 0.77% | 0 |
| glm-q-a-5m | 7.64 | 7.63 | 107,595 | 95.45% | 2.01% | 1.34% | 0.45% | 0.00% | 0.76% | 0 |
| glm-q-a-hbf-demand | 47.51 | 47.50 | 1,033,445 | 97.99% | 0.40% | 0.57% | 0.12% | 0.64% | 0.29% | 196,608 |

These are single Release runs on an AMD Ryzen Threadripper PRO 5995WX
host. Each job was pinned to a distinct physical core. OpenBLAS and OMP
were limited to one thread. Ramulator2 was disabled in the build. The
benchmark used the profiling changes from `2be92b1` before formatting.

In both full Attention runs, all 55 tensors were allocated in HBM, and
both runs recorded 2,887,946 HBM read completions. The 5M frontend and
runner used 187.8 and 114.6 CPU seconds, respectively. In 1M4F they used
141.8 and 129.8 CPU seconds. The two wall times reflect this frontend
variation. The 1M4F Attention run has 24% more simulated GPU cycles and
13% more runner CPU time in this trial.

The HBF-demand GEMM issued 196,608 HBF reads totaling 24 MiB. Compared
with the matching 1M4F all-HBM GEMM, it ran 7.31 times as many simulated
cycles and took 5.03 times as long on the host. Within that run, the HBF
backend accounted for 0.64% of sampled time and the core loop for 98.0%.

The GPU loop visits every SM each cycle. Across the two Attention runs,
the per-kernel active spans covered 31–40% of available SM-cycles.
The KV projection, Index Key projection and Indexer head-weight
projection used 9, 2 and 1 of the 132 SMs, respectively. These
measurements motivate checking idle SM and subpartition work before
parallelizing the core loop. End-to-end Attention also has a large
Python graph-production cost.

## Parallel core execution

Build with `GTSIM_ENABLE_OPENMP=ON` and an OpenMP-capable C++ toolchain.
The simulator defaults to one host thread. Set `GTSIM_CORE_THREADS`
to the desired upper bound and pin the OpenMP team to physical cores
for timing comparisons.

```sh
GTSIM_CORE_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close \
  /usr/bin/time -p build/gtsim_gemm configs/v0.1.0/h100-sxm.yaml \
  --memory-config configs/v0.1.0/memory_full_hbm-0F5M.yaml 2048 2048 2048
```

TMA admissions into L2 are evaluated in the original SM order. OpenMP
runs the local steps after those admissions. Each SM still processes
local completions and observes TMA completions at the original point
in its step. The GPU uses at least four assigned SMs per worker and
skips unassigned SMs when there is no NoC. Graphs with cross-SM
dependencies, NoC, legacy L2 pipeline operations, TCGEN05 MMA, or
active prefetch observers use serial stepping. In a parallel profile,
Core/L1 includes host synchronization and worker wait time.

### Wall-clock comparison

Times are single pinned Release runs on the same host. The standalone
DAG outputs, including simulated cycles and memory statistics, matched
the baseline byte for byte. The runs below used
`OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=active` for OpenMP.

| Workload | Before, s | New, 1 thread | New, 2 threads | New, 4 threads | New, 8 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| GEMM 512³, 5M | 0.63 | 0.25 | 0.16 | 0.16 | 0.16 |
| GEMM 2048³, 5M | 16.47 | 16.32 | 11.18 | 7.30 | 5.00 |
| FA3 1×32/8, Q128 KV1024, 5M | 2.32 | 1.34 | 0.91 | 0.76 | 0.63 |
| FA3 1×32/8, Q512 KV2048, 1M4F | 17.32 | 17.00 | 12.42 | 10.29 | 8.56 |
| GLM `q_a`-shaped GEMM, HBF weights | 49.16 | 3.44 | 3.70 | 3.66 | 3.60 |

On the full batch-1 Layer 6 Attention comparison with 1M4F and all
tensors in HBM, the complete simulator timing payload matched the
original run, including all 32 kernels, memory statistics and tensor
placement. Each run finished at 2,379,857 simulated GPU cycles. The
original profiled run took 272.00 s wall time. The new one-thread run
took 234.81 s. Four threads with active OpenMP waiting took 192.60 s
wall time and 728.44 CPU seconds across the frontend and runner.
The one-thread run used 234.79 CPU seconds. The choice of waiting
policy matters when concurrent jobs share the host.

With GNU libgomp and the same four-thread settings, adding
`GOMP_SPINCOUNT=1000` took 196.20 s wall time and 287.14 CPU seconds.
The timing payload again matched exactly. Use this setting for mixed
Python/C++ runs on a shared host if the small wall-time tradeoff is
acceptable.

## Frontend expansion and encoding

A Python profile of GLM `q_a` and `index_score` put dependency
resolution and concrete static-expression folding ahead of JSON
encoding. The frontend now caches bounded expression evaluators,
stores fewer fields in CTA-local dependency events, and reuses each
encoded instruction when assembling its JSON frame. It tracks TMA loads
for prefetch windows only when an eligible window can use them. The
socket still sends one kernel at a time, with instruction batches
bounded by 512 records and the smaller of 256 KiB and the transport
frame limit. The changes use one Python process.

| 1M4F GLM-5.2 Attention, batch 1 | Before | After |
| --- | ---: | ---: |
| End-to-end wall time | 196.20 s | 129.58 s |
| Python CPU time in the streaming run | 149.99 s | 91.52 s |
| Python peak RSS | 97.56 MiB | 43.73 MiB |
| C++ runner peak RSS | 2.84 GiB | 2.84 GiB |

These are single runs with the same 128K trace, all-HBM tensor
placement, a four-thread C++ limit, and GNU libgomp with
`GOMP_SPINCOUNT=1000`. Peak RSS is per process. The full timing payload,
including 32 kernel records, memory and link traffic, matched exactly
at 2,379,857 simulated cycles.

An isolated producer run streamed 533 MiB into a checksum sink. All 32
per-kernel byte streams matched. CPU time inside kernel emission fell
from 187.71 s to 96.20 s.

## Corrected all-HBM and 4F1M placement sweep

Both packages run the same GLM-5.2 Layer 6 Attention DAG with batch 1,
a 128K history, one cold decode step and 32 kernels. The all-HBM
baseline uses the existing 5M Simple HBM profile at 3,100 GB/s. The
4F1M case uses the E1 B4 profile with the 96 MiB cache budget per HBF
stack, four striped FlashLab HBFSim stacks and the 620 GB/s HBM stack.
Weights and committed Main KV and Index Keys are placed in HBF.
Intermediates and current-token KV and Index Key appends are in HBM.

The three implementations are the original runner at `2be92b1`, the
optimized C++ runner with the original Python frontend, and that runner
with the optimized Python frontend at `f5a9cbc`. The original frontend
is identical to the one at `53f0d8b`. All C++ runs include the same
host-time instrumentation. The original is serial. Both optimized
implementations are tested at C++ thread limits 1, 4, 8 and 16. The
Python frontend and its math libraries use one thread. The runs use
GNU libgomp, `OMP_PLACES=cores`, `OMP_PROC_BIND=close`,
`OMP_WAIT_POLICY=active` and `GOMP_SPINCOUNT=1000`. Both optimized
versions in a thread lane use the same CPU affinity. Lanes used
different physical cores on the shared host.

End-to-end wall time is measured around the complete experiment
command. Speedups use the original wall time for the same placement.
The `Frontend` bucket counts C++ wall time in blocking socket reads
after a nonblocking probe found no available data. Frontend work done
while C++ receives and parses an earlier batch can overlap. GPU
simulation starts after the complete kernel arrives. The simulation
bucket is timed separately, and its breakdown uses the relative
component samples to apportion that bucket. Other host time includes
active stream decoding, graph construction, setup and reporting.
The end-to-end breakdown adds wall-time buckets and does not add the
two processes' CPU times.

### End-to-end results

The values are seconds. Other includes the sampled simulation residual
and host time outside the simulation and frontend wait buckets. Speedup
is relative to the original result in the same placement. Each row is
one pinned run on the shared host.

| Package | Version | C++ threads | E2E | Frontend | Core/L1 | L2 | ICNT | HBM | HBF | Other | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5M all HBM | Original | 1 | 256.52 | 145.59 | 87.89 | 4.62 | 1.32 | 0.54 | 0.00 | 16.55 | 1.00× |
| 5M all HBM | C++ optimized | 1 | 213.71 | 135.58 | 58.63 | 3.40 | 1.31 | 0.40 | 0.00 | 14.40 | 1.20× |
| 5M all HBM | C++ optimized | 4 | 186.58 | 146.00 | 17.99 | 3.40 | 0.99 | 0.34 | 0.00 | 17.86 | 1.37× |
| 5M all HBM | C++ optimized | 8 | 171.75 | 136.37 | 15.44 | 2.28 | 0.76 | 0.24 | 0.00 | 16.65 | 1.49× |
| 5M all HBM | C++ optimized | 16 | 171.01 | 136.51 | 15.37 | 2.48 | 0.90 | 0.25 | 0.00 | 15.50 | 1.50× |
| 5M all HBM | C++ and Python optimized | 1 | 162.82 | 84.96 | 56.90 | 4.00 | 1.43 | 0.45 | 0.00 | 15.07 | 1.58× |
| 5M all HBM | C++ and Python optimized | 4 | 131.19 | 85.65 | 21.87 | 4.16 | 1.26 | 0.43 | 0.00 | 17.82 | 1.96× |
| 5M all HBM | C++ and Python optimized | 8 | 118.32 | 82.86 | 15.30 | 2.42 | 0.79 | 0.24 | 0.00 | 16.71 | 2.17× |
| 5M all HBM | C++ and Python optimized | 16 | 121.84 | 87.19 | 16.03 | 2.60 | 1.01 | 0.27 | 0.00 | 14.75 | 2.11× |
| 4F1M | Original | 1 | 908.38 | 138.55 | 735.43 | 5.69 | 4.29 | 0.88 | 4.80 | 18.74 | 1.00× |
| 4F1M | C++ optimized | 1 | 594.57 | 144.54 | 419.11 | 6.28 | 4.30 | 0.78 | 4.55 | 15.01 | 1.53× |
| 4F1M | C++ optimized | 4 | 244.35 | 137.04 | 79.96 | 3.47 | 3.12 | 0.46 | 2.82 | 17.48 | 3.72× |
| 4F1M | C++ optimized | 8 | 269.80 | 139.34 | 93.20 | 6.51 | 4.96 | 0.59 | 4.77 | 20.44 | 3.37× |
| 4F1M | C++ optimized | 16 | 227.98 | 135.05 | 64.28 | 4.49 | 3.46 | 0.46 | 3.29 | 16.95 | 3.98× |
| 4F1M | C++ and Python optimized | 1 | 532.38 | 84.64 | 418.60 | 4.82 | 3.76 | 0.78 | 4.16 | 15.63 | 1.71× |
| 4F1M | C++ and Python optimized | 4 | 187.09 | 85.63 | 74.64 | 3.70 | 3.27 | 0.45 | 2.97 | 16.44 | 4.86× |
| 4F1M | C++ and Python optimized | 8 | 194.13 | 83.56 | 77.75 | 5.56 | 3.35 | 0.45 | 3.69 | 19.75 | 4.68× |
| 4F1M | C++ and Python optimized | 16 | 169.59 | 83.47 | 60.63 | 3.21 | 2.94 | 0.45 | 2.56 | 16.32 | 5.36× |

The complete simulated timing payload matched across all nine runs
within each placement. The 5M runs finished in 1,919,212 cycles
and read 369,657,088 bytes from HBM. The 4F1M runs finished in
15,941,852 cycles and read 367,563,776 bytes from HBF and 2,093,312
bytes from HBM. There were no physical HBF writes. All 16 HBF
allocations were weights, committed Main KV or committed Index Keys.
The remaining 39 allocations were in HBM.

The fastest 5M run used eight C++ threads. Its wall time was 118.32 s,
with 82.86 s of frontend wait and 19.45 s of simulation. The fastest
4F1M run used sixteen threads and finished in 169.59 s, with
83.47 s of frontend wait and 72.12 s of simulation. Compared with
four threads in 4F1M, sixteen saved 17.50 s of wall time and consumed
1,014.88 CPU seconds across the process tree, up from 420.54 CPU
seconds. Four threads offer lower CPU cost for concurrent sweeps.

Across the optimized-Python runs, the frontend stayed below 45 MiB
peak RSS. The C++ runner was about 2.84 GiB for 5M and 3.00 GiB for
4F1M. These RSS measurements are per process.

## CTA template replay and parallel expansion

CTA template replay is enabled by default. Regular grids with one
outer iteration per CTA can reuse a template when the loop bounds,
operation parameters, shapes and dependency rules match. Replay binds
CTA-specific coordinates, checks shifted memory bounds and rebases the
relative node and warp identifiers.

For persistent CTAs the producer captures consecutive waves together.
It replays a group only when the active outer coordinates and control
parameters match. Each wave binds its own tile offsets and extents. Node
IDs remain relative to the start of the CTA to preserve cross-wave edges.
The cache holds up to two groups of at most 64 waves and 65,536 instructions
each, with a 16,384 instruction limit per wave. A single-wave grid uses one
template. Unsupported expressions and oversized groups retain the regular
expansion path.

Set `GTSIM_CTA_WORKERS=2` to allow two Python expansion processes.
The parent consumes results in CTA order and keeps at most one pending
task per worker. Workers expand each CTA with its own event index.
Template replay takes priority when both options are enabled.

Use `GTSIM_CTA_REUSE=0 GTSIM_CTA_WORKERS=1` for the reference path,
`GTSIM_CTA_REUSE=1 GTSIM_CTA_WORKERS=1` for replay,
`GTSIM_CTA_REUSE=0 GTSIM_CTA_WORKERS=2` for two workers, and
`GTSIM_CTA_REUSE=1 GTSIM_CTA_WORKERS=2` for both. The result JSON
reports the parent Python CPU time, worker CPU time and C++ CPU time
separately. Peak RSS fields describe individual processes.

The following runs use the same Layer 6 input and C++ binary from the
placement sweep. Each placement ran all four modes sequentially on the
same CPU affinity. The C++ thread limits were eight for all-HBM and four
for 4F1M. Values are seconds. Speedup uses end-to-end wall time.

| CTA expansion | All HBM E2E | Speedup | All HBM frontend wait | 4F1M E2E | Speedup | 4F1M frontend wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 117.84 | 1.00× | 83.38 | 187.94 | 1.00× | 83.27 |
| Template replay | 47.60 | 2.48× | 13.85 | 143.69 | 1.31× | 13.35 |
| Two workers | 79.03 | 1.49× | 44.59 | 157.79 | 1.19× | 44.30 |
| Both enabled | 45.43 | 2.59× | 12.62 | 119.56 | 1.57× | 13.55 |

Replay covered 16 of the 32 launches in the all-HBM stream. With replay
disabled, seven launches used the worker pool. The combined configuration
selected replay for the expensive GEMMs, and the worker pool produced no
additional speedup for this input. The small differences between the
replay and combined runs reflect host wall-time variation. In 4F1M,
the timed C++ simulation loop took 115.49 s with replay and 91.78 s
with both options enabled, while frontend wait was about 13 s in both.

The 32 instruction streams matched the reference byte for byte, and
the full timing payload and memory traffic matched across all four
modes for each placement. Two workers used about 44–46 MiB peak RSS per
largest worker, with about 60–63 MiB for the parent. The replay parent
stayed below 55 MiB. The C++ runner stayed near 2.84 GiB for all-HBM
and 3.00 GiB for 4F1M.

## Full layer decode with persistent CTAs

These single runs compare aa72174 with multi-wave replay and compact
graph storage on the same H100 FullHBM profile. Each run used one synthetic
GLM-5 decode step at layer 6, 8,192 context tokens, selection seed 42,
routing seed 43, and the same tuned GEMM schedules. Both versions used
host profiling, kernel boundary memory snapshots and Python CPU sampling.
The worker limit was four, with eight GTSim core threads. Replay covered
the expensive kernels and the optimized runs used zero worker CPU seconds.

| Batch | Wall time (s) | Frontend wait (s) | Simulation (s) | Runner peak RSS (GiB) | GPU cycles |
|---|---:|---:|---:|---:|---:|
| 1 baseline | 169.23 | 110.45 | 39.32 | 1.73 | 829,252 |
| 1 optimized | 70.47 | 21.75 | 38.56 | 0.75 | 829,252 |
| 8 baseline | 919.30 | 671.63 | 184.77 | 8.34 | 3,433,974 |
| 8 optimized | 330.31 | 117.29 | 182.79 | 4.37 | 3,433,974 |

Both timing payloads and prefetch statistics matched their respective
baselines. The batch 8 Python parent grew from 71 to 142 MiB peak RSS.
The C++ runner stores contiguous instruction IDs in blocks, shares the
graph index across SMs, packs outgoing edges in dependency order and
allocates warp ready queues on demand. At the largest kernel, the
allocator reported 4,432 MiB in use after simulation, down from 8,507 MiB.
