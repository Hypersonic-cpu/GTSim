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
