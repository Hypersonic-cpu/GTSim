# Run Experiment 004

From the repository root, build the streaming simulator and install the
plotting and numerical-test dependencies in a Python environment.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
python3 -m venv /tmp/gtsim-exp004
/tmp/gtsim-exp004/bin/python -m pip install matplotlib numpy
PYTHONPATH=frontend/src /tmp/gtsim-exp004/bin/python frontend/tests/test_attention_dataflow.py -v
/tmp/gtsim-exp004/bin/python -u scripts/experiments/sweep_attention_dataflow.py
python3 scripts/experiments/audit_attention_dataflow.py
```

The default output is `validation/results/004-attn-fusion-BWshaping/`.
Use `--output` for an independent run and `--cpu-budget` to lower the CPU
ceiling. The scheduler validates saved result fingerprints before reuse.
The model dimensions come from `qwen3-235b-a22b-b1.json` by default.
The default sweep covers 10K and 100K. `--contexts` selects other cached
lengths. Each invocation attends to the cached prefix plus the current token.
`--report-only` rebuilds the tables and figures from existing measurements.

The logical workload consists of `attention_dataflow.progir` and
`qwen_decode_attention.algoir`. The lowerer uses the SM90 packed GQA schedules
as templates. It can keep scaled scores in registers or generate an HBM
score tensor and separate QK and AV launches. Split-KV keeps online
`(m,l,o)` state, emits `(o/l,m+log(l))`, and merges with stable
log-sum-exp weighting. Unsplit candidates write the final output directly.

The temporal search independently sets K and V stage lifetimes and schedules
V loads with no producer dependency, after QK issue, or after probability
generation. Explicit HBF prefetch uses the grouped HBFine SRAM path with one
producer CTA per SM. Other HBF prefetch mappings appear as unsupported in the
candidate results. The placement sweep assumes a static, read-only KV cache
snapshot. No online HBF cache installation or migration is modeled.

Each successful case records its configuration, both lowered IRs, actual
TMA tensor access counts, memory traffic, stage timings and HBM/HBF bandwidth
bins. The final report compares the baseline, tiling-only, scheduling-only,
and full DSE curves and links representative measured timelines.
The audit checks the requested case identities, emitted K/V and score byte
coverage, static tier routing, resource limits, and output completion cycles.
