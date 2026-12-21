# Persistent GEMM examples

Both examples use [gemm_persistent.flowir](../../../lib/linear/gemm_persistent.flowir).
`example.progir` accepts `M`, `N`, `K`, with overrides for `BM`, `BN`, `BK`,
`NUM_SMS`, and `SPLIT_K`. The default geometry is the original FP16 H100
reference, with a 128×256×64 tile, two stages, and `SPLIT_K=1`.
`two_gemms.progir` uses this schedule twice with different K dimensions.

Each work item is an output tile and one K slice. The grid contains
`min(NUM_SMS, work_items)` CTAs. CTA `i` processes work item
`i + wave * grid_size` and keeps its buffers and warps between waves.
`TASK_ORDER=[]` uses the default grouped-column tile order with consecutive K
slices. A permutation can override that order, as in the Q projection experiment.

`INPUT_DTYPE` selects FP16 or BF16. With `SPLIT_K=1` the GEMM writes directly to
the output. With `SPLIT_K>1` it writes a split-major FP32 tensor of shape
`(SPLIT_K * M, N)`. The program then launches
[gemm_split_reduce.flowir](../../../lib/linear/gemm_split_reduce.flowir)
to sum the partials in FP32 and cast the output. N must be divisible by BN,
and K must be divisible by `BK * SPLIT_K`. M may include a partial tile,
including the GEMV case `M=1`.

See the [frontend README](../../../README.md) for compilation and simulation.
