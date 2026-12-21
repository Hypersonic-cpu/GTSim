# Reproducing TileLens in GTSim

Reproduce **4 KiB tile-major weight reads, page-aware L2, and adaptive K-stride prefetching** together. Tile-major cuts the number of pages each compute tile waits for. Prefetching keeps enough useful pages in flight after the layout removes incidental lookahead from row-major overfetch. TileLens v2 reports **1.10× HBM-only** for a full decode step at 5 µs with adaptive prefetching and **within 3% of HBM-only** for the Llama-70B batch-64 gate/up projection. [TileLens v2, §§V–VI](https://arxiv.org/pdf/2607.04031v2)

## 1. Pack weights into 4 KiB memory tiles

- Place read-only weights in HBF and activations, outputs, and KV in HBM. Start with the FP16 memory tile of **64 K × 32 N**. Align each allocation to 4 KiB and pad incompatible matrix extents. For grouped GEMM, pack each expert matrix independently.
- For logical `W[K,N]`, use the paper's column-major tile order and column-major order within each tile. With tile shape `(a,b)`, padded leading dimension `Kp`, and element size `s`, the byte offset is

  ```text
  ((n // b) * (Kp // a) + k // a) * 4096 + ((n % b) * a + k % a) * s
  ```

- Keep the memory tile fixed per tensor. Choose compute tiles and Split-K boundaries that consume whole pages where possible. A compute tile can span several pages and a TMA sub-load can cover part of a page. Measure the overfetch at narrow or edge tiles. (§3, Fig. 7)

## 2. Translate TMA source addresses before L2

- Reuse `TileMajorLayout` and the cache address path in `include/memory/cache.h`. Extend the full-height, line-aligned fast path to handle TMA sub-loads and tails. Generate the physical line and page sets before coalescing. Keep the logical GEMM, shared-memory destination, and compute dependencies intact.
- Use the address equation as the timing simulator's functional model of TileLens-HW. Its descriptor carries `(a,b)` and the leading stride. Check equivalent multidimensional tensor views, the aligned case, and a contiguous TMA extent smaller than the memory tile. The paper leaves the remap latency uncharged. CuTe code generation and RTL are follow-up work. (§4, Figs. 9–12)

## 3. Add mixed-granularity L2 misses and fills

- Keep 128 B HBM MSHRs and a separate 4 KiB HBF demand partition. Track speculative requests in the controller and promote a pending prefetch when demand joins it. Fill the full page into the 14 HBF ways of the 16-way L2 and wake all waiting consumers.
- Schedule demand ahead of prefetch per physical HBF channel. Retain stack and plane constraints and shared-bus contention in the FlashLab model. Retry unissued prefetches as resources become available. (§5.2)

## 4. Prefetch along each active CTA's K traversal

- From a demand weight tile, generate future tiles in steps of `BK` along logical K. Use the same physical page translator for demand and prefetch. Stop at the tensor, expert, or Split-K boundary. Recompute the active demand wave as CTAs enter or retire, including persistent CTAs that move to another work tile.
- Base the lookahead on Eq. 6. If `p_wave` is the number of page requests per active K-step wave, `B` is the HBF bus rate in pages per cycle, and `L` is NAND read latency in cycles, choose depth from `B*L/p_wave` with the paper's 2× allowance for plane collisions. Cap it by the K iterations left and model queue backpressure. Prefetch into L2 first. In the optional H3 experiment with a 40 MB SRAM buffer, distances `1..d` target L2 and `d+1..2d` target SRAM. (§5.3, §6.1)

## 5. Reproduce the result, then transfer to GLM

1. **Paper controls.** Use the H200-class profile (132 SMs at 2 GHz and 50 MB L2), six HBM3e stacks for FullHBM, and six HBM plus six HBF stacks on time-shared buses for the hybrid runs. Match the 4.915 TB/s bus peak, 4 KiB HBF reads, and the paper's 2.5× internal NAND-to-bus bandwidth ratio. Start with the Llama-3.1-70B batch-64 FP16 gate/up projection at 5 µs. Use a 64×64 weight compute tile as a two-page K-step candidate and compare against the same GEMM on FullHBM. Use oracle and stride prefetch with streaming HBF and FlashLab. The paper's full decode results cover batches 4, 16, and 64 at sequence length 8,192. (§VI, Figs. 13–17)
2. **Attribution.** Report kernel time relative to matched FullHBM, useful and physical bandwidth, sensed bytes per useful weight byte, page requests per compute tile, first-page latency, and first-to-last-page wait. Also record L2 page merges, prefetch timeliness, and per-channel load. Figure 17 gives **64 linear-layout pages versus 2 tile-major pages** per K iteration for the Llama-70B gate/up projection.
3. **GLM transfer.** Use the existing persistent GEMM [FullHBM tuning results](../../../configs/software/glm5/gemm_tuning_h100_full_hbm.json) at batches 16, 32, and 64 as the H100 control and the starting schedules for HBF. First hold those schedules fixed to isolate the memory mechanisms. Then sweep memory-tile shape and HBF compute tiling separately. Report the resulting gap to tuned FullHBM and keep the H100 study distinct from the H200 paper comparison.
