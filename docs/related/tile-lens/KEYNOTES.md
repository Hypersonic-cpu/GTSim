# Reproducing TileLens in GTSim

Reproduce **4 KiB tile-major weight reads, page-aware L2, and adaptive K-stride prefetching** together. Tile-major cuts the number of pages each compute tile waits for. Prefetching keeps enough useful pages in flight after the layout removes incidental lookahead from row-major overfetch. The paper reports geometric-mean kernel time of **1.01× HBM-only** at 5 µs NAND read latency with adaptive prefetching and **1.00×** with the optional H3 SRAM. [TileLens paper, §§3–6](<Ju et al. - 2026 - TileLens Efficiently Using Large-Granularity Memory Systems with Transparent Two-Dimensional Memory.pdf>)

## 1. Pack weights into 4 KiB memory tiles

- Place read-only weights in HBF and activations, outputs, and KV in HBM. Start with the paper's BF16 memory tile of **64 K × 32 N**. Align each allocation to 4 KiB and pad incompatible matrix extents. For grouped GEMM, pack each expert matrix independently.
- For logical `W[K,N]`, use the paper's column-major tile order and column-major order within each tile. With tile shape `(a,b)`, padded leading dimension `Kp`, and element size `s`, the byte offset is

  ```text
  ((n // b) * (Kp // a) + k // a) * 4096 + ((n % b) * a + k % a) * s
  ```

- Keep the memory tile fixed per tensor. Choose compute tiles and Split-K boundaries that consume whole pages where possible. A compute tile can span several pages and a TMA sub-load can cover part of a page. Measure the overfetch at narrow or edge tiles. (§3, Fig. 7)

## 2. Translate TMA source addresses before L2

- Reuse `TileMajorLayout` and the cache address path in `include/memory/cache.h`. Extend the full-height, line-aligned fast path to handle TMA sub-loads and tails. Generate the physical line and page sets before coalescing. Keep the logical GEMM, shared-memory destination, and compute dependencies intact.
- Use the address equation as the timing simulator's functional model of TileLens-HW. Its descriptor carries `(a,b)` and the leading stride. Check equivalent multidimensional tensor views, the aligned case, and a contiguous TMA extent smaller than the memory tile. The paper leaves the remap latency uncharged. CuTe code generation and RTL are follow-up work. (§4, Figs. 9–12)

## 3. Add mixed-granularity L2 misses and fills

- Keep HBM requests fine-grained and give HBF a page-keyed MSHR partition. Merge demand and prefetch misses to the same aligned 4 KiB physical page. On return, fill the full page into L2, charge its full capacity and fill traffic, and wake every waiting line consumer.
- Preserve physical stack, channel, and plane queues. Use independent 4 KiB reads, account for shared-bus contention in the paper profile, and measure short-window channel balance. (§5.2)

## 4. Prefetch along each active CTA's K traversal

- From a demand weight tile, generate future tiles in steps of `BK` along logical K. Use the same physical page translator for demand and prefetch. Stop at the tensor, expert, or Split-K boundary. Recompute the active demand wave as CTAs enter or retire, including persistent CTAs that move to another work tile.
- Base the lookahead on Eq. 6. If `p_wave` is the number of page requests per active K-step wave, `B` is the HBF bus rate in pages per cycle, and `L` is NAND read latency in cycles, choose depth from `B*L/p_wave` with the paper's 2× allowance for plane collisions. Cap it by the K iterations left and model queue backpressure. Prefetch into L2 first. In the optional H3 experiment with a 40 MB SRAM buffer, distances `1..d` target L2 and `d+1..2d` target SRAM. (§5.3, §6.1)

## 5. Reproduce the result, then transfer to GLM

1. **Paper controls.** Use the H200-class profile (132 SMs at 2 GHz and 50 MB L2), six HBM3e stacks for FullHBM, and six HBM plus six HBF stacks on time-shared buses for the hybrid runs. Match the 4.915 TB/s bus peak, 4 KiB HBF reads, and the paper's 2.5× internal NAND-to-bus bandwidth ratio. At 5 µs, run Qwen3-30B `fused_moe` and Llama-3.1-70B FFN at batches 16, 64, and 256. Hold the reported BF16 weight compute tiles fixed at 128×256 and 64×128, respectively. Compare column-major, row-major, and tile-major with prefetch off and on before adding SRAM. (§6, Figs. 13–19)
2. **Attribution.** Report kernel time relative to matched FullHBM, useful and physical bandwidth, sensed bytes per useful weight byte, page requests per compute tile, first-page latency, and first-to-last-page wait. Also record L2 page merges, prefetch timeliness, and per-channel load. For the paper's Qwen tile, Figure 17 gives **128 row-major pages versus 16 tile-major pages** per K iteration.
3. **GLM transfer.** Use the existing persistent GEMM [FullHBM tuning results](../../../configs/software/glm5/gemm_tuning_h100_full_hbm.json) at batches 16, 32, and 64 as the H100 control and the starting schedules for HBF. First hold those schedules fixed to isolate the memory mechanisms. Then sweep memory-tile shape and HBF compute tiling separately. Report the resulting gap to tuned FullHBM and keep the H100 study distinct from the H200 paper comparison.
