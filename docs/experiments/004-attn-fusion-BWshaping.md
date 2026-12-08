# Plan: Dataflow-Oriented DSE for Qwen3-235B-A22B Attention

Output to subdir name `004-attn-fusion-BWshaping/` of `validation/results/`.

## 1. 目标

实现一个独立的 **QK–Attention–V Dataflow DSE** 实验，探索异构 HBM–HBF 存储下的高效 Attention 数据流。

本次只研究：

\[
QK^\top \rightarrow \mathrm{Softmax} \rightarrow PV
\]

不包含 QKV Projection、Output Projection 或 MoE。

创建**一份统一的 `.algoir` 和 `.progir` workload**，所有候选都从相同输入和计算语义出发，通过 Dataflow Transformation、参数化 Lowering 生成不同的 FlowIR/执行程序。

研究重点不是找到最佳 `BLOCK_K`，而是：

**自动发现不同的计算分解、Producer–Consumer 关系、数据驻留方式与执行时序，并用 DSE 选出高效的数据流。**

先以 Qwen3-235B-A22B 的 Decode Attention、Batch=1 为基础。模型参数从配置中读取，重点评估 Context 10K/100K/200K，后续扩展其他 Batch。

## 2. 统一 Dataflow 表示

不要提前固定 FlashAttention 风格的 Kernel 结构。

从 Attention 的逻辑依赖构建可以重组的数据流：

- **Computation**：QK、Softmax statistics、AV、Partial Merge、Normalization。
- **Data Objects**：Q、K/V blocks、Scores、Softmax state、Partial outputs。
- **Producer–Consumer**：每个数据对象的生产者、消费者以及可共享范围。
- **Storage**：HBM、HBF NAND/Page Buffer/SRAM、GPU SMEM、Registers。
- **Movement**：合法数据路径上的 Load、Prefetch、Copy、Release。
- **Scheduling**：计算与访存的依赖、执行顺序、就绪时间和资源占用。

所有 Dataflow Transformation 都必须保持相同 Attention 语义。

对于 Split-KV / 分块 Softmax，采用正确的 online softmax `(m, l, o)` 状态与数值稳定的 Merge，不能直接合并独立归一化的 Partial Outputs。

## 3. 搜索空间：从基本 Dataflow Transformation 出发

不要仅定义大量特殊 Policy 的 Enum。优先将搜索组织为五类通用变换：

| Primitive | 搜索内容 | 可能自动发现的 Dataflow |
|---|---|---|
| **Partition** | Query head grouping、KV block partition、Split-KV、计算粒度 | 按 Head/KV block 的细粒度 Attention |
| **GroupConsumers** | 哪些 Q consumers 共同使用 K/V、在哪个硬件 scope 共享 | GQA K/V reuse、局部 multicast |
| **Materialize** | Scores、K/V、Softmax state 等对象是否物化、驻留何处、何时释放 | Fusion、Buffer reuse、Recomputation |
| **Route** | 数据对象经过哪些合法存储路径，是否允许跨 Tier 供给 | HBM/HBF 混合数据供给、分级缓存 |
| **Schedule** | QK、K/V Load、Softmax、AV、Merge 的偏序关系 | Prefetch、Double Buffering、流水化、BW overlap |

第一版可以通过候选的结构化枚举实现这些 Transformation，不要求直接构建通用求解器。

### 重点探索的 Dataflow 方向

**A. QK–Softmax–AV 的 Fusion Boundary**

允许 QK、Softmax、AV 以不同粒度融合或分离。

例如完全融合、分块融合、保存 Scores/Softmax state 后延迟 AV、独立 KV partitions 后 Merge。

搜索过程中自动处理产生的新中间对象、容量要求与额外访存，而不是人工假定某一种融合最优。

**B. K/V 的解耦与消费顺序**

允许 K 和 V 分别加载与调度。例如 QK 正在计算时，提前加载同一 block 的 V；或者改变不同 KV blocks 的处理次序。

重点考察 V 的就绪时间、buffer lifetime 与共享消费者数，不能把单纯提前读取误认为减少了 HBM 流量。

**C. Producer–Consumer Reuse**

GQA 中多个 Q heads 共享 K/V。探索不同 Query grouping、KV partitioning 和 CTA ownership，使已经加载的 K/V 在释放前服务尽可能多的合法消费者。

允许搜索增加复用但扩大 SMEM/Register footprint 的方案，也允许搜索更小粒度、降低资源压力的方案。

**D. Memory–Compute Overlap**

允许独立的 K/V Load、QK、AV 和后续 block 的预取交错。探索由数据就绪时间决定的流水化，而不是只 Sweep 固定的 Prefetch Ahead Distance。

不假设多个 GPU compute kernels 可以免费并行。所有 SM、Tensor Core、SMEM、寄存器、HBM/HBF 链路资源必须遵守硬件限制。

**E. Cross-Tier Dataflow（后续扩展）**

允许相同计算语义对应不同的 K/V 存储分布，例如 HBM-only、HBF-only、Mixed。

仅生成硬件拓扑实际支持的数据路径，并计入初始放置、数据迁移与 HBF 写入等必要成本。特别区分静态驻留与运行时拷贝。

注意：这个 workload 不包含 QKV Projection，因此当 K/V 完全位于 HBM 时，HBF 没有天然的数据流量。要检验双 Tier 带宽协同，必须显式开放 K/V placement，而不能从 HBF 的存在自动推导出优化空间。

## 4. DSE 如何执行

### Step 1 — 建立可靠 Baseline

创建独立 `.algoir` / `.progir`，实现标准 GQA Decode Attention。

运行 Full-HBM reference，以及 4F1M 配置下对应的 baseline。确保数值、数据量、延迟与硬件资源建模正确。

### Step 2 — 构造多种 Dataflow Families

先实现若干结构差异明显的候选：

- 完全融合的 online-softmax Attention。
- QK 与 AV 分离或分块融合。
- K/V 独立加载与 Prefetch。
- Query heads 分组共享 K/V。
- Split-KV + Partial Softmax Merge。
- 不同 Buffer Lifetime、Materialization 与 Pipeline Organization。

这些候选应由统一 workload 的 transformations 生成，而不是编写许多手工优化的 `.progir`。

不要强制所有候选拥有相同的 CTA 划分或 fusion boundary；但必须满足合法的数据共享和同步机制。

### Step 3 — 大规模 Sweep

采用分层探索：

1. **Structural Sweep**：计算划分、融合关系、Consumer grouping、数据物化方式。
2. **Mapping Sweep**：CTA mapping、Tiling、Memory scope、Buffer allocation。
3. **Temporal Sweep**：Load/Prefetch/Compute order、缓冲生命周期、pipeline overlap。

对有意义的组合进行大量实验。支持不同候选并行运行，并确保各自的临时产物、日志和结果互不冲突。

可使用 pruning、分阶段筛选和局部邻域扩展减少无效搜索，但不要过早将搜索空间收缩到几种人工 Policy。

### Step 4 — 利用 GTSim 中间指标指导搜索

不只比较最终 cycles。尽可能收集：

- HBM/HBF 各自的实际带宽、传输字节数与时间分布；
- NAND sense、HBF SRAM occupancy 和阻塞；
- K/V 的实际读取次数、复用程度；
- GPU SMEM/Register footprint、Occupancy；
- QK/AV 计算耗时与 Tensor Core idle time；
- Memory stalls、Prefetch timeliness、Buffer lifetime；
- 总 cycles 与 critical-path breakdown。

根据瓶颈信息，探索与其相关的 Transformation。例如 HBM 读取过高则检查 Consumer grouping，SMEM 占用过高则调整 Materialization，等待 V 的时间过长则尝试 K/V 解耦调度。

## 5. 正确性与可执行性

这是框架必须保证的部分，而不能仅依赖性能测试。

- 所有候选保持相同输入和 Attention 数学语义。
- Q head 与 KV head 的 GQA 对应关系正确。
- Causal mask、Softmax normalization 和 Partial Merge 正确。
- 每个 KV token 恰好被纳入正确的归约范围。
- 数据必须就绪后才能消费，最后一个消费者完成后才能释放。
- 不默认不同 CTA 能共享 SMEM/Registers。
- FlowIR 中带条件、循环、异步操作与同步的 lowering 必须可验证。
- 对不同 Fusion、Partition、Schedule 结果开展数值回归测试，设置合理的浮点误差容限。

若某种 Transformation 暂时无法 Lowering，明确记录为 unsupported，不要静默改变语义。

## 6. 实验与最终交付

除了总体性能，应展示框架**发现了哪些不同的数据流结构，以及为什么这些结构有效**。

建议至少完成：

- 对不同 Context Length，比较最优 Dataflow 是否改变。
- 对不同 SRAM/SMEM 容量，观察 Materialization 和 Buffering 的变化。
- 对不同 HBM/HBF 带宽比例，观察最优数据来源与执行调度的变化。
- 比较仅 Tiling Sweep、仅 Scheduling Sweep、完整 Dataflow DSE。
- 选择若干代表性方案，展示真实 Dataflow Graph 与资源时间线。

最终交付：

1. 一份统一、正确的 `.algoir` 和 `.progir`。
2. 可重复运行的 Dataflow Candidate Generator、Lowering 与 DSE 脚本。
3. 完整的候选配置、有效性状态、性能指标和 Sweep 结果。
4. 最优及具有代表性的几个候选的 Dataflow Graph、资源时间线和性能解释。
5. 简短总结：哪些结构性变换带来了收益，哪些没有，以及当前框架尚不支持什么。

## 7. 研究原则

**不要以复现某一种既有优化方法为最终目标。**

我们希望从 Attention 的基本数据依赖和硬件资源约束出发，自动发现包括 Fusion、K/V Reuse、Independent Prefetch、Double Buffering、Split-KV 和 Temporal BW Shaping 在内的多种数据流组织。

**Tiling 是设计空间的一部分，但 Dataflow Structure 才是主要探索对象。**

先完成正确可运行的统一表示，再扩展 Transformation 和大规模 Sweep。优先取得可解释的实际性能结果，而不是花大量时间设计抽象却无法运行的优化器。
