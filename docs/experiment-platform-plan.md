# GTSim Attention 与 FFN 实验平台实施计划

## 目标与起点

在 `sim-validation` 的 `3137391` 基础上建设单 GPU 实验平台。用同一个入口组合 Attention、Dense FFN 或 MoE，选择 GPU 与内存配置，在 simple HBM、HBFSim（FlashLab）和 HBFine 上运行有明确对照条件的实验。平台覆盖整层和连续多层，也允许把 Indexer、Sparse MLA 或 FFN 单独组装成可运行的微基准。

沿用原 `GTSim-HBF-DSA-Setup.md` 的在线闭环、确定性选择输入、分层配置和状态持久化。从已经能运行的 Qwen3 MoE 和 GLM-5.2 IndexShare 开始。Qwen `b1` 在现有全 HBM simple 配置的回归值为 443,524 cycles。GLM 的既有多层 replay 来自一个 prefill request 的连续 query 窗口，可直接用作地址、索引复用和时序回归。新增的多步 decode 另有独立输入和状态验收。初版范围限单卡、选定层窗口和 kernel timing。完整 serving、跨卡通信、数值执行与自动调优留在范围之外。

参考 [当前 frontend](../frontend/README.md)、[Qwen workload](../frontend/asm/qwen3/README.md)、[GLM workload](../frontend/asm/glm5/README.md) 和 [公开版本范围](release-scope.md)。

## 执行边界

| 输入或组件 | 职责 |
| --- | --- |
| 软件配置 | 指定各层的 Attention 与 FFN 实现、模型尺寸、dtype、逻辑 KV 格式、跨层输入和实现参数。 |
| ProgIR 与 workload builder | 声明 tensor 和 launch，组装层内和跨层依赖。固定案例使用手写 ProgIR，参数化层序列由 Python builder 生成 ProgIR。 |
| FlowIR | 定义 kernel 端口、模板参数、tile、pipeline、读写、操作码、依赖和 target mapping。一个实现可以组合多个 FlowIR kernel。 |
| 实验输入 | 提供 request、上下文长度、decode step、Top-K 和 expert routing 的逻辑选择结果。 |
| 硬件与 placement | 使用现有 GPU architecture YAML 和 memory YAML，控制设备参数、拓扑和 controller。Placement 按 tensor 角色决定所在 tier。 |
| 模拟器 | 继续用 `gtsim_program` 在线接收每次 launch 的指令，构建该 kernel 的 DAG，执行并回收。GPU、L2 和内存系统在整个 session 中持续存在。 |

执行路径保留 `ProgIR → FlowIR → ArchIR → NativeExpander → gtsim_program`。软件配置直接指定实现 ID，kernel 直接引用 FlowIR symbol。调度、融合和精度的变化通过实现或模板参数表达。更换 backend 时复用同一个逻辑 workload，设备完成事件通过现有回调解除 GPU 数据依赖。

## 目录与入口

```text
frontend/
  asm/                         # 可独立运行的完整程序和微基准
    qwen3/one_block.progir
    glm5/dsa_attention.progir
    microbench/sparse_mla.progir
    reference/gemm/two_gemms.progir
  lib/                         # 目录内只有 .flowir 源文件
    attention/
      gqa/
      dsa_mla/
    ffn/
      dense/
      moe/
    linear/
    common/
  src/
    compile/                   # 通用绑定、lowering 和 streaming
    workload/                  # 层组装、输入适配与模型配置解析
  tools/run_experiment.py      # 统一实验入口
configs/
  software/                    # 可复用的软件配置
  experiments/                 # 软件、硬件与输入的组合
  memconf/                     # 现有 memory YAML 与命名对照配置
validation/results/            # 生成的 IR、运行记录和结果
```

- 从 `asm/` 搬出 kernel 模板、模型参数和生成的 IR。把 `lib/examples/` 里的可运行程序移到 `asm/`，读取说明集中到 frontend README。历史报告和结果转入实验记录或留在对应历史提交。
- 用递归 kernel 发现加载 `lib/`，按 FlowIR symbol 查找。固定扫描顺序，并在重复 symbol 时列出冲突路径。迁移已有 runner、测试与脚本的扁平 glob。目录名用于导航，ProgIR 继续引用 symbol。公共 GEMM、Norm、RoPE 等模板保留一份，由多个 workload 复用。
- `run_experiment.py` 复用现有 Qwen runner 的解析、编译和 streaming 调用。迁移当前案例后，移除重复入口、旧参数和专用于本轮范围之外的优化脚本。历史复现固定原提交和命令。允许一次性调整路径及配置格式，验收靠可运行的案例和回归结果。

## 实验 YAML

实验入口接收一份 YAML，引用软件配置与现有硬件 YAML。下面是计划中的格式，字段名用于实施验收。

```yaml
# configs/experiments/dsa_decode.yaml
version: 1
software: configs/software/dsa_mixed.yaml
hardware:
  architecture: configs/v0.1.0/h100-sxm.yaml
  memory: configs/memconf/dsa_reference.yaml
placement:
  main_kv_history: HBF
  index_key_history: HBF
  main_kv_append: HBM
  index_key_append: HBM
  activations: HBM
  weights: HBM
execution:
  phase: decode
  batch_size: 1
  initial_context_length: 8192
  steps: 4
inputs:
  attention_selection:
    provider: synthetic
    distribution: uniform
    seed: 42
  expert_routing:
    provider: synthetic
    distribution: uniform
    seed: 43
```

```yaml
# configs/software/dsa_mixed.yaml
version: 1
builder: decoder.pre_norm_residual
dimensions:
  hidden_size: 4096
  activation_dtype: bf16
layers:
  - id: l0
    attention:
      implementation: dsa_mla.split_kv
      parameters:
        indexer: {heads: 32, head_dim: 128, key_format: packed_fp8, top_k: 2048}
        kv: {latent_dim: 512, rope_dim: 64, format: packed_fp8}
        splits: 8
    ffn:
      implementation: dense_swiglu.gemm_chain
      parameters: {intermediate_size: 11008}
  - id: l1
    attention:
      implementation: dsa_mla.split_kv
      inputs: {indices: l0.attention.indices}
      parameters:
        kv: {latent_dim: 512, rope_dim: 64, format: packed_fp8}
        splits: 8
    ffn:
      implementation: moe_swiglu.grouped_gemm
      parameters:
        expert_intermediate_size: 2048
        routed_experts: 128
        experts_per_token: 8
        shared_experts: 1
        router: sigmoid_topk
```

`l0` 生成索引。`l1` 通过显式依赖复用它，仍读取本层独立的 Main KV。替换 FFN 实现无需调整 Attention 或硬件配置。固定案例可改用 `program: frontend/asm/qwen3/one_block.progir` 和 `parameters`，与 `builder` 模式二选一，共用同一 lowering 与 runner。实现 ID 由 frontend 中一张显式表解析到 builder 和 FlowIR kernel。计划中的 YAML 是配置入口，模型与算子实现保留在代码和 FlowIR 中。

路径统一相对仓库根目录。解析阶段校验实现、参数、目标能力、端口绑定与索引来源。固定 checkpoint 的软件配置记录来源和版本，示例里的数值仅用于说明配置结构。Workload 组装时给 tensor 声明逻辑角色，placement 按角色解析到逐 tensor 放置，再交给现有 allocator 和 backend。运行前保存 resolved config，检查 tensor 布局、容量与 backend 能力。超容量和不支持的组合在实验结果中有明确状态。

## 输入、状态和内存对照

- 定义一份有版本的选择输入，记录 `request_id / step / layer_id / query_id` 和有序的逻辑 Token 或 Expert ID。GLM 现有 archive 通过 adapter 提供 trace replay。Synthetic 先支持固定 seed、uniform 和一个可控 overlap 模式。固定逻辑 ID 顺序和选择 hash，记录 trace 来源与成本模型。GPU 图仍计入 Indexer scan、Top-K 和 Router 的成本。选择结果只能在相应依赖满足后消费。
- IndexShare 由软件配置声明来源。统计 overlap 由输入产生。分别校验 causal range、重复 ID、每个 query 的有效 Top-K、每层 KV 地址空间和 routed expert 工作量。IndexShare 可以跨层传递索引，同一逻辑 Token 在不同 request 或 layer 的 KV 仍分别分配。
- 多步 decode 在同一个 streaming session 里按 step 运行，分别维护 Main KV 和 Indexer Key。第一版采用预加载历史与有界 HBM append 区，后续 step 能读取先前 append 的数据。容量耗尽时返回明确错误。完整页聚合、NAND program、writeback 和读写竞争由支持写入的 backend 后续验收。
- 建立 simple HBM、HBFSim 和 HBFine 的命名对照配置。先确定可以共同表达的几何、队列、link、映射和时钟参数。报告 native page buffer、command grouping、merge 和 SRAM 等实现差异。F/M 数量留给具体实验 YAML。策略消融固定 backend、拓扑、放置和输入。HBM-only 放置实验记录实际容量，跨配置对比核对选择 hash 及逻辑 launch 和访问足迹。

## 集成 HBFWeave

以 `related/hbf-weave` 的实现提交 `7d7b527` 为来源，在当前 FlowIR/frontend 路径上分组件移植。先引入 FlashLab 的 online static-read controller、FIFO、同页请求合并、背压、完成事件和计数器。保留现有 FlashLab 路径为回归对照。native patch 和 GTSim adapter 一起验收，固定依赖 revision。

Ready-plane 作为同一 controller 的可选调度。KV cache 作为独立开关，eligibility 由显式对象角色指定。首轮比较 `FIFO / Ready-plane × cache off / on`，固定 topology、输入和时钟。在跨 request 或并发 launch 需要 history context 前，沿用有序 launch 的生命周期。原实现的 `epoch/scope` 约束是单调且只能在请求排空时切换，等有明确并发用例再扩接口。保留历史 HBFWeave 实验配置用于复现，冷启动 Sparse MLA 回放只用于验收调度与同页合并。跨 step cache 替换需要能产生复用和 eviction 的独立用例。

## 实施顺序与验收

| 阶段 | 工作与验收 |
| --- | --- |
| **M0 · 收敛目录和入口** | 分层整理 FlowIR 库，迁移 `asm/` 程序与配置，接通统一 runner。Qwen `b1` 的 FlowIR 回读、ArchIR、逻辑访问和 simple HBM 周期沿用现有回归。迁移确实使用的工具与测试，删除覆盖已移除入口的测试。 |
| **M1 · 软件配置和选择输入** | 接通 `program` 与 `builder`。用 Qwen 跑 GQA + MoE，用 GLM trace 跑 DSA + IndexShare。用同一个 Attention 依次组装 Dense FFN、MoE 与 attention-only 案例，检查 launch 依赖、容量、权重流量和 trace/synthetic hash。单层 synthetic decode 作为便携的默认案例。 |
| **M2 · Backend 对照与 Weave 组件** | 用同一份逻辑输入运行 simple HBM、HBFSim 和 HBFine。先用短微基准验收同页合并、同 plane 串行、跨 plane 并行、背压和一次完成。随后接入 Ready-plane 和 cache，跑完整四格消融。 |
| **M3 · 多步 decode 和第二种 DSA** | 用 DeepSeek 的独立 Indexer 验证 layer 配置能同时表达独立选择和 GLM IndexShare。跑两个 request、多层、多步小案例。检查 append 读回、跨层与跨 request 地址隔离、每 step 状态延续和 HBM 缓冲容量。 |
| **M4 · 再扩算法和实验矩阵** | 固定 Kimi checkpoint，再按实际层序列接入其中一种额外 Attention 或持久状态路径。优先单变量扩大上下文、batch、Top-K 或 locality，并保留固定 seed 的小矩阵回归。NAND program、写回和更大的几何 sweep 可独立推进。 |

**平台首版以 M0–M3 为交付线。** 交付一套可复现的 runner、软件与硬件配置样例、跨 backend 对照和验证用例。接入 Attention 或 FFN 的改动应落在 frontend，接入 HBF controller 策略的改动应落在 memory adapter 或 native controller。

实验清单记录 GTSim 与依赖版本、输入和软件配置 hash、命令及运行状态。结果按 kernel、layer、step 输出 cycles、selector-to-gather 时间、逻辑需求字节、link 字节、NAND senses、cache/queue counters 和分 tier 容量。支持物理读取计数时，按 Main KV、Indexer Key 和权重报告 NAND sensed bytes，并注明 cache 与合并请求的归属口径。backend 缺少的计数标为不可用。按需增加 per-plane 指标和写回统计，分别报告 DAG completion 与 memory drain。报告明确测量范围和成本来源，区分 replay、synthetic decode 与真机校准。
