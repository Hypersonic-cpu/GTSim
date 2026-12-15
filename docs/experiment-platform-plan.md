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
    glm5/sparse_attention.progir
    gemm/reference/two_gemms.progir
  lib/                         # 目录内只有 .flowir 源文件
    attention/
      gqa/
      dsa_mla/
      kda/
    ffn/
      common/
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

实验入口接收一份实验 YAML。实验文件引用软件配置与现有硬件 YAML。以下探针使用合成模型尺寸，便于验证调度和 KV 状态。正式模型的尺寸和 dtype 记录在软件配置引用的 model profile 中。

```yaml
# configs/experiments/decoder_multistep_probe.yaml
version: 1
software: configs/software/glm5/decoder_probe.yaml
hardware:
  architecture: configs/v0.1.0/h100-sxm.yaml
  memory: configs/v0.1.0/memory_full_hbm-0F5M.yaml
execution:
  phase: decode
  batch_size: 2
  initial_context_length: 128
  steps: 2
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
# configs/software/glm5/decoder_probe.yaml
version: 1
builder: decoder.pre_norm_residual
parameters:
  model: configs/software/glm5/decoder_probe_model.json
  layout: bf16
  index_layout: bf16
  sms: 132
  selector_cost: {scans: 2, refinement: 0}
layers:
  - id: l0
    attention:
      implementation: dsa_mla.split_kv
      parameters: {splits: 2}
    ffn:
      implementation: dense_swiglu.gemm_chain
  - id: l1
    attention:
      implementation: dsa_mla.split_kv
      parameters: {splits: 2}
      inputs: {indices: l0.attention.indices}
    ffn:
      implementation: moe_swiglu.grouped_gemm
  - id: l2
    attention:
      implementation: dsa_mla.split_kv
      parameters: {splits: 2}
      inputs: {indices: l0.attention.indices}
```

`l0` 生成索引并运行 Dense FFN。`l1` 和 `l2` 显式复用 `l0` 的索引，各自读取独立的 Main KV。`l1` 运行 MoE，`l2` 只执行 Attention。每个 decode step 按层发起 batched launch，每个 request 占一行。Dense GEMM 共用权重，MoE 将同一 expert 的路由行归入同一个 grouped GEMM。Sparse MLA 和 Indexer 在同一个 launch 内发出各 request 的读请求。固定案例用 `program` 和 `parameters` 直接选择端到端 ProgIR，例如 [Qwen b1](../configs/software/qwen3/b1.yaml)。

路径统一相对仓库根目录。解析阶段校验实现、参数、目标能力、端口绑定与索引来源。固定 checkpoint 的软件配置记录来源和版本，示例里的数值仅用于说明配置结构。Workload 组装时给 tensor 声明逻辑角色，placement 按角色解析到逐 tensor 放置，再交给现有 allocator 和 backend。运行前保存 resolved config，检查 tensor 布局、容量与 backend 能力。超容量和不支持的组合在实验结果中有明确状态。

## 输入、状态和内存对照

- 选择输入记录 `stream / request / step / layer / query / ids`，其中 `ids` 为有序逻辑 Token 或 Expert ID。Decode 的 `attention_selection` 和 `expert_routing` 各自选择 provider。设置 `provider: trace` 和 `path` 可直接读取一次实验生成的 `selection.json`，两条 stream 可引用同一个文件。GLM 历史 prefill archive 仍通过原来的入口回放。GPU 图仍计入 Indexer scan、Top-K 和 Router 成本，并在对应生产者完成后消费选择。
- [合成选择示例](../configs/experiments/selection/correlated.yaml) 展示同一接口下的 `zipf` 和 `hot_cold`，`uniform` 仍可独立选择。Zipf 的 `exponent` 作用于按 ID 排列的 rank。Hot/Cold 把概率质量 `hot_probability` 分配给范围开头的 `hot_fraction`。两条 stream 都支持 `layer_retention` 和 `step_retention`，分别统计性保留前一个产生选择的层及上一 step 的同层 ID，再从当前有效范围补齐。保留比例是概率，实际 overlap 还受有限 Top-K 与补足采样影响。Uniform 也支持既有的精确 `layer_overlap`，与概率保留互斥。
- IndexShare 由软件配置声明来源。统计 overlap 由输入产生。分别校验 causal range、重复 ID、每个 query 的有效 Top-K、每层 KV 地址空间和 routed expert 工作量。IndexShare 可以跨层传递索引，同一逻辑 Token 在不同 request 或 layer 的 KV 仍分别分配。
- 多步 decode 在同一个 streaming session 里按 step 运行，分别维护 Main KV 和 Indexer Key。每层为每个 request 保留一段连续且独立的历史和追加地址，追加时按 step 定位到 request 段内的行。层级指标覆盖整批，selector-to-gather 指标按 request 报告。第一版采用预加载历史与有界 HBM append 区，后续 step 能读取先前 append 的数据。容量耗尽时返回明确错误。完整页聚合、NAND program、writeback 和读写竞争由支持写入的 backend 后续验收。
- 建立 simple HBM、HBFSim 和 HBFine 的命名对照配置。先确定可以共同表达的几何、队列、link、映射和时钟参数。报告 native page buffer、command grouping、merge 和 SRAM 等实现差异。F/M 数量留给具体实验 YAML。策略消融固定 backend、拓扑、放置和输入。HBM-only 放置实验记录实际容量，跨配置对比核对选择 hash 及逻辑 launch 和访问足迹。

## HBFSim 与 HBFine 对照

[对照实验](../configs/experiments/backend_comparison/) 使用同一份两 request、三层、两步的 decode probe。两个配置都把 `weights`、`main_kv_history` 和 `index_key_history` 放在 HBF，将 live KV 追加及 activation 放在 HBM。运行方法与下文相同，分别传入 `backend_comparison/flashlab.yaml` 和 `backend_comparison/hbfine.yaml`。

| 参数 | 两者共同设置 |
| --- | --- |
| GPU 与拓扑 | H100 1980 MHz，CoLocated，1 个 16 GiB HBM stack，4 个 HBF stack |
| HBF 几何和容量 | 每 stack 8 dies、每 die 96 planes、每 plane 342 blocks、每 block 192 pages、每页 4 KiB、每 command 1 plane。可寻址 HBF 容量 826,244,333,568 B。 |
| 地址映射 | 页号按 stack、die、plane、plane 内页的顺序轮转。Controller 通道按 die-major physical plane ID 对 16 取模。两者使用同一 tensor allocator 和 HBF base。 |
| 时延和带宽 | 4 µs NAND sense，75 µs program 参数，768 GB/s/stack 读 payload 目标。同一套 HBM 与 GPU–HBM/HBF link 带宽、时延和队列。 |
| Policy | 静态只读数据，关闭 prefetch、read SRAM 和 KV cache。 |

FlashLab 以页为单位准入、合并 miss 并发出 NAND 命令，限制每 channel 的待发页数及每 stack 的 MSHR 和排队字节。80 ns 的 channel 发令间隔对应 819.2 GB/s/stack 的理论满页发令速率，decoded payload 端口另按 768 GB/s/stack 限速。HBFine 以 64 B beat 为单位排队和传输，使用每 channel 的端口和每 bank 的 native page buffer。FlashLab 的 NAND 数据通路包含 OOB、ECC 及内部链路排队。HBFine 在该配置使用自身的默认内部时序。共同的规格用于控制实验变量，两个 backend 的有效读延迟、实际带宽、合并和缓存行为仍由各自模型决定。

## 集成 HBFWeave

以 `related/hbf-weave` 的实现提交 `7d7b527` 为来源，在当前 FlowIR/frontend 路径上分组件移植。先引入 FlashLab 的 online static-read controller、FIFO、同页请求合并、背压、完成事件和计数器。保留现有 FlashLab 路径为回归对照。native patch 和 GTSim adapter 一起验收，固定依赖 revision。

Ready-plane 作为同一 controller 的可选调度。KV cache 作为独立开关，eligibility 由显式对象角色指定。首轮比较 `FIFO / Ready-plane × cache off / on`，固定 topology、输入和时钟。在跨 request 或并发 launch 需要 history context 前，沿用有序 launch 的生命周期。原实现的 `epoch/scope` 约束是单调且只能在请求排空时切换，等有明确并发用例再扩接口。保留历史 HBFWeave 实验配置用于复现，冷启动 Sparse MLA 回放只用于验收调度与同页合并。跨 step cache 替换需要能产生复用和 eviction 的独立用例。

[HBFWeave-lite 对照](../configs/experiments/hbfweave_lite/) 使用固定物理尺寸、相同 KV cache 容量和三步 decode，独立切换 FIFO / Ready-plane 以及 `lru`、`history` 和 `history_second_reference` 准入。默认保留原有历史频率加同层第二次引用策略。这里模拟栈内读路径和固定 DRAM cache 预算，写入调度、DRAM/Flash die 替换与 GC 不在该静态读配置中。 [HBFWeave](https://arxiv.org/abs/2611.39751)

[SparseHBF-lite striping 对照](../configs/experiments/sparsehbf_lite/) 通过 `index_key_history.request_alignment_bytes` 为每个 request 分配独立的整 stripe 地址区间。两组实验都对齐到 96 页，使用相同的 HBFine 容量、队列、单 plane sense 和逻辑访问。对照组在 stack 和 die 间逐页轮转，striping 组把同一 stripe 内的相邻页放到同一个 die 的不同 planes。配置只把历史 Indexer Key 放在 HBF，以隔离该地址策略。附加对齐空间计入两组的分配量，live Indexer Key 追加仍保留在 HBM。 [SparseHBF](https://arxiv.org/abs/2612.15728)

[SparseHBF-lite layer lookahead](../configs/experiments/sparsehbf_lite/layer_lookahead.yaml) 与 [关闭预取的对照](../configs/experiments/hbfweave_lite/ready_history.yaml) 共用模型、选择输入、布局、Ready-plane 和 cache 容量。开启 `layer_lookahead_prefetch` 后，控制器根据当前层已经到达 HBF 的需求页和目标层上一 step 的需求页，尝试预取相邻层历史 Main KV。预取与 demand 共用 channel、plane、MSHR 和 KV cache，只有空闲 plane 的预估 sense 能落在已发 demand 的 sense 时间窗口内才发出。未来 demand、ECC 和内部传输仍可能竞争。结果分别记录 `prefetch_senses`、`prefetch_hits` 和 `prefetch_merges`。当前只读变体使用单层 lookahead 和受限 staging，尚未包含 prefill-guided selective write、NAND program/writeback 与 GC。 [SparseHBF](https://arxiv.org/abs/2612.15728)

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


## 可运行案例与结果

从仓库根目录运行以下命令。参数化 DSA、Kimi 和 GLM trace 案例需要安装 `frontend[glm-trace]`。

```sh
PYTHONPATH=frontend/src python3 frontend/tools/run_experiment.py \
  configs/experiments/decoder_multistep_probe.yaml \
  --runner build/gtsim_program --out validation/results/decoder-multistep
```

- [Sparse MLA 单变量对照](../configs/experiments/sparse_mla/) 共用一个软件配置和完整的逻辑索引序列。四个 FlashLab 案例仅切换调度和 cache。HBFine 与 FlashLab 的几何与拓扑不同，跨 backend 结果用于路径验收。FlashLab 在线模式在 NAND sense 发出时按所属页归类，合并的消费者共记一次。HBFine 与 FlashLab 既有路径报告已有总量，缺少页归属时 `nand_sensed_bytes_by_role` 为 `null`。
- [FlashLab 多步 decode](../configs/experiments/decoder_multistep_flashlab.yaml) 复用 simple HBM 探针的层序列和选择 seed。Main KV 与 Indexer Key 的历史页放在 HBF，追加状态保留在 HBM。该对照可核对两个 backend 的选择 hash。
- [DeepSeek v3.2 Attention 探针](../configs/experiments/deepseek_v32_attention_probe.yaml) 用固定 checkpoint 的维度，令两层各自执行 Indexer。探针配置使用 BF16 和 Top-K 64，测量范围为 Attention 子图。 [checkpoint 配置](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/ecea77f188a446a72e5edbc4b41de9c3764be7f0/config.json)
- [GLM-5.2 与 DeepSeek-V3.2 完整 forward 层](../configs/experiments/forward/) 采用各自 checkpoint 的层序、维度、Dense/MoE 分界和 Top-K 2048。用 `execution.layer_count` 选择 1、4 或 8 层，用 `batch_size`、`initial_context_length`、`steps` 改变执行窗口。两个配置从零基第 2 层起跑，4 层窗口包含 Dense 和 MoE。GLM 使用 checkpoint 的 IndexShare 关系，DeepSeek 每层重算 Indexer，MoE 每 token 的专家来自至多四个 group。单 request 与 batched 路径均在 GPU 执行 Router 和专家分组。配置采用 BF16 GEMM 权重及 FP8 KV/Indexer 存储，缺少量化 GEMM 以及数值精度模拟。 [GLM checkpoint 配置](https://huggingface.co/zai-org/GLM-5.2/blob/cf457fa734ab149ffef225f80893eb38c6ff5cdc/config.json) [DeepSeek checkpoint 配置](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/ecea77f188a446a72e5edbc4b41de9c3764be7f0/config.json)
- [Kimi KDA 递归窗口](../configs/experiments/kimi_kda_window.yaml) 选择 checkpoint 的第 1–3 层，使用已投影输入，测量状态读取、衰减、更新与输出收缩。每层和 request 拥有独立状态。MLA、输入投影、短卷积与 FFN 在该测量范围之外。 [checkpoint 配置](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/828c457507a517f8252384e73dd4f178cccfdbe2/config.json)
- [Kimi Linear 完整 forward 窗口](../configs/experiments/forward/kimi_linear.yaml) 从 checkpoint 第一层起跑，保留前三层 KDA、第四层 full MLA 的混合顺序，以及第一层 Dense FFN、后续层 MoE。KDA 包括 Q/K/V 投影、因果短卷积、门控、递归更新、输出归一化和投影。卷积与递归状态按层和 request 分区，在 decode steps 之间保留。Full MLA 对有效上下文发出连续 KV tile 读取，尾 tile 只加载有效行。历史状态由实验预初始化。 [checkpoint 实现](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/828c457507a517f8252384e73dd4f178cccfdbe2/modeling_kimi.py)

`resolved_config.json` 保存版本、输入、硬件配置和哈希，`selection.json` 保存可用的逻辑选择记录，`result.json` 保存模拟器结果，`metrics.json` 保存按 kernel、layer 和 step 汇总的指标。设置 `measure_selector: false` 可关闭逐操作时序采样。模拟周期是所选 timing 模板和硬件配置的结果。
