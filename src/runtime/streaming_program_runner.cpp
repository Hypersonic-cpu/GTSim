#include "runtime/streaming_program_runner.h"
#include "runtime/host_profile.h"

#include "memory/base.h"
#include "kernel_prefetch_session.h"
#include "lookahead_prefetch_session.h"
#include "stride_prefetch_session.h"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <experimental/scope>
#include <set>
#include <unordered_set>

namespace GTSim::ExecutionIR {

static std::map<std::string, std::uint64_t>
link_bytes(const MemorySystem& memory, int cycle) {
    const auto stats = memory.statistics(cycle);
    std::map<std::string, std::uint64_t> bytes;
    const auto add = [&](const std::string& name,
                         const D2DLinkStatistics& link) {
        bytes.emplace(name + "_forward", link.forward_bytes);
        bytes.emplace(name + "_reverse", link.reverse_bytes);
    };
    if (stats.has_gpu_to_hbm) add("gpu_to_hbm", stats.gpu_to_hbm);
    if (stats.has_gpu_to_hbf) add("gpu_to_hbf", stats.gpu_to_hbf);
    if (stats.has_hbm_to_hbf) add("hbm_to_hbf", stats.hbm_to_hbf);
    return bytes;
}

struct ProgramBeginWire {
    int protocol_version{};
    std::string stream_id;
    std::string symbol;
    int launch_overhead_cycles{};
    bool complete_at_last_node{};
    bool prioritize_hbf_demand{};
    std::string ideal_read_role, ideal_launch_suffix;
    std::vector<std::string> measure_operations;
    std::vector<std::string> measure_memory_operations;
};
struct TensorDefWire {
    int id{};
    std::string name;
    std::vector<std::uint64_t> shape, strides;
    std::string dtype, tier;
    bool preloaded{}, read_only{};
    std::optional<TileMajorLayout> tile_major;
    std::string role;
};
struct LaunchDefWire {
    std::string id, stream_id;
    std::uint64_t sequence{};
    std::vector<std::array<int, 2>> tensor_bindings;
    std::vector<std::string> read_aliases;
    std::optional<std::array<std::uint64_t, 2>> hbf_read_context;
    std::optional<std::array<int, 2>> hbf_lookahead_tensors;
};
struct CommandDefWire {
    std::string kind, target;
    std::vector<std::string> after;
};
struct PrefetchDefWire {
    std::string id;
    int tensor{};
    std::uint64_t offset{}, bytes{};
    std::optional<PrefetchBuffer> buffer;
};
struct KernelBeginWire {
    std::string launch_id, stream_id;
    std::uint64_t sequence{};
    std::vector<std::string> read_aliases;
    std::vector<std::array<int, 2>> tensor_bindings;
};
struct KernelDoneWire {
    std::string launch_id, stream_id;
    int complete_cycle{}, device_complete_cycle{};
};
struct KernelEndWire {
    std::size_t op_count{}, cta_count{};
    std::vector<int> outputs, partial_outputs;
};
struct InstructionBatchWire {
    std::vector<Instruction> instructions;
};
struct LookaheadBeginWire {
    int distance{};
};
struct LookaheadConsumersWire {
    std::vector<LookaheadConsumer> consumers;
};

namespace {

using CycleSpan = std::pair<int, int>;

std::uint64_t covered_cycles(std::vector<CycleSpan>& spans) {
    std::sort(spans.begin(), spans.end());
    std::uint64_t cycles = 0;
    int end = 0;
    for (const auto& [begin, stop] : spans) {
        cycles += std::max(0, stop - std::max(begin, end));
        end = std::max(end, stop);
    }
    return cycles;
}

// Use completed DAG timestamps only. In-flight coverage includes waiting for
// completion and is not a count of physical pipeline issue-busy cycles.
void measure_kernel(
    const DAG& dag, int sms, KernelTiming& timing,
    const TensorRegistry& tensors,
    const std::vector<std::string>& measured_operations,
    const std::vector<std::string>& measured_memory_operations) {
    std::map<std::string, std::map<int, std::vector<CycleSpan>>> pipeline_spans;
    std::map<int, CycleSpan> cta_spans;
    std::map<int, int> cta_sms;
    std::vector<std::pair<std::string, OperationTiming*>> prefixes;
    for (const auto& operation : measured_operations) {
        auto& measurement = timing.operations[operation];
        prefixes.emplace_back(timing.id + "_" + operation + "_", &measurement);
    }
    const auto measurement_for = [&](const DAGNode& node) -> OperationTiming* {
        for (const auto& [prefix, measurement] : prefixes) {
            if (node.name.starts_with(prefix)) return measurement;
        }
        return nullptr;
    };
    std::vector<std::pair<std::string, std::vector<MemoryOperationTiming>*>>
        memory_prefixes;
    for (const auto& operation : measured_memory_operations) {
        auto& samples = timing.memory_operations[operation];
        memory_prefixes.emplace_back(timing.id + "_" + operation + "_",
                                     &samples);
    }
    const DAGNode* last = nullptr;
    for (const auto* node : dag.nodes) {
        if (node->start < 0 || node->end < node->start) continue;
        if (auto* operation = measurement_for(*node)) {
            if (operation->start_cycle < 0 ||
                node->start < operation->start_cycle)
                operation->start_cycle = node->start;
            operation->end_cycle = std::max(operation->end_cycle, node->end);
            ++operation->instructions;
            operation->node_cycles += node->end - node->start;
        }
        auto [cta, inserted] = cta_spans.try_emplace(node->thread_block_id,
                                                     node->start, node->end);
        if (!inserted) {
            cta->second.first = std::min(cta->second.first, node->start);
            cta->second.second = std::max(cta->second.second, node->end);
        }
        cta_sms.try_emplace(node->thread_block_id, node->sm_id);
        const bool load = node->op_type == OpType::CP_DRAM2SRAM_TMA;
        const bool store = node->op_type == OpType::CP_SRAM2DRAM_TMA;
        const bool async_load = node->op_type == OpType::CP_DRAM2SRAM;
        if (load) ++timing.tma_load_operations;
        if (store) ++timing.tma_store_operations;
        if (node->op_type == OpType::WGMMA) ++timing.wgmma_warp_operations;
        if (load || store || async_load) {
            const auto bytes = std::uint64_t(node->tile.element_count()) *
                               bytes_per_element(node->data_type);
            if (async_load) {
                ++timing.async_load_operations;
                timing.async_load_bytes += bytes;
            } else {
                (load ? timing.tma_load_bytes : timing.tma_store_bytes) +=
                    bytes;
            }
            for (const auto& [prefix, samples] : memory_prefixes) {
                if (node->name.starts_with(prefix)) {
                    samples->push_back({
                        tensors.at(node->matrix_id).name,
                        node->thread_block_id,
                        node->tile.r_off,
                        node->tile.c_off,
                        node->tile.r,
                        node->tile.c,
                        bytes_per_element(node->data_type),
                        node->issue_cycle,
                        node->end,
                    });
                    break;
                }
            }
        }
        const auto pipeline = load || store ? "TMA" : node->pipeline_type;
        const auto unit =
            load || store ? node->sm_id : node->sm_id * 4 + node->warp_id % 4;
        pipeline_spans[pipeline][unit].emplace_back(node->start, node->end);
        if (!last || node->end > last->end) last = node;
    }
    timing.cta_count = cta_spans.size();
    std::map<int, std::vector<CycleSpan>> sm_spans;
    for (const auto& [cta, span] : cta_spans)
        sm_spans[cta_sms.at(cta)].push_back(span);
    timing.active_sms = sm_spans.size();
    for (auto& [sm, spans] : sm_spans)
        timing.active_sm_cycles += covered_cycles(spans);
    for (auto& [pipeline, units] : pipeline_spans) {
        std::uint64_t cycles = 0;
        for (auto& [unit, spans] : units) cycles += covered_cycles(spans);
        const auto unit_count = pipeline == "TMA" ? sms : sms * 4;
        const auto capacity = double(unit_count) * timing.device_cycles;
        if (capacity > 0)
            timing.pipeline_inflight_fraction[pipeline] = cycles / capacity;
    }

    // Trace the latest satisfied explicit predecessor of the last finishing
    // node. Wait gaps also include resource and scheduler contention.
    if (!last) return;
    timing.critical_path_cta = last->thread_block_id;
    std::map<int, std::uint64_t> iteration_cycles;
    int cursor = last->end;
    while (last) {
        const auto begin = std::min(last->start, cursor);
        const auto elapsed = cursor - begin;
        timing.dependency_path_cycles[last->pipeline_type] += elapsed;
        if (auto* operation = measurement_for(*last))
            operation->critical_path_cycles += elapsed;
        if (last->pipeline_iteration >= 0)
            iteration_cycles[last->pipeline_iteration] += elapsed;
        const DAGNode* predecessor = nullptr;
        int arrival = timing.start_cycle;
        const auto consider = [&](int id, bool issue) {
            const auto* candidate = dag.nodes.at(static_cast<std::size_t>(id));
            const int ready = !issue ? candidate->end
                              : candidate->tma_issue_complete_cycle >= 0
                                  ? candidate->tma_issue_complete_cycle
                                  : candidate->issue_cycle;
            if (ready > arrival && ready <= begin) {
                predecessor = candidate;
                arrival = ready;
            }
        };
        for (int id : last->depends_on) consider(id, false);
        for (int id : last->issue_depends_on) consider(id, true);
        timing.dependency_path_wait_cycles += begin - arrival;
        cursor = arrival;
        last = predecessor;
    }
    for (const auto& [iteration, cycles] : iteration_cycles) {
        if (cycles > timing.longest_path_iteration_cycles) {
            timing.longest_path_iteration = iteration;
            timing.longest_path_iteration_cycles = cycles;
        }
    }
}

DataType parse_dtype(const std::string& value) {
    if (value == "fp16") return DataType::FP16;
    if (value == "bf16") return DataType::BF16;
    if (value == "fp32") return DataType::FP32;
    if (value == "int32") return DataType::INT32;
    throw std::invalid_argument("unsupported program dtype " + value);
}

void require_type(const Message& message, std::string_view expected) {
    if (message.type != expected)
        throw std::invalid_argument("expected stream message " +
                                    std::string(expected) + ", got " +
                                    message.type);
}

} // namespace

StreamingProgramRunner::StreamingProgramRunner(SimulatorConfig config,
                                               FramedTransport& transport,
                                               int max_cycles)
    : config_(std::move(config)),
      transport_(transport),
      max_cycles_(max_cycles),
      registry_(config_.memory.address_layout) {
    if (max_cycles_ <= 0)
        throw std::invalid_argument("max_cycles must be positive");
}

void StreamingProgramRunner::receive_program_manifest() {
    const auto first = transport_.receive();
    require_type(first, "ProgramBegin");
    const auto begin = decode_message<ProgramBeginWire>(first);
    if (begin.protocol_version != static_cast<int>(kStreamProtocolVersion) ||
        begin.stream_id.empty() || begin.symbol.empty() ||
        begin.launch_overhead_cycles < 0)
        throw std::invalid_argument("unsupported or invalid ProgramBegin");
    stream_id_ = begin.stream_id;
    symbol_ = begin.symbol;
    launch_overhead_cycles_ = begin.launch_overhead_cycles;
    complete_at_last_node_ = begin.complete_at_last_node;
    ideal_read_role_ = begin.ideal_read_role;
    ideal_launch_suffix_ = begin.ideal_launch_suffix;
    measured_operations_ = begin.measure_operations;
    measured_memory_operations_ = begin.measure_memory_operations;
    if (begin.prioritize_hbf_demand) {
        if (config_.memory.hbf.backend != HBFBackend::HBFine)
            throw std::invalid_argument("HBF demand priority requires HBFine");
        config_.memory.hbf.controller.prioritize_demand = true;
    }

    std::map<MemoryTier, TensorPlacement> placement_policies;
    std::set<std::string> tensor_names;
    while (true) {
        const auto message = transport_.receive();
        if (message.type == "TensorDef") {
            const auto wire = decode_message<TensorDefWire>(message);
            if (wire.id < 0 || wire.name.empty() ||
                !tensor_names.insert(wire.name).second || wire.shape.empty() ||
                wire.shape.size() != 2 || wire.strides.size() != 2 ||
                !wire.shape[0] || !wire.shape[1] || wire.strides[1] != 1 ||
                wire.strides[0] != wire.shape[1])
                throw std::invalid_argument("invalid stream TensorDef");
            const auto dtype = parse_dtype(wire.dtype);
            const auto tier = parse_memory_tier(wire.tier);
            auto policy = placement_policies.find(tier);
            if (policy == placement_policies.end())
                policy =
                    placement_policies
                        .emplace(tier,
                                 make_tensor_placement(config_.memory, tier))
                        .first;
            policy->second(registry_,
                           TensorMetadata{wire.id, wire.name, 0, wire.shape,
                                          wire.strides, dtype, tier,
                                          wire.preloaded, wire.read_only,
                                          wire.tile_major, wire.role});
            const auto& allocated = registry_.at(wire.id);
            const auto logical_bytes =
                allocated.tile_major ? allocated.shape[0] * allocated.shape[1] *
                                           bytes_per_element(allocated.dtype)
                                     : allocated.byte_size();
            timing_.logical_allocated_bytes[memory_tier_name(
                allocated.initial_memory_tier)] += logical_bytes;
            timing_.tensor_addresses[wire.tier].emplace(
                wire.name, allocated.global_base_address);
            continue;
        }
        if (message.type == "LaunchDef") {
            const auto wire = decode_message<LaunchDefWire>(message);
            if (wire.id.empty() || wire.stream_id != stream_id_ ||
                launches_.contains(wire.id))
                throw std::invalid_argument(
                    "invalid/duplicate stream LaunchDef");
            LaunchDef launch;
            launch.id = wire.id;
            launch.stream_id = wire.stream_id;
            launch.sequence = wire.sequence;
            launch.read_aliases = wire.read_aliases;
            launch.hbf_read_context = wire.hbf_read_context;
            if (wire.hbf_lookahead_tensors) {
                const auto [source_id, target_id] = *wire.hbf_lookahead_tensors;
                const auto& source = registry_.at(source_id);
                const auto& target = registry_.at(target_id);
                if (!launch.hbf_read_context || source_id == target_id ||
                    source.initial_memory_tier != MemoryTier::HBF ||
                    target.initial_memory_tier != MemoryTier::HBF ||
                    !source.preloaded || !source.read_only ||
                    !target.preloaded || !target.read_only ||
                    source.shape != target.shape ||
                    source.strides != target.strides ||
                    source.dtype != target.dtype)
                    throw std::invalid_argument(
                        "invalid HBF lookahead tensor pair");
                launch.hbf_read_lookahead = HBFReadLookahead{
                    source.global_base_address, target.global_base_address,
                    source.byte_size()};
            }
            for (const auto& binding : wire.tensor_bindings)
                launch.bindings.emplace_back(binding[0], binding[1]);
            launches_.emplace(launch.id, launch);
            timing_.state_history[launch.id].push_back("CREATED");
            continue;
        }
        if (message.type == "PrefetchDef") {
            const auto wire = decode_message<PrefetchDefWire>(message);
            if (wire.id.empty() || wire.bytes == 0 ||
                !prefetch_regions_
                     .emplace(wire.id,
                              PrefetchDef{wire.id, wire.tensor, wire.offset,
                                          wire.bytes, wire.buffer})
                     .second)
                throw std::invalid_argument("invalid/duplicate PrefetchDef");
            const auto& tensor = registry_.at(wire.tensor);
            if (wire.offset > tensor.byte_size() ||
                wire.bytes > tensor.byte_size() - wire.offset)
                throw std::invalid_argument("prefetch region exceeds tensor");
            continue;
        }
        if (message.type == "CommandDef") {
            const auto wire = decode_message<CommandDefWire>(message);
            if (wire.kind.empty())
                throw std::invalid_argument("empty CommandDef");
            commands_.push_back({wire.kind, wire.target, wire.after});
            continue;
        }
        if (message.type == "ProgramReady") {
            const auto ready = decode_message<ProgramBeginWire>(message);
            if (ready.protocol_version != 0 &&
                ready.protocol_version !=
                    static_cast<int>(kStreamProtocolVersion))
                throw std::invalid_argument("ProgramReady version mismatch");
            break;
        }
        throw std::invalid_argument("unexpected manifest message " +
                                    message.type);
    }
    if (launches_.empty() || commands_.empty())
        throw std::invalid_argument("empty streaming program manifest");
    std::unordered_set<std::uint64_t> sequences;
    for (const auto& [id, launch] : launches_) {
        if (!sequences.insert(launch.sequence).second)
            throw std::invalid_argument("duplicate launch sequence");
        (void)id;
    }
    validate_commands();
    simulator_ = std::make_unique<Simulator>(config_, registry_);
    auto* gpu = simulator_->simulated_gpu;
    memory_ = gpu->memory_system.get();
    l2_ = gpu->l2;
}

void StreamingProgramRunner::validate_commands() const {
    std::unordered_set<std::string> submitted, active_aliases,
        started_prefetches, recorded;
    bool has_launch = false;
    for (const auto& command : commands_) {
        if (command.kind == "LaunchKernel") {
            if (!launches_.contains(command.target) ||
                !submitted.insert(command.target).second)
                throw std::invalid_argument("unknown/duplicate kernel launch");
            const auto& launch = launches_.at(command.target);
            for (const auto& alias : launch.read_aliases)
                if (!active_aliases.contains(alias))
                    throw std::invalid_argument(
                        "launch binds an inactive read alias");
            has_launch = true;
        } else if (command.kind == "Prefetch" ||
                   command.kind == "QueuePrefetch") {
            if (complete_at_last_node_)
                throw std::invalid_argument(
                    "DAG completion requires asynchronous kernel prefetch");
            if (!prefetch_regions_.contains(command.target) ||
                !started_prefetches.insert(command.target).second)
                throw std::invalid_argument(
                    "unknown or repeated prefetch region");
            active_aliases.insert(command.target);
        } else if (command.kind == "Release") {
            if (!has_launch || !active_aliases.erase(command.target))
                throw std::invalid_argument(
                    "release requires an active prefetch and an initialized "
                    "stream");
        } else if (command.kind == "RecordEvent") {
            if (command.target.empty() ||
                !recorded.insert(command.target).second)
                throw std::invalid_argument("empty/duplicate event");
        } else if (command.kind == "WaitEvent") {
            if (!recorded.contains(command.target))
                throw std::invalid_argument(
                    "wait before record or unknown event");
        } else if (command.kind == "StreamSynchronize") {
            if (!command.target.empty() && command.target != stream_id_)
                throw std::invalid_argument(
                    "synchronize targets another stream");
            if (command.target.empty() && !has_launch &&
                !active_aliases.empty())
                throw std::invalid_argument(
                    "prefetch synchronization requires an initialized stream");
        } else {
            throw std::invalid_argument("unsupported stream command");
        }
    }
    if (submitted.size() != launches_.size())
        throw std::invalid_argument("unsubmitted kernel launch");
}

void StreamingProgramRunner::start_prefetch(const CommandDef& command) {
    assert(memory_);
    const auto& region = prefetch_regions_.at(command.target);
    if (command.kind == "QueuePrefetch") {
        auto alias = memory_->enqueue_prefetch(region.tensor, region.offset,
                                               region.bytes, region.buffer);
        if (!alias.queue_id) {
            deferred_prefetches_.push_back(command.target);
            return;
        }
        const auto inserted = aliases_.emplace(command.target, alias).second;
        assert(inserted);
        (void)inserted;
        return;
    }
    const auto alias = memory_->reserve_prefetch(region.tensor, region.offset,
                                                 region.bytes, region.buffer);
    if (!alias.token)
        throw std::runtime_error("prefetch residency capacity exhausted");
    memory_->start_prefetch(alias);
    const auto inserted = aliases_.emplace(command.target, alias).second;
    assert(inserted);
    (void)inserted;
}

void StreamingProgramRunner::retry_deferred_prefetches() {
    while (!deferred_prefetches_.empty()) {
        const auto& id = deferred_prefetches_.front();
        const auto& region = prefetch_regions_.at(id);
        auto alias = memory_->enqueue_prefetch(region.tensor, region.offset,
                                               region.bytes, region.buffer);
        if (!alias.queue_id) return;
        const auto inserted = aliases_.emplace(id, alias).second;
        assert(inserted);
        (void)inserted;
        deferred_prefetches_.pop_front();
    }
}

void StreamingProgramRunner::synchronize_memory() {
    if (!memory_ || complete_at_last_node_) return;
    HostProfile::PhaseScope simulation(HostProfile::Phase::Simulation);
    while (simulator_->cycle < max_cycles_) {
        retry_deferred_prefetches();
        if (memory_->idle() && deferred_prefetches_.empty()) break;
        memory_->step(++simulator_->cycle);
    }
    if (!memory_->idle() || !deferred_prefetches_.empty())
        throw std::runtime_error("stream memory drain timed out");
    timing_.total_cycles = simulator_->cycle;
}

void StreamingProgramRunner::execute_launch(const LaunchDef& launch) {
    assert(simulator_ && !simulator_->dag);
    assert(launch.sequence == stream_state_.completed_launches);
    if (launch.hbf_read_context) {
        const auto [epoch, scope] = *launch.hbf_read_context;
        memory_->set_hbf_read_context(epoch, scope, launch.hbf_read_lookahead);
    }
    timing_.state_history.at(launch.id).push_back("QUEUED");
    transport_.send_json(make_typed_json(
        "RequestKernel", "{\"launch_id\":" + json_quote(launch.id) +
                             ",\"stream_id\":" + json_quote(stream_id_) + "}"));

    const auto first = transport_.receive();
    require_type(first, "KernelBegin");
    const auto wire = decode_message<KernelBeginWire>(first);
    bool bindings_match = wire.tensor_bindings.size() == launch.bindings.size();
    if (bindings_match) {
        for (std::size_t i = 0; i < wire.tensor_bindings.size(); ++i) {
            if (wire.tensor_bindings[i][0] != launch.bindings[i].first ||
                wire.tensor_bindings[i][1] != launch.bindings[i].second) {
                bindings_match = false;
                break;
            }
        }
    }
    if (wire.launch_id != launch.id || wire.stream_id != stream_id_ ||
        wire.sequence != launch.sequence || !bindings_match ||
        wire.read_aliases != launch.read_aliases)
        throw std::invalid_argument("KernelBegin does not match LaunchDef");
    KernelHeader header{
        wire.launch_id, wire.stream_id, wire.sequence, {}, wire.read_aliases};
    for (const auto& binding : wire.tensor_bindings)
        header.tensor_bindings.emplace_back(binding[0], binding[1]);
    KernelGraphBuilder builder(registry_, config_);
    builder.begin(std::move(header));
    std::unique_ptr<DAG> active_dag;
    std::unique_ptr<KernelPrefetchSession> panel;
    LookaheadPlan lookahead_plan;
    std::unique_ptr<LookaheadPrefetchSession> lookahead;
    [[maybe_unused]] auto cleanup = std::experimental::scope_exit([&] {
        builder.abort();
        memory_->clear_node_read_aliases();
        simulator_->node_completion_observer = {};
        simulator_->tma_issue_observer = {};
        if (active_dag) {
            panel.reset();
            simulator_.reset();
            // An attached graph is never detached on an exceptional or
            // timed-out launch.  Destroy the owner only after Simulator has
            // stopped observing it, so its raw dag pointer cannot dangle.
            active_dag.reset();
            memory_ = nullptr;
            l2_ = nullptr;
        }
    });
    while (true) {
        const auto message = transport_.receive();
        if (message.type == "CTA") {
            builder.add_cta(decode_message<CTA>(message));
        } else if (message.type == "InstructionBatch") {
            const auto batch = decode_message<InstructionBatchWire>(message);
            assert(!batch.instructions.empty() &&
                   batch.instructions.size() <= 512);
            for (const auto& instruction : batch.instructions)
                builder.add_instruction(instruction);
        } else if (message.type == "PrefetchWindow") {
            builder.add_prefetch_window(
                decode_message<PrefetchWindow>(message));
        } else if (message.type == "LookaheadBegin") {
            const auto wire = decode_message<LookaheadBeginWire>(message);
            if (lookahead_plan.distance || wire.distance < 1)
                throw std::invalid_argument("invalid LookaheadBegin");
            lookahead_plan.distance = wire.distance;
        } else if (message.type == "LookaheadSpan" && lookahead_plan.distance) {
            lookahead_plan.spans.push_back(
                decode_message<PrefetchRange>(message));
        } else if (message.type == "LookaheadRegion" &&
                   lookahead_plan.distance) {
            lookahead_plan.regions.push_back(
                decode_message<LookaheadRegion>(message));
        } else if (message.type == "LookaheadConsumers" &&
                   lookahead_plan.distance) {
            auto wire = decode_message<LookaheadConsumersWire>(message);
            for (auto& consumer : wire.consumers)
                lookahead_plan.consumers.push_back(std::move(consumer));
        } else if (message.type == "KernelEnd") {
            const auto end = decode_message<KernelEndWire>(message);
            KernelEnd contract{end.op_count, end.cta_count, end.outputs,
                               end.partial_outputs};
            auto built = builder.finish(contract);
            active_dag = std::move(built.dag);
            const bool ideal_launch = !ideal_launch_suffix_.empty() &&
                                      launch.id.ends_with(ideal_launch_suffix_);
            if (!ideal_read_role_.empty()) {
                for (auto* node : active_dag->nodes) {
                    if (node->op_type == OpType::CP_DRAM2SRAM_TMA &&
                        registry_.at(node->matrix_id).role ==
                            ideal_read_role_) {
                        node->op_type = OpType::BARRIER;
                        node->setup_latency = 0;
                    }
                }
            }
            std::vector<MemorySystem::ReadAlias> bindings;
            for (const auto& name : launch.read_aliases) {
                if (const auto found = aliases_.find(name);
                    found != aliases_.end())
                    bindings.push_back(found->second);
            }
            memory_->bind_read_aliases(std::move(bindings));

            if (lookahead_plan.distance && (!built.prefetch_windows.empty() ||
                                            !launch.read_aliases.empty()))
                throw std::invalid_argument("lookahead cannot be combined with "
                                            "another prefetch policy");
            if (!built.prefetch_windows.empty()) {
                memory_->prepare_node_read_aliases(active_dag->nodes.size());
                panel = std::make_unique<KernelPrefetchSession>(
                    *memory_, built.prefetch_windows, active_dag->nodes.size(),
                    launch.bindings, next_prefetch_epoch_, simulator_->cycle);
            }
            const auto traffic_before = memory_->tier_counters();
            if (lookahead_plan.distance) {
                memory_->prepare_node_read_aliases(active_dag->nodes.size());
                lookahead = std::make_unique<LookaheadPrefetchSession>(
                    *memory_, lookahead_plan, *active_dag, launch.bindings,
                    simulator_->cycle);
            }
            KernelTiming launch_timing;
            launch_timing.id = launch.id;
            launch_timing.state = "RUNNING";
            timing_.state_history.at(launch.id).push_back("RUNNING");
            launch_timing.launch_cycle = simulator_->cycle;
            launch_timing.background_at_launch =
                memory_->pending_background_requests();
            {
                HostProfile::PhaseScope simulation(
                    HostProfile::Phase::Simulation);
                for (int i = 0; i < launch_overhead_cycles_; ++i) {
                    if (simulator_->cycle >= max_cycles_)
                        throw std::runtime_error("launch overhead timeout");
                    memory_->step(++simulator_->cycle);
                }
            }
            launch_timing.start_cycle = simulator_->cycle;
            launch_timing.l2_lines_before = l2_->resident_line_count();
            const auto l2_before = l2_->read_counters();
            const auto hbf_pages_before = memory_->hbf_page_counters();
            const auto hbf_cache_before = l2_->hbf_residency_counters();
            const auto links_before = link_bytes(*memory_, simulator_->cycle);
            const auto background_before = memory_->background_cycles();
            if (!ideal_launch) simulator_->attach_graph(*active_dag);
            if (panel)
                simulator_->node_completion_observer = [&](int node, int now) {
                    panel->complete(node, now);
                };
            if (lookahead) {
                simulator_->tma_issue_observer = [&](int node, int now) {
                    lookahead->issue(node, active_dag->nodes.at(node)->sm_id,
                                     now);
                };
                simulator_->node_completion_observer = [&](int node, int now) {
                    lookahead->complete(node, now);
                };
            }
            std::optional<StridePrefetchSession> stride_prefetch;
            if ((config_.memory.hbf.stride_prefetch ||
                 config_.memory.hbf.oracle_prefetch) &&
                !ideal_launch) {
                if (lookahead || panel)
                    throw std::invalid_argument(
                        "HBF stride prefetch requires exclusive policy");
                stride_prefetch.emplace(*active_dag, registry_,
                                        *simulator_->simulated_gpu, config_);
            }
            const bool terminal =
                !ideal_launch && complete_at_last_node_ &&
                stream_state_.completed_launches + 1 == launches_.size();
            const bool finished =
                ideal_launch ||
                simulator_->run_active_graph(max_cycles_, false, !terminal);
            stride_prefetch.reset();
            if (!finished) throw std::runtime_error("kernel execution timeout");
            simulator_->node_completion_observer = {};
            simulator_->tma_issue_observer = {};
            if (panel) launch_timing.prefetch_windows = panel->finish();
            if (lookahead) launch_timing.prefetch_regions = lookahead->finish();
            launch_timing.l2_lines_after = l2_->resident_line_count();
            launch_timing.device_complete_cycle = simulator_->cycle;
            launch_timing.device_cycles =
                launch_timing.device_complete_cycle - launch_timing.start_cycle;
            const auto l2_after = l2_->read_counters();
            const auto hbf_pages_after = memory_->hbf_page_counters();
            const auto hbf_cache_after = l2_->hbf_residency_counters();
            launch_timing.l2_read_hit_bytes =
                l2_after.hit_bytes - l2_before.hit_bytes;
            launch_timing.l2_read_merged_bytes =
                l2_after.merged_bytes - l2_before.merged_bytes;
            launch_timing.l2_read_miss_bytes =
                l2_after.miss_bytes - l2_before.miss_bytes;
            launch_timing.hbf_l2_page_requests =
                hbf_pages_after.requests - hbf_pages_before.requests;
            launch_timing.hbf_l2_fill_bytes =
                hbf_pages_after.fill_bytes - hbf_pages_before.fill_bytes;
            launch_timing.hbf_l2_prefetch_pages =
                hbf_pages_after.prefetches - hbf_pages_before.prefetches;
            launch_timing.hbf_page_activity = {
                {"prefetch_attempts", hbf_pages_after.prefetch_attempts -
                                          hbf_pages_before.prefetch_attempts},
                {"prefetch_blocked_attempts",
                 hbf_pages_after.prefetch_blocked -
                     hbf_pages_before.prefetch_blocked},
                {"prefetch_resident", hbf_pages_after.prefetch_hits -
                                          hbf_pages_before.prefetch_hits},
                {"prefetch_duplicate",
                 hbf_pages_after.duplicate_prefetches -
                     hbf_pages_before.duplicate_prefetches},
                {"prefetch_promoted",
                 hbf_pages_after.promotions - hbf_pages_before.promotions},
                {"unique_demanded_pages", hbf_cache_after.unique_demand -
                                              hbf_cache_before.unique_demand},
                {"prefetch_useful", hbf_cache_after.useful_prefetch -
                                        hbf_cache_before.useful_prefetch},
                {"prefetch_evicted_before_use",
                 hbf_cache_after.evicted_prefetch -
                     hbf_cache_before.evicted_prefetch},
                {"in_flight_page_cycles",
                 hbf_pages_after.active_page_cycles -
                     hbf_pages_before.active_page_cycles},
                {"peak_in_flight_pages", hbf_pages_after.peak_in_flight},
                {"device_queue_wait_cycles",
                 hbf_pages_after.device_wait_cycles -
                     hbf_pages_before.device_wait_cycles},
            };
            measure_kernel(*active_dag, simulator_->config.num_sms,
                           launch_timing, registry_, measured_operations_,
                           measured_memory_operations_);
            if (terminal) {
                terminal_dag_ = std::move(active_dag);
            } else {
                if (!ideal_launch) simulator_->detach_graph();
                active_dag.reset();
            }
            launch_timing.complete_cycle =
                std::max(simulator_->cycle, simulator_->memory_drain_cycle);
            for (const auto& [name, after] :
                 link_bytes(*memory_, launch_timing.complete_cycle))
                launch_timing.link_bytes.emplace(name,
                                                 after - links_before.at(name));
            if (!ideal_launch)
                launch_timing.background_compute_cycles =
                    simulator_->background_cycles_at_device_complete -
                    background_before;
            for (const auto& [tier, after] : memory_->tier_counters()) {
                const auto& before = traffic_before.at(tier);
                auto& delta = launch_timing.memory[memory_tier_name(tier)];
                delta.read_bytes = after.read_bytes - before.read_bytes;
                delta.write_bytes = after.write_bytes - before.write_bytes;
                delta.read_completions =
                    after.read_completions - before.read_completions;
                delta.read_latency_cycles =
                    after.read_latency_cycles - before.read_latency_cycles;
                delta.unadmitted_alias_read_bytes =
                    after.unadmitted_alias_read_bytes -
                    before.unadmitted_alias_read_bytes;
                delta.unadmitted_alias_read_requests =
                    after.unadmitted_alias_read_requests -
                    before.unadmitted_alias_read_requests;
                delta.gauges = after.device.gauges;
                for (const auto& [name, value] : after.device.cumulative)
                    delta.counters.emplace(
                        name, value - before.device.cumulative.at(name));
                for (std::size_t unit = 0;
                     unit < after.device.unit_busy_ticks.size(); ++unit) {
                    const auto ticks = after.device.unit_busy_ticks[unit] -
                                       before.device.unit_busy_ticks.at(unit);
                    if (ticks) {
                        delta.active_units.push_back(unit);
                        delta.unit_busy_ticks.emplace(unit, ticks);
                    }
                }
            }
            launch_timing.background_at_completion =
                memory_->pending_background_requests();
            launch_timing.state = "COMPLETED";
            timing_.state_history.at(launch.id).push_back("COMPLETED");
            timing_.per_kernel.push_back(launch_timing);
            simulator_->cycle = launch_timing.complete_cycle;
            timing_.total_cycles = simulator_->cycle;
            ++stream_state_.completed_launches;
            stream_state_.last_completion_cycle = launch_timing.complete_cycle;
            transport_.send_json(make_typed_json(
                "KernelDone",
                "{\"launch_id\":" + json_quote(launch.id) + ",\"stream_id\":" +
                    json_quote(stream_id_) + ",\"complete_cycle\":" +
                    std::to_string(launch_timing.complete_cycle) +
                    ",\"device_complete_cycle\":" +
                    std::to_string(launch_timing.device_complete_cycle) + "}"));
            return;
        } else {
            throw std::invalid_argument("unexpected kernel message " +
                                        message.type);
        }
    }
}

void StreamingProgramRunner::execute_command(const CommandDef& command) {
    retry_deferred_prefetches();
    if (command.kind == "LaunchKernel") {
        execute_launch(launches_.at(command.target));
    } else if (command.kind == "Prefetch" || command.kind == "QueuePrefetch") {
        start_prefetch(command);
    } else if (command.kind == "Release") {
        if (const auto active = aliases_.find(command.target);
            active != aliases_.end()) {
            memory_->release_prefetch(active->second);
            aliases_.erase(active);
        } else {
            const auto deferred =
                std::find(deferred_prefetches_.begin(),
                          deferred_prefetches_.end(), command.target);
            assert(deferred != deferred_prefetches_.end());
            deferred_prefetches_.erase(deferred);
        }
        timing_.prefetch_release_cycles.emplace(command.target,
                                                simulator_->cycle);
    } else if (command.kind == "StreamSynchronize") {
        synchronize_memory();
    } else if (command.kind == "RecordEvent") {
        const auto inserted =
            events_.emplace(command.target, timing_.total_cycles).second;
        assert(inserted);
        (void)inserted;
        timing_.events[command.target] = timing_.total_cycles;
    } else if (command.kind == "WaitEvent") {
        const auto event_cycle = events_.at(command.target);
        assert(event_cycle <= timing_.total_cycles);
        (void)event_cycle;
    } else {
        assert(false && "unsupported stream command");
    }
}

ProgramTiming StreamingProgramRunner::run() {
    HostProfile::PhaseScope program(HostProfile::Phase::Program);
    try {
        receive_program_manifest();
        for (const auto& command : commands_) execute_command(command);
        const auto end = transport_.receive();
        require_type(end, "ProgramEnd");
        synchronize_memory();
        timing_.link_bytes = link_bytes(*memory_, timing_.total_cycles);
        if (registry_.address_layout().enabled) {
            for (const auto tier : {MemoryTier::HBM, MemoryTier::HBF})
                timing_.reserved_bytes.emplace(memory_tier_name(tier),
                                               registry_.reserved_bytes(tier));
        }
        timing_.memory_bandwidth = memory_->bandwidth_samples();
        timing_.background_cycles = memory_->background_cycles();
        timing_.prefetch_capacity_stalls = memory_->prefetch_capacity_stalls();
        timing_.prefetch_canceled = memory_->prefetch_canceled();
        const auto tier_stats = memory_->tier_counters();
        for (const auto& [tier, stats] : tier_stats) {
            const std::string name = memory_tier_name(tier);
            timing_.traffic_bytes.emplace(name + "_read", stats.read_bytes);
            timing_.traffic_bytes.emplace(name + "_write", stats.write_bytes);
        }
        timing_.persistent_gpu = timing_.persistent_memory =
            timing_.persistent_l2 = timing_.stable_allocations = true;
        const auto& hbf_counters =
            tier_stats.at(MemoryTier::HBF).device.cumulative;
        timing_.prefetch_stats.queued = hbf_counters.contains("prefetch_queued")
                                            ? hbf_counters.at("prefetch_queued")
                                            : 0;
        timing_.prefetch_stats.admitted =
            hbf_counters.contains("prefetch_started")
                ? hbf_counters.at("prefetch_started")
                : 0;
        timing_.prefetch_stats.completed =
            hbf_counters.contains("prefetch_completed")
                ? hbf_counters.at("prefetch_completed")
                : 0;
        timing_.prefetch_stats.resident_read_bytes =
            hbf_counters.contains("resident_read_bytes")
                ? hbf_counters.at("resident_read_bytes")
                : 0;
        timing_.prefetch_stats.fallback_read_bytes =
            hbf_counters.contains("fallback_read_bytes")
                ? hbf_counters.at("fallback_read_bytes")
                : 0;
        timing_.prefetch_stats.canceled = timing_.prefetch_canceled;
        transport_.send_json(make_typed_json(
            "ProgramDone", "{\"symbol\":" + json_quote(symbol_) +
                               ",\"total_cycles\":" +
                               std::to_string(timing_.total_cycles) + "}"));
        return timing_;
    } catch (const std::exception& error) {
        try {
            transport_.send_json(make_typed_json(
                "Error", "{\"code\":\"execution_error\",\"message\":" +
                             json_quote(error.what()) + "}"));
        } catch (...) {
        }
        throw;
    }
}
} // namespace GTSim::ExecutionIR
