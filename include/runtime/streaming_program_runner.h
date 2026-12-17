#pragma once

#include "execution_ir/kernel_graph_builder.h"
#include "runtime/program_timing.h"
#include "runtime/stream_protocol.h"

#include <unordered_map>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace GTSim::ExecutionIR {

class StreamingProgramRunner {
public:
    StreamingProgramRunner(SimulatorConfig config, FramedTransport& transport,
                           int max_cycles = 100000000);

    ProgramTiming run();

private:
    struct LaunchDef {
        std::string id;
        std::string stream_id;
        std::uint64_t sequence{};
        std::vector<std::pair<int, int>> bindings;
        std::vector<std::string> read_aliases;
        std::optional<std::array<std::uint64_t, 2>> hbf_read_context;
        std::optional<HBFReadLookahead> hbf_read_lookahead;
    };
    struct CommandDef {
        std::string kind;
        std::string target;
        std::vector<std::string> after;
    };
    struct PrefetchDef {
        std::string id;
        int tensor{};
        std::uint64_t offset{}, bytes{};
        std::optional<PrefetchBuffer> buffer;
    };

    SimulatorConfig config_;
    FramedTransport& transport_;
    int max_cycles_;
    std::string symbol_, stream_id_;
    int launch_overhead_cycles_{};
    bool complete_at_last_node_{};
    std::string ideal_read_role_, ideal_launch_suffix_;
    std::vector<std::string> measured_operations_;
    std::vector<std::string> measured_memory_operations_;
    TensorRegistry registry_;
    // The final graph may have outstanding traffic when its output is ready.
    // It remains attached until GPU destruction, which precedes graph destruction.
    std::unique_ptr<DAG> terminal_dag_;
    std::unique_ptr<Simulator> simulator_;
    MemorySystem* memory_{};
    L2Cache* l2_{};
    std::unordered_map<std::string, LaunchDef> launches_;
    std::vector<CommandDef> commands_;
    std::unordered_map<std::string, PrefetchDef> prefetch_regions_;
    std::unordered_map<std::string, MemorySystem::ReadAlias> aliases_;
    std::deque<std::string> deferred_prefetches_;
    std::unordered_map<std::string, int> events_;
    struct StreamState {
        std::uint64_t completed_launches{};
        std::int64_t last_completion_cycle{};
    } stream_state_;
    ProgramTiming timing_;
    std::uint64_t next_prefetch_epoch_{};

    void receive_program_manifest();
    void validate_commands() const;
    void execute_command(const CommandDef& command);
    void execute_launch(const LaunchDef& launch);
    void start_prefetch(const CommandDef& command);
    void retry_deferred_prefetches();
    void synchronize_memory();
};

} // namespace GTSim::ExecutionIR
