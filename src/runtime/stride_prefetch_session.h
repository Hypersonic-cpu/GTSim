#pragma once

#include "simulator.h"

#include <set>

namespace GTSim {

class StridePrefetchSession {
    static constexpr std::uint64_t page_bytes = 4096;

    struct Step {
        int iteration, row, rows;
        std::size_t ordinal;
        std::vector<std::uint64_t> pages;
        std::size_t stream{};
        std::size_t next_prefetch{};
    };

    struct Candidate {
        double use_cycle;
        std::size_t sequence, stream;

        bool operator<(const Candidate& other) const {
            return std::pair{use_cycle, sequence} <
                   std::pair{other.use_cycle, other.sequence};
        }
    };

    struct Stream {
        std::size_t end;
        std::size_t observed{}, next{}, limit{};
        int observation_cycle{};
        double cycles_per_step{};
        std::optional<Candidate> candidate;
    };

    GPU& gpu_;
    MemorySystem& controller_;
    double prefetch_rate_;
    double target_pages_;
    double prefetch_credit_{1};
    int last_pump_cycle_{-1};
    std::vector<std::size_t> positions_;
    std::vector<Step> steps_;
    std::vector<Stream> streams_;
    std::set<Candidate> candidates_;
    std::size_t next_sequence_{};
    std::vector<std::uint64_t> oracle_pages_;
    std::size_t oracle_cursor_{};
    bool oracle_;

    static void add_pages(Step& step, const TensorMetadata& tensor,
                          const Tile& tile) {
        const std::uint64_t element_bytes = bytes_per_element(tensor.dtype);
        const auto append = [&](std::uint64_t first, std::uint64_t last) {
            first = (tensor.global_base_address + first * element_bytes) /
                    page_bytes;
            last = (tensor.global_base_address + last * element_bytes) /
                   page_bytes;
            for (auto page = first; page <= last; ++page)
                step.pages.push_back(page * page_bytes);
        };
        const std::uint64_t row = tile.off(0), col = tile.off(1);
        const std::uint64_t row_end = row + tile.dim(0),
                            col_end = col + tile.dim(1);
        if (const auto& layout = tensor.tile_major) {
            for (auto k = row; k < row_end;) {
                for (auto n = col; n < col_end;
                     n += layout->tile_n - n % layout->tile_n) {
                    append(layout->offset(k, n, tensor.shape[1]),
                           layout->offset(k, n, tensor.shape[1]));
                }
                const auto local = k % layout->matrix_k;
                k += std::min(layout->tile_k - local % layout->tile_k,
                              layout->matrix_k - local);
            }
        } else if (tensor.strides[1] == 1) {
            for (auto k = row; k < row_end; ++k)
                append(k * tensor.strides[0] + col,
                       k * tensor.strides[0] + col_end - 1);
        } else if (tensor.strides[0] == 1) {
            for (auto n = col; n < col_end; ++n)
                append(n * tensor.strides[1] + row,
                       n * tensor.strides[1] + row_end - 1);
        } else {
            for (auto k = row; k < row_end; ++k) {
                for (auto n = col; n < col_end; ++n) {
                    const auto index =
                        k * tensor.strides[0] + n * tensor.strides[1];
                    append(index, index);
                }
            }
        }
    }

public:
    StridePrefetchSession(const DAG& graph, const TensorRegistry& tensors,
                          GPU& gpu, const SimulatorConfig& config)
        : gpu_(gpu),
          controller_(*gpu.memory_system),
          prefetch_rate_(std::min(config.memory.hbf.read_bw_GBps,
                                  config.memory.gpu_to_hbm.bandwidth_GBps) *
                         1000 / config.core_frequency_mhz / page_bytes),
          target_pages_(2 * prefetch_rate_ * config.core_frequency_mhz *
                        config.memory.hbf.controller.sense_latency_us),
          positions_(graph.nodes.size(), graph.nodes.size()),
          oracle_(config.memory.hbf.oracle_prefetch) {
        std::map<std::pair<int, int>, std::vector<const DAGNode*>> loads;
        for (const auto* node : graph.nodes) {
            if (node->op_type != OpType::CP_DRAM2SRAM_TMA ||
                node->pipeline_iteration < 0)
                continue;
            const auto& tensor = tensors.at(node->matrix_id);
            if (tensor.initial_memory_tier != MemoryTier::HBF ||
                !tensor.read_only || !tensor.preloaded ||
                tensor.global_base_address % page_bytes)
                continue;
            if (tensor.tile_major && tensor.tile_major->tile_k *
                                             tensor.tile_major->tile_n *
                                             bytes_per_element(tensor.dtype) !=
                                         page_bytes)
                continue;
            loads[{node->thread_block_id, node->matrix_id}].push_back(node);
        }
        for (const auto& [stream, nodes] : loads) {
            auto begin = steps_.size();
            const auto cta_begin = begin;
            const auto close = [&] {
                if (begin == steps_.size()) return;
                streams_.push_back(
                    Stream{.end = steps_.size(), .candidate = std::nullopt});
                begin = steps_.size();
            };
            for (const auto* node : nodes) {
                const auto iteration = node->pipeline_iteration;
                const auto row = node->tile.off(0), height = node->tile.dim(0);
                const bool new_step = begin == steps_.size() ||
                                      iteration != steps_.back().iteration ||
                                      row != steps_.back().row;
                if (new_step) {
                    if (begin != steps_.size() &&
                        (iteration != steps_.back().iteration + 1 ||
                         row != steps_.back().row + steps_.back().rows))
                        close();
                    steps_.push_back({iteration,
                                      row,
                                      height,
                                      steps_.size() - cta_begin,
                                      {},
                                      streams_.size()});
                }
                positions_[node->id] = steps_.size() - 1;
                add_pages(steps_.back(), tensors.at(stream.second), node->tile);
            }
            close();
        }
        for (auto& step : steps_) {
            auto& pages = step.pages;
            std::sort(pages.begin(), pages.end());
            pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        }
        if (oracle_) {
            std::stable_sort(steps_.begin(), steps_.end(),
                             [](const auto& a, const auto& b) {
                                 return a.ordinal < b.ordinal;
                             });
            std::unordered_set<std::uint64_t> seen;
            for (const auto& step : steps_)
                for (const auto page : step.pages)
                    if (seen.insert(page).second) oracle_pages_.push_back(page);
            controller_.l2()->set_hbf_oracle_page_order(oracle_pages_);
        } else {
            controller_.set_hbf_page_consumer_observer(
                [this](int node, int cycle) { observe_demand(node, cycle); });
        }
        controller_.set_hbf_prefetch_pump([this](int cycle) { pump(cycle); });
    }

    StridePrefetchSession(const StridePrefetchSession&) = delete;
    StridePrefetchSession& operator=(const StridePrefetchSession&) = delete;

    ~StridePrefetchSession() {
        if (oracle_) controller_.l2()->set_hbf_oracle_page_order({});
        controller_.set_hbf_page_consumer_observer({});
        controller_.set_hbf_prefetch_pump({});
    }

private:
    void queue_candidate(std::size_t id) {
        auto& stream = streams_[id];
        while (stream.next < stream.limit &&
               steps_[stream.next].next_prefetch ==
                   steps_[stream.next].pages.size())
            ++stream.next;
        if (stream.next == stream.limit) return;
        const auto distance = stream.next - stream.observed;
        stream.candidate = Candidate{stream.observation_cycle +
                                         distance * stream.cycles_per_step,
                                     next_sequence_++, id};
        candidates_.insert(*stream.candidate);
    }

    void observe_demand(int node, int current_cycle) {
        if (node < 0) return;
        const auto position = positions_.at(node);
        if (position >= steps_.size()) return;
        const auto& demand = steps_[position];
        auto& stream = streams_[demand.stream];
        if (stream.limit && position <= stream.observed) return;
        if (stream.candidate) candidates_.erase(*stream.candidate);
        stream.candidate.reset();

        std::size_t active = 0;
        for (const auto* sm : gpu_.sms) active += sm->resident_tb_ids.size();
        const auto wave =
            std::max<std::size_t>(1, active * demand.pages.size());
        const auto remaining = stream.end - position - 1;
        const auto depth = static_cast<std::size_t>(
            std::min<double>(remaining, target_pages_ / wave));
        stream.observed = position;
        stream.observation_cycle = current_cycle;
        stream.cycles_per_step = wave / prefetch_rate_;
        stream.next = position + 1;
        stream.limit = stream.next + depth;
        queue_candidate(demand.stream);
    }

    void pump(int current_cycle) {
        if (oracle_) {
            while (oracle_cursor_ < oracle_pages_.size() &&
                   controller_.prefetch_hbf_page(oracle_pages_[oracle_cursor_],
                                                 current_cycle))
                ++oracle_cursor_;
            return;
        }
        if (last_pump_cycle_ >= 0)
            prefetch_credit_ =
                std::min(std::max(2.0, prefetch_rate_),
                         prefetch_credit_ + (current_cycle - last_pump_cycle_) *
                                                prefetch_rate_);
        last_pump_cycle_ = current_cycle;

        while (prefetch_credit_ >= 1 && !candidates_.empty()) {
            const auto first = candidates_.begin();
            const auto id = first->stream;
            auto& stream = streams_[id];
            auto& step = steps_[stream.next];
            const auto issued = controller_.hbf_page_counters().prefetches;
            if (!controller_.prefetch_hbf_page(step.pages[step.next_prefetch],
                                               current_cycle))
                return;
            if (controller_.hbf_page_counters().prefetches != issued)
                --prefetch_credit_;
            ++step.next_prefetch;
            candidates_.erase(first);
            stream.candidate.reset();
            queue_candidate(id);
        }
    }
};

} // namespace GTSim
