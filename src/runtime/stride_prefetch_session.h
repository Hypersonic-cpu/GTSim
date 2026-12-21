#pragma once

#include "simulator.h"

namespace GTSim {

class StridePrefetchSession {
    static constexpr std::uint64_t page_bytes = 4096;

    struct Step {
        int tensor, iteration, row, rows;
        std::vector<std::uint64_t> pages;
        std::size_t stream_end{};
        std::size_t next_prefetch{};
    };

    struct Position {
        std::size_t step{};
        bool trigger{};
    };

    GPU& gpu_;
    L2Cache& l2_;
    double target_pages_;
    std::vector<Position> positions_;
    std::vector<Step> steps_;

    static void add_pages(Step& step, const TensorMetadata& tensor, const Tile& tile) {
        const std::uint64_t element_bytes = bytes_per_element(tensor.dtype);
        const auto append = [&](std::uint64_t first, std::uint64_t last) {
            first = (tensor.global_base_address + first * element_bytes) / page_bytes;
            last = (tensor.global_base_address + last * element_bytes) / page_bytes;
            for (auto page = first; page <= last; ++page)
                step.pages.push_back(page * page_bytes);
        };
        const std::uint64_t row = tile.off(0), col = tile.off(1);
        const std::uint64_t row_end = row + tile.dim(0), col_end = col + tile.dim(1);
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
                    const auto index = k * tensor.strides[0] + n * tensor.strides[1];
                    append(index, index);
                }
            }
        }
    }

public:
    StridePrefetchSession(const DAG& graph, const TensorRegistry& tensors,
                          GPU& gpu, const SimulatorConfig& config)
        : gpu_(gpu), l2_(*gpu.l2),
          target_pages_(2 * std::min(config.memory.hbf.read_bw_GBps,
                                     config.memory.gpu_to_hbm.bandwidth_GBps) *
                        config.memory.hbf.controller.sense_latency_us * 1000 / page_bytes),
          positions_(graph.nodes.size()) {
        std::map<std::pair<int, int>, std::vector<const DAGNode*>> loads;
        for (const auto* node : graph.nodes) {
            if (node->op_type != OpType::CP_DRAM2SRAM_TMA || node->pipeline_iteration < 0)
                continue;
            const auto& tensor = tensors.at(node->matrix_id);
            if (tensor.initial_memory_tier != MemoryTier::HBF || !tensor.read_only ||
                !tensor.preloaded || tensor.global_base_address % page_bytes)
                continue;
            if (tensor.tile_major &&
                tensor.tile_major->tile_k * tensor.tile_major->tile_n *
                    bytes_per_element(tensor.dtype) != page_bytes)
                continue;
            loads[{node->thread_block_id, node->matrix_id}].push_back(node);
        }
        for (const auto& [stream, nodes] : loads) {
            auto begin = steps_.size();
            const auto close = [&] {
                for (auto i = begin; i < steps_.size(); ++i)
                    steps_[i].stream_end = steps_.size();
                begin = steps_.size();
            };
            for (const auto* node : nodes) {
                const auto iteration = node->pipeline_iteration;
                const auto row = node->tile.off(0), height = node->tile.dim(0);
                const bool new_step = begin == steps_.size() ||
                    iteration != steps_.back().iteration || row != steps_.back().row;
                if (new_step) {
                    if (begin != steps_.size() &&
                        (iteration != steps_.back().iteration + 1 ||
                         row != steps_.back().row + steps_.back().rows))
                        close();
                    steps_.push_back({stream.second, iteration, row, height, {}});
                    positions_[node->id] = {steps_.size() - 1, true};
                }
                add_pages(steps_.back(), tensors.at(stream.second), node->tile);
            }
            close();
        }
        for (auto& step : steps_) {
            auto& pages = step.pages;
            std::sort(pages.begin(), pages.end());
            pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        }
    }

    void issue(int node) {
        const auto position = positions_.at(node);
        if (!position.trigger) return;
        const auto& demand = steps_[position.step];
        std::size_t active = 0;
        for (const auto* sm : gpu_.sms) active += sm->resident_tb_ids.size();
        const auto wave = std::max<std::size_t>(1, active * demand.pages.size());
        const auto remaining = demand.stream_end - position.step - 1;
        const auto depth = static_cast<std::size_t>(
            std::min<double>(remaining, target_pages_ / wave));
        const auto first = position.step + 1;
        for (auto i = first; i <= position.step + depth; ++i) {
            auto& step = steps_[i];
            while (step.next_prefetch < step.pages.size()) {
                if (!l2_.prefetch_hbf_page(step.tensor, step.pages[step.next_prefetch]))
                    return;
                ++step.next_prefetch;
            }
        }
    }
};

}
