#pragma once

#include "runtime/host_profile.h"
#include "dag_node.h"
#include "mem_conf.h"
#include "memory/base.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iostream>
#include <array>
#include <list>
#include <limits>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace GTSim {
// Memory subsystem (SRAM) with queues and bandwidth modeling
class Memory {
public:
    int memory_latency;
    int memory_bandwidth;
    int memory_queue_depth;

    // Read queue (for ld.sram2reg and cp.dram2sram)
    std::vector<std::tuple<std::vector<int>, int, int>>
        memory_queue; // (node_ids, bytes, complete_cycle)
    int memory_occupied_until;

    // Write queue (for st.reg2sram - separate port)
    std::vector<std::tuple<std::vector<int>, int, int>> memory_write_queue;
    int memory_write_queue_depth;
    int memory_write_bandwidth;
    int memory_write_occupied_until;

    // Bank conflict statistics
    int total_bank_conflict_cycles;
    int num_loads_with_conflicts;

    Memory(int latency, int bandwidth, int depth)
        : memory_latency(latency),
          memory_bandwidth(bandwidth),
          memory_queue_depth(depth),
          memory_occupied_until(0),
          memory_write_queue_depth(depth),
          memory_write_bandwidth(bandwidth),
          memory_write_occupied_until(0),
          total_bank_conflict_cycles(0),
          num_loads_with_conflicts(0) {}

    // Check if queue is full
    bool is_full(bool is_write = false) const {
        if (is_write) {
            return memory_write_queue.size() >=
                   static_cast<size_t>(memory_write_queue_depth);
        } else {
            return memory_queue.size() >=
                   static_cast<size_t>(memory_queue_depth);
        }
    }

    // Enqueue a memory request
    bool enqueue(int node_id, int bytes_val, int current_cycle,
                 int bank_conflict_factor = 0, bool is_write = false) {
        if (is_write) {
            return enqueue_write({node_id}, bytes_val, current_cycle,
                                 bank_conflict_factor);
        }
        // Track bank conflict statistics (only for reads)
        if (bank_conflict_factor > 0) {
            total_bank_conflict_cycles += bank_conflict_factor;
            num_loads_with_conflicts++;
        }
        return enqueue_read({node_id}, bytes_val, current_cycle,
                            bank_conflict_factor);
    }

    // Process queues and return completed node IDs
    std::vector<int> step(int current_cycle) {
        std::vector<int> completed;

        // Compact in place: retain request order without allocating and copying
        // every pending request's node-ID vector on every cycle.
        const auto drain = [&](auto& queue) {
            queue.erase(std::remove_if(queue.begin(), queue.end(),
                                       [&](const auto& entry) {
                                           const auto& [node_ids, bytes_val,
                                                        complete_cycle] = entry;
                                           (void)bytes_val;
                                           if (current_cycle < complete_cycle)
                                               return false;
                                           completed.insert(completed.end(),
                                                            node_ids.begin(),
                                                            node_ids.end());
                                           return true;
                                       }),
                        queue.end());
        };
        drain(memory_queue);
        drain(memory_write_queue);

        return completed;
    }

private:
    // Enqueue read request
    bool enqueue_read(const std::vector<int>& node_ids, int bytes_val,
                      int current_cycle, int bank_conflict_factor = 0) {
        if (is_full(false)) return false;

        // Calculate timing: T_sum = T_frontend + T_queuing + T_data + T_bank_conflict
        int T_frontend = memory_latency;
        int T_queuing = 0;

        if (current_cycle + T_frontend < memory_occupied_until) {
            T_queuing = memory_occupied_until - (current_cycle + T_frontend);
        }

        int T_data = static_cast<int>(
            std::ceil(static_cast<double>(bytes_val) / memory_bandwidth));
        int T_bank_conflict = bank_conflict_factor;

        int T_sum = T_frontend + T_queuing + T_data + T_bank_conflict;
        int complete_cycle = current_cycle + T_sum;

        memory_occupied_until =
            current_cycle + T_frontend + T_queuing + T_data + T_bank_conflict;
        memory_queue.push_back({node_ids, bytes_val, complete_cycle});

        return true;
    }

    // Enqueue write request (no bank conflicts)
    bool enqueue_write(const std::vector<int>& node_ids, int bytes_val,
                       int current_cycle, int bank_conflict_factor = 0) {
        if (is_full(true)) return false;

        int T_frontend = memory_latency;
        int T_queuing = 0;

        if (current_cycle + T_frontend < memory_write_occupied_until) {
            T_queuing =
                memory_write_occupied_until - (current_cycle + T_frontend);
        }

        int T_data = static_cast<int>(
            std::ceil(static_cast<double>(bytes_val) / memory_write_bandwidth));
        int T_bank_conflict = bank_conflict_factor;
        int T_sum = T_frontend + T_queuing + T_data + T_bank_conflict;
        int complete_cycle = current_cycle + T_sum;

        memory_write_occupied_until =
            current_cycle + T_frontend + T_queuing + T_data + T_bank_conflict;
        memory_write_queue.push_back({node_ids, bytes_val, complete_cycle});

        return true;
    }
};

inline int tile_ndims(const Tile& tile) {
    return tile.ndims > 0 ? tile.ndims : 2;
}

inline bool layout_is_row_major(const DAGNode& node) {
    return node.layout == Layout::RowMajor;
}

inline int tile_total_elements(const Tile& tile) {
    if (tile.empty()) {
        return 0;
    }
    return tile.element_count();
}

inline void compute_matrix_strides(const DAGNode& node, int ndims,
                                   int* strides) {
    for (int i = 0; i < Tile::kMaxDims; ++i) {
        strides[i] = 0;
    }

    bool have_all = true;
    for (int i = 0; i < ndims; ++i) {
        if (node.matrix_strides[i] <= 0) {
            have_all = false;
            break;
        }
    }

    if (have_all) {
        for (int i = 0; i < ndims; ++i) {
            strides[i] = node.matrix_strides[i];
        }
        return;
    }

    if (ndims == 2 && node.matrix_leading_dim > 0) {
        if (layout_is_row_major(node)) {
            strides[0] = node.matrix_leading_dim;
            strides[1] = 1;
        } else {
            strides[0] = 1;
            strides[1] = node.matrix_leading_dim;
        }
        return;
    }

    if (layout_is_row_major(node)) {
        strides[ndims - 1] = 1;
        for (int i = ndims - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * node.tile.dim(i + 1);
        }
    } else {
        strides[0] = 1;
        for (int i = 1; i < ndims; ++i) {
            strides[i] = strides[i - 1] * node.tile.dim(i - 1);
        }
    }
}

inline bool has_explicit_strides(const DAGNode& node, int ndims) {
    for (int i = 0; i < ndims; ++i) {
        if (node.matrix_strides[i] <= 0) return false;
    }
    return ndims > 0;
}

inline void compute_dim_order(const DAGNode& node, const int* strides,
                              int ndims, int* order) {
    for (int i = 0; i < ndims; ++i) {
        order[i] = i;
    }
    if (has_explicit_strides(node, ndims)) {
        // Smallest stride is the fastest-changing dimension.
        std::stable_sort(order, order + ndims, [&](int a, int b) {
            int sa = strides[a];
            int sb = strides[b];
            if (sa <= 0 && sb <= 0) return a < b;
            if (sa <= 0) return false;
            if (sb <= 0) return true;
            if (sa != sb) return sa < sb;
            return a < b;
        });
    } else {
        // Fall back to layout-based order.
        if (layout_is_row_major(node)) {
            std::reverse(order, order + ndims);
        }
    }
}

inline void compute_sram_address_params(const DAGNode& node, int& elem_bytes,
                                        int* strides, int& ndims) {
    elem_bytes = node.element_size_bytes();
    ndims = tile_ndims(node.tile);
    compute_matrix_strides(node, ndims, strides);
}

inline std::uint64_t compute_sram_element_addr(const DAGNode& node,
                                               int linear_index, int elem_bytes,
                                               const int* strides, int ndims) {
    std::uint64_t elem_index = 0;
    int remaining = linear_index;
    int order[Tile::kMaxDims];
    compute_dim_order(node, strides, ndims, order);
    for (int oi = 0; oi < ndims; ++oi) {
        int i = order[oi];
        int dim = node.tile.dim(i);
        int idx = (dim > 0) ? (remaining % dim) : 0;
        remaining = (dim > 0) ? (remaining / dim) : 0;
        elem_index += static_cast<std::uint64_t>(node.tile.off(i) + idx) *
                      static_cast<std::uint64_t>(strides[i]);
    }
    return elem_index * static_cast<std::uint64_t>(elem_bytes);
}

inline int get_access_granularity_bytes(const DAGNode& node) {
    if (node.memory_access_granularity_bytes > 0) {
        return node.memory_access_granularity_bytes;
    }
    return 4;
}

inline int compute_sram_subops(const DAGNode& node,
                               int access_granularity_bytes,
                               std::vector<int>* subop_bytes = nullptr,
                               std::vector<int>* subop_conflicts = nullptr) {
    constexpr int kBankWidthBytes = 4;
    constexpr int kBankCount = 32;

    if (subop_bytes) {
        subop_bytes->clear();
    }
    if (subop_conflicts) {
        subop_conflicts->clear();
    }

    if (node.tile.empty()) {
        if (subop_bytes) {
            subop_bytes->push_back(0);
        }
        if (subop_conflicts) {
            subop_conflicts->push_back(0);
        }
        return 1;
    }

    int elem_bytes = 0;
    int ndims = 0;
    int strides[Tile::kMaxDims];
    compute_sram_address_params(node, elem_bytes, strides, ndims);
    int total_elements = tile_total_elements(node.tile);

    int access_bytes =
        access_granularity_bytes > 0 ? access_granularity_bytes : 4;
    int elems_per_thread =
        std::max(1, (access_bytes + elem_bytes - 1) / elem_bytes);
    int elems_per_subop = 32 * elems_per_thread;
    int subops = (total_elements + elems_per_subop - 1) / elems_per_subop;

    if (!subop_bytes && !subop_conflicts) {
        return std::max(1, subops);
    }

    for (int subop = 0; subop < subops; ++subop) {
        int base_idx = subop * elems_per_subop;
        int remaining = total_elements - base_idx;
        int elems_in_subop = std::min(remaining, elems_per_subop);
        if (subop_bytes) {
            subop_bytes->push_back(elems_in_subop * elem_bytes);
        }
        if (subop_conflicts) {
            int conflicts = 0;
            std::array<bool, kBankCount> bank_used{};
            bank_used.fill(false);
            std::unordered_map<std::uint64_t, int> word_counts;

            if (node.layout == Layout::Swizzled) {
                conflicts = 0;
            } else {
                for (int t = 0; t < 32; ++t) {
                    for (int e = 0; e < elems_per_thread; ++e) {
                        int linear = base_idx + t * elems_per_thread + e;
                        if (linear >= total_elements) {
                            break;
                        }
                        std::uint64_t addr = compute_sram_element_addr(
                            node, linear, elem_bytes, strides, ndims);
                        if (elem_bytes < kBankWidthBytes) {
                            std::uint64_t word_addr = addr / kBankWidthBytes;
                            int capacity = kBankWidthBytes / elem_bytes;
                            if (word_counts[word_addr] >= capacity) {
                                conflicts++;
                            }
                            word_counts[word_addr] += 1;
                        } else {
                            int words = (elem_bytes + kBankWidthBytes - 1) /
                                        kBankWidthBytes;
                            for (int w = 0; w < words; ++w) {
                                int bank = static_cast<int>(
                                    ((addr + static_cast<std::uint64_t>(w) *
                                                 kBankWidthBytes) /
                                     kBankWidthBytes) %
                                    kBankCount);
                                if (bank_used[bank]) {
                                    conflicts++;
                                } else {
                                    bank_used[bank] = true;
                                }
                            }
                        }
                    }
                }
            }
            subop_conflicts->push_back(conflicts);
        }
    }

    return std::max(1, subops);
}

inline int compute_sram_subop_bytes(const DAGNode& node,
                                    int access_granularity_bytes,
                                    int subop_index) {
    if (subop_index < 0) {
        return 0;
    }
    std::vector<int> subop_bytes;
    compute_sram_subops(node, access_granularity_bytes, &subop_bytes);
    if (subop_index >= static_cast<int>(subop_bytes.size())) {
        return 0;
    }
    return subop_bytes[static_cast<size_t>(subop_index)];
}

inline int compute_sram_subop_conflict(const DAGNode& node,
                                       int access_granularity_bytes,
                                       int subop_index) {
    if (subop_index < 0) {
        return 0;
    }
    if (node.layout == Layout::Swizzled) {
        return 0;
    }
    std::vector<int> subop_conflicts;
    compute_sram_subops(node, access_granularity_bytes, nullptr,
                        &subop_conflicts);
    if (subop_index >= static_cast<int>(subop_conflicts.size())) {
        return 0;
    }
    return subop_conflicts[static_cast<size_t>(subop_index)];
}

struct CacheLineKey {
    int matrix_id;
    std::uint64_t
        line_addr; // Tensor-relative line address retained for diagnostics.
    std::uint64_t global_line_addr;

    bool operator==(const CacheLineKey& other) const {
        return global_line_addr == other.global_line_addr;
    }
};

struct CacheLineKeyHash {
    std::size_t operator()(const CacheLineKey& key) const {
        return std::hash<std::uint64_t>{}(key.global_line_addr);
    }
};

struct L2Access {
    int node_id;
    CacheLineKey line;
    int size_bytes;
    MemoryOperation operation;
    MemoryTier tier;
};

inline int compute_dram_subops(const DAGNode& node,
                               int access_granularity_bytes) {
    if (node.tile.empty()) {
        return 1;
    }
    int elem_bytes = node.element_size_bytes();
    int access_bytes =
        access_granularity_bytes > 0 ? access_granularity_bytes : 4;
    int elems_per_thread =
        std::max(1, (access_bytes + elem_bytes - 1) / elem_bytes);
    int elems_per_subop = 32 * elems_per_thread;
    int total_elements = tile_total_elements(node.tile);
    int subops = (total_elements + elems_per_subop - 1) / elems_per_subop;
    return std::max(1, subops);
}

inline int compute_dram_subops(const DAGNode& node,
                               int access_granularity_bytes, int elem_bytes) {
    if (node.tile.empty()) {
        return 1;
    }
    int access_bytes =
        access_granularity_bytes > 0 ? access_granularity_bytes : 4;
    int elems_per_thread =
        std::max(1, (access_bytes + elem_bytes - 1) / elem_bytes);
    int elems_per_subop = 32 * elems_per_thread;
    int total_elements = tile_total_elements(node.tile);
    int subops = (total_elements + elems_per_subop - 1) / elems_per_subop;
    return std::max(1, subops);
}

inline std::uint64_t compute_global_element_addr(const DAGNode& node,
                                                 const TensorMetadata& tensor,
                                                 int linear_index) {
    const int ndims = tile_ndims(node.tile);
    if (ndims <= 0 || ndims > Tile::kMaxDims ||
        static_cast<std::size_t>(ndims) != tensor.shape.size() ||
        tensor.strides.size() != tensor.shape.size()) {
        throw std::invalid_argument(
            "tensor rank does not match tile rank for node '" + node.name +
            "'");
    }
    if (linear_index < 0 || linear_index >= tile_total_elements(node.tile)) {
        throw std::out_of_range(
            "tile element index is out of range for node '" + node.name + "'");
    }

    if (const auto& layout = tensor.tile_major) {
        const auto height = node.tile.dim(0);
        const auto k = node.tile.off(0) + linear_index % height;
        const auto n = node.tile.off(1) + linear_index / height;
        if (k < 0 || n < 0 ||
            static_cast<std::uint64_t>(k) >= tensor.shape[0] ||
            static_cast<std::uint64_t>(n) >= tensor.shape[1])
            throw std::out_of_range("tile-major load exceeds tensor bounds: " +
                                    node.name);
        return tensor.global_base_address +
               layout->offset(k, n, tensor.shape[1]) *
                   bytes_per_element(tensor.dtype);
    }

    int order[Tile::kMaxDims];
    for (int i = 0; i < ndims; ++i) {
        order[i] = i;
    }
    std::stable_sort(order, order + ndims, [&](int a, int b) {
        const auto stride_a = tensor.strides[static_cast<std::size_t>(a)];
        const auto stride_b = tensor.strides[static_cast<std::size_t>(b)];
        if (stride_a != stride_b) {
            return stride_a < stride_b;
        }
        return node.layout == Layout::RowMajor ? a > b : a < b;
    });

    int remaining = linear_index;
    std::uint64_t element_offset = 0;
    for (int oi = 0; oi < ndims; ++oi) {
        const int dim_index = order[oi];
        const int tile_dim = node.tile.dim(dim_index);
        const int tile_index = remaining % tile_dim;
        remaining /= tile_dim;
        const int tensor_index = node.tile.off(dim_index) + tile_index;
        if (tensor_index < 0 ||
            static_cast<std::uint64_t>(tensor_index) >=
                tensor.shape[static_cast<std::size_t>(dim_index)]) {
            throw std::out_of_range("tile exceeds tensor bounds for node '" +
                                    node.name + "'");
        }
        element_offset += static_cast<std::uint64_t>(tensor_index) *
                          tensor.strides[static_cast<std::size_t>(dim_index)];
    }

    const std::uint64_t elem_bytes =
        static_cast<std::uint64_t>(bytes_per_element(tensor.dtype));
    if (element_offset > (std::numeric_limits<std::uint64_t>::max() -
                          tensor.global_base_address) /
                             elem_bytes) {
        throw std::overflow_error(
            "global tensor element address overflows uint64_t");
    }
    return tensor.global_base_address + element_offset * elem_bytes;
}

inline std::vector<CacheLineKey>
compute_dram_subop_lines(const DAGNode& node, const TensorMetadata& tensor,
                         int access_granularity_bytes, int subop_index,
                         int line_size_bytes) {
    std::vector<CacheLineKey> lines;
    if (node.tile.empty() || subop_index < 0 || line_size_bytes <= 0) {
        return lines;
    }
    const int elem_bytes = bytes_per_element(tensor.dtype);
    int access_bytes =
        access_granularity_bytes > 0 ? access_granularity_bytes : 4;
    int elems_per_thread =
        std::max(1, (access_bytes + elem_bytes - 1) / elem_bytes);
    int elems_per_subop = 32 * elems_per_thread;
    int total_elements = tile_total_elements(node.tile);
    int base_idx = subop_index * elems_per_subop;
    if (base_idx >= total_elements) {
        return lines;
    }

    // Full-height strips keep each physical cache line in one packet.
    if (const auto& layout = tensor.tile_major) {
        const auto line = static_cast<std::uint64_t>(line_size_bytes);
        const auto column_bytes = layout->tile_k * elem_bytes;
        if (static_cast<std::uint64_t>(node.tile.dim(0)) == layout->tile_k &&
            (node.tile.off(0) % layout->matrix_k) % layout->tile_k == 0 &&
            node.tile.off(0) % layout->matrix_k + layout->tile_k <= layout->matrix_k &&
            tensor.global_base_address % line == 0 &&
            layout->tile_n * column_bytes % line == 0 &&
            node.tile.off(1) * column_bytes % line == 0 &&
            node.tile.dim(1) * column_bytes % line == 0 &&
            elems_per_subop * elem_bytes % line == 0) {
            for (int i = base_idx;
                 i < std::min(base_idx + elems_per_subop, total_elements);
                 i += line_size_bytes / elem_bytes) {
                const auto addr = compute_global_element_addr(node, tensor, i);
                lines.push_back(
                    {node.matrix_id, addr - tensor.global_base_address, addr});
            }
            return lines;
        }
    }

    std::unordered_set<std::uint64_t> seen;
    for (int t = 0; t < 32; ++t) {
        for (int e = 0; e < elems_per_thread; ++e) {
            int linear = base_idx + t * elems_per_thread + e;
            if (linear >= total_elements) {
                break;
            }
            const std::uint64_t addr =
                compute_global_element_addr(node, tensor, linear);
            const std::uint64_t global_line_addr =
                (addr / static_cast<std::uint64_t>(line_size_bytes)) *
                static_cast<std::uint64_t>(line_size_bytes);
            if (seen.insert(global_line_addr).second) {
                const std::uint64_t relative_addr =
                    addr - tensor.global_base_address;
                const std::uint64_t line_addr =
                    (relative_addr /
                     static_cast<std::uint64_t>(line_size_bytes)) *
                    static_cast<std::uint64_t>(line_size_bytes);
                lines.push_back({node.matrix_id, line_addr, global_line_addr});
            }
        }
    }
    return lines;
}

inline bool is_l2_dram_op(const DAGNode* node) {
    return node->op_type == OpType::LD_DRAM2REG ||
           node->op_type == OpType::ST_REG2DRAM ||
           node->op_type == OpType::CP_DRAM2SRAM ||
           node->op_type == OpType::CP_SRAM2DRAM;
}

class L2Cache {
public:
    struct CacheLineState {
        bool dirty;
        std::list<CacheLineKey>::iterator lru_it;
    };

    struct MSHREntry {
        std::vector<L2Access> waiting;
        bool any_write;
        bool any_read;
        std::uint64_t backend_request_id;
        MemoryTier tier;
    };

    L2Cache(int cache_size_bytes, int line_size_bytes, int hit_latency_cycles,
            int l2_bandwidth_bytes_per_cycle,
            int l2_write_bandwidth_bytes_per_cycle, int l2_queue_depth,
            bool bypass_cache, const TensorRegistry& tensors,
            int hbf_page_mshrs = 0)
        : line_size_bytes(line_size_bytes),
          hit_latency_cycles(hit_latency_cycles),
          l2_bandwidth_bytes_per_cycle(l2_bandwidth_bytes_per_cycle),
          l2_write_bandwidth_bytes_per_cycle(
              l2_write_bandwidth_bytes_per_cycle),
          l2_queue_depth(l2_queue_depth),
          bypass_cache(bypass_cache),
          max_lines(static_cast<size_t>(cache_size_bytes / line_size_bytes)),
          tensors(tensors),
          hbf_page_mshrs(hbf_page_mshrs) {
        if (hbf_page_mshrs && (page_bytes % line_size_bytes ||
            bypass_cache || max_lines < static_cast<size_t>(page_bytes / line_size_bytes) ||
            l2_bandwidth_bytes_per_cycle < line_size_bytes)) {
            throw std::invalid_argument("invalid HBF L2 page-fill configuration");
        }
    }

    bool can_accept_transaction() const {
        return l2_queue_read.size() + l2_queue_write.size() <
               static_cast<size_t>(l2_queue_depth);
    }

    int get_line_size_bytes() const {
        return line_size_bytes;
    }
    std::size_t resident_line_count() const {
        return cache.size();
    }

    struct ReadCounters {
        std::uint64_t hit_bytes{}, merged_bytes{}, miss_bytes{};
        std::uint64_t hbf_page_requests{}, hbf_page_fill_bytes{}, hbf_prefetch_pages{};
    };

    ReadCounters read_counters() const {
        return read_counters_;
    }

    int get_transaction_count(const DAGNode& node) const {
        return get_total_transaction_count(node);
    }

    CacheLineKey get_transaction_key(const DAGNode& node, int index) const {
        if (index < 0) {
            return tensor_base_key(node);
        }
        const int subops = get_subop_count(node);
        int offset = index;
        for (int subop = 0; subop < subops; ++subop) {
            auto lines = get_subop_lines(node, subop);
            if (offset < static_cast<int>(lines.size())) {
                return lines[static_cast<std::size_t>(offset)];
            }
            offset -= static_cast<int>(lines.size());
        }
        return tensor_base_key(node);
    }

    bool enqueue_transaction(const DAGNode& node, bool is_write, int index) {
        return enqueue_transaction_key(
            node.id, get_transaction_key(node, index), is_write);
    }

    bool enqueue_transaction_key(int node_id, const CacheLineKey& key,
                                 bool is_write) {
        HostProfile::Scope host(HostProfile::Component::L2);
        if (!can_accept_transaction()) {
            return false;
        }
        if (key.global_line_addr %
                static_cast<std::uint64_t>(line_size_bytes) !=
            0) {
            throw std::invalid_argument(
                "L2 transaction address is not cache-line aligned");
        }
        const auto tier = tensors.resolve_tier(key.global_line_addr);
        tensors.validate_access(key.global_line_addr, line_size_bytes, tier,
                                is_write);
        const L2Access access{
            node_id, key, line_size_bytes,
            is_write ? MemoryOperation::Write : MemoryOperation::Read, tier};
        if (is_write) {
            l2_queue_write.push_back(access);
        } else {
            l2_queue_read.push_back(access);
        }
        return true;
    }

    int get_subop_count(const DAGNode& node) const {
        const TensorMetadata& tensor = tensors.at(node.matrix_id);
        return compute_dram_subops(node, get_access_granularity_bytes(node),
                                   bytes_per_element(tensor.dtype));
    }

    int get_total_transaction_count(const DAGNode& node) const {
        int total = 0;
        for (int subop = 0; subop < get_subop_count(node); ++subop) {
            total += static_cast<int>(get_subop_lines(node, subop).size());
        }
        return std::max(1, total);
    }

    std::vector<CacheLineKey> get_subop_lines(const DAGNode& node,
                                              int subop_index) const {
        const TensorMetadata& tensor = tensors.at(node.matrix_id);
        if (node.tile.empty()) {
            return subop_index == 0
                       ? std::vector<CacheLineKey>{tensor_base_key(node)}
                       : std::vector<CacheLineKey>{};
        }
        auto lines = compute_dram_subop_lines(
            node, tensor, get_access_granularity_bytes(node), subop_index,
            line_size_bytes);
        const int factor = get_coalesce_factor(node);
        if (factor <= 1 || lines.empty()) {
            return lines;
        }
        std::vector<CacheLineKey> expanded;
        expanded.reserve(lines.size() * static_cast<std::size_t>(factor));
        for (const auto& line : lines) {
            for (int i = 0; i < factor; ++i) {
                expanded.push_back(line);
            }
        }
        return expanded;
    }

    std::vector<int> step(int current_cycle) {
        HostProfile::Scope host(HostProfile::Component::L2);
        std::vector<int> completed;
        // Both hit and response paths append at the current cycle plus the
        // same fixed L2 latency. Completion times are therefore nondecreasing.
        while (!completion_queue.empty() &&
               completion_queue.front().second <= current_cycle) {
            completed.push_back(completion_queue.front().first);
            completion_queue.pop_front();
        }

        const int total_budget_tx =
            l2_bandwidth_bytes_per_cycle / line_size_bytes;
        int write_budget_tx =
            l2_write_bandwidth_bytes_per_cycle / line_size_bytes;
        if (write_budget_tx > total_budget_tx) {
            write_budget_tx = total_budget_tx;
        }
        const int read_budget_tx = total_budget_tx - write_budget_tx;
        const bool cache_enabled = !bypass_cache && max_lines > 0;

        int writes_processed = 0;
        while (!l2_queue_write.empty() && writes_processed < write_budget_tx) {
            L2Access access = std::move(l2_queue_write.front());
            l2_queue_write.pop_front();
            ++writes_processed;
            process_access(access, current_cycle, cache_enabled);
        }

        const int remaining_write_tx = write_budget_tx - writes_processed;
        const int read_budget = read_budget_tx + remaining_write_tx;
        int reads_processed = 0;
        while (!page_fills.empty() && reads_processed < read_budget) {
            auto& fill = page_fills.front();
            const auto offset = static_cast<std::uint64_t>(fill.offset);
            const auto key = fill.page;
            insert_line({key.matrix_id, key.line_addr + offset,
                         key.global_line_addr + offset}, false);
            fill.offset += line_size_bytes;
            ++reads_processed;
            read_counters_.hbf_page_fill_bytes += line_size_bytes;
            if (fill.offset == page_bytes) {
                finish_waiters(page_mshr, key, current_cycle);
                page_fills.pop_front();
            }
        }
        while (!l2_queue_read.empty() && reads_processed < read_budget) {
            const auto& next = l2_queue_read.front();
            if (uses_hbf_pages(next) && page_mshr.size() >= static_cast<size_t>(hbf_page_mshrs) &&
                !page_mshr.contains(page_key(next.line)) && !cache.contains(next.line))
                break;
            L2Access access = std::move(l2_queue_read.front());
            l2_queue_read.pop_front();
            ++reads_processed;
            process_access(access, current_cycle, cache_enabled);
        }
        return completed;
    }

    bool idle() const {
        return l2_queue_read.empty() && l2_queue_write.empty() &&
               mshr.empty() && page_mshr.empty() && backend_requests.empty() &&
               completion_queue.empty();
    }

    std::vector<MemRequest> take_backend_requests() {
        std::vector<MemRequest> requests;
        requests.swap(backend_requests);
        return requests;
    }

    bool prefetch_hbf_page(int tensor_id, std::uint64_t address) {
        const auto& tensor = tensors.at(tensor_id);
        const CacheLineKey key{tensor_id, address - tensor.global_base_address, address};
        if (!hbf_page_mshrs || address % page_bytes)
            throw std::invalid_argument("invalid HBF page prefetch");
        if (page_mshr.contains(key)) return true;
        if (page_mshr.size() >= static_cast<size_t>(hbf_page_mshrs * 3LL / 4))
            return false;
        for (int offset = 0; offset < page_bytes; offset += line_size_bytes) {
            if (!cache.contains({tensor_id, key.line_addr + offset, address + offset})) {
                start_page(key, nullptr);
                ++read_counters_.hbf_prefetch_pages;
                return true;
            }
        }
        return true;
    }

    void handle_response(const MemResponse& response, int current_cycle) {
        HostProfile::Scope host(HostProfile::Component::L2);
        if (!response.completed) {
            throw std::runtime_error("memory backend failed request " +
                                     std::to_string(response.request_id) +
                                     " with error " +
                                     std::to_string(response.error_code));
        }
        const auto request_it =
            backend_request_to_line.find(response.request_id);
        if (request_it == backend_request_to_line.end()) {
            return; // A writeback has no L2 waiter.
        }

        const CacheLineKey key = request_it->second;
        if (response.global_addr != key.global_line_addr) {
            throw std::runtime_error(
                "memory response address does not match its request");
        }
        if (const auto page = page_mshr.find(key);
            page != page_mshr.end() && page->second.backend_request_id == response.request_id) {
            if (response.tier != MemoryTier::HBF || response.size_bytes != page_bytes)
                throw std::runtime_error("invalid HBF page completion");
            page_fills.push_back({key, 0});
            backend_request_to_line.erase(request_it);
            return;
        }
        const auto mshr_it = mshr.find(key);
        if (mshr_it == mshr.end() ||
            mshr_it->second.backend_request_id != response.request_id ||
            mshr_it->second.tier != response.tier) {
            throw std::runtime_error(
                "memory response does not match an active L2 MSHR");
        }

        if (!bypass_cache && max_lines > 0 && mshr_it->second.any_read) {
            insert_line(key, mshr_it->second.any_write);
        }
        finish_waiters(mshr, key, current_cycle);
        backend_request_to_line.erase(request_it);
    }

private:
    int line_size_bytes;
    int hit_latency_cycles;
    int l2_bandwidth_bytes_per_cycle;
    int l2_write_bandwidth_bytes_per_cycle;
    int l2_queue_depth;
    bool bypass_cache;
    size_t max_lines;
    const TensorRegistry& tensors;

    std::list<CacheLineKey> lru_list;
    std::unordered_map<CacheLineKey, CacheLineState, CacheLineKeyHash> cache;
    using MissTable = std::unordered_map<CacheLineKey, MSHREntry, CacheLineKeyHash>;
    MissTable mshr, page_mshr;
    static constexpr int page_bytes = 4096;
    struct PageFill { CacheLineKey page; int offset; };
    std::deque<PageFill> page_fills;
    int hbf_page_mshrs;
    std::unordered_map<std::uint64_t, CacheLineKey> backend_request_to_line;
    std::deque<L2Access> l2_queue_read;
    std::deque<L2Access> l2_queue_write;
    std::deque<std::pair<int, int>> completion_queue;
    std::vector<MemRequest> backend_requests;
    std::uint64_t next_request_id{1};
    ReadCounters read_counters_{};

    CacheLineKey tensor_base_key(const DAGNode& node) const {
        const TensorMetadata& tensor = tensors.at(node.matrix_id);
        const std::uint64_t line_size =
            static_cast<std::uint64_t>(line_size_bytes);
        const std::uint64_t global_line_addr =
            (tensor.global_base_address / line_size) * line_size;
        return {node.matrix_id, 0, global_line_addr};
    }

    bool uses_hbf_pages(const L2Access& access) const {
        if (!hbf_page_mshrs || access.tier != MemoryTier::HBF ||
            access.operation != MemoryOperation::Read)
            return false;
        const auto& tensor = tensors.at(access.line.matrix_id);
        return tensor.read_only && tensor.global_base_address % page_bytes == 0;
    }

    static CacheLineKey page_key(CacheLineKey key) {
        const auto offset = key.global_line_addr % page_bytes;
        key.global_line_addr -= offset;
        key.line_addr -= offset;
        return key;
    }

    void start_page(const CacheLineKey& key, const L2Access* access) {
        tensors.validate_access(key.global_line_addr, page_bytes, MemoryTier::HBF, false);
        const auto request = next_request_id++;
        MSHREntry entry{{}, false, true, request, MemoryTier::HBF};
        if (access) entry.waiting.push_back(*access);
        page_mshr.emplace(key, std::move(entry));
        backend_request_to_line.emplace(request, key);
        MemoryRoutingHint routing;
        if (access) routing.consumer_node = access->node_id;
        backend_requests.push_back({request, key.global_line_addr, page_bytes,
                                    MemoryOperation::Read, MemoryTier::HBF, routing});
        ++read_counters_.hbf_page_requests;
    }

    void finish_waiters(MissTable& table, const CacheLineKey& key, int current_cycle) {
        const auto entry = table.find(key);
        for (const auto& access : entry->second.waiting)
            completion_queue.push_back({access.node_id, current_cycle + hit_latency_cycles});
        table.erase(entry);
    }

    void process_access(const L2Access& access, int current_cycle,
                        bool cache_enabled) {
        if (cache_enabled) {
            const auto cache_it = cache.find(access.line);
            if (cache_it != cache.end()) {
                if (access.operation == MemoryOperation::Read)
                    read_counters_.hit_bytes += access.size_bytes;
                touch_lru(access.line);
                if (access.operation == MemoryOperation::Write) {
                    cache_it->second.dirty = true;
                }
                completion_queue.push_back(
                    {access.node_id, current_cycle + hit_latency_cycles});
                return;
            }
        }

        if (uses_hbf_pages(access)) {
            const auto key = page_key(access.line);
            if (auto page = page_mshr.find(key); page != page_mshr.end()) {
                read_counters_.merged_bytes += access.size_bytes;
                page->second.waiting.push_back(access);
            } else {
                read_counters_.miss_bytes += access.size_bytes;
                start_page(key, &access);
            }
            return;
        }

        auto mshr_it = mshr.find(access.line);
        if (mshr_it != mshr.end()) {
            if (access.operation == MemoryOperation::Read)
                read_counters_.merged_bytes += access.size_bytes;
            mshr_it->second.waiting.push_back(access);
            if (access.operation == MemoryOperation::Write) {
                mshr_it->second.any_write = true;
            } else {
                mshr_it->second.any_read = true;
            }
            return;
        }

        if (access.operation == MemoryOperation::Read)
            read_counters_.miss_bytes += access.size_bytes;
        const std::uint64_t request_id = next_request_id++;
        MSHREntry entry{{access},
                        access.operation == MemoryOperation::Write,
                        access.operation == MemoryOperation::Read,
                        request_id,
                        access.tier};
        mshr.emplace(access.line, std::move(entry));
        backend_request_to_line.emplace(request_id, access.line);
        MemoryRoutingHint routing;
        routing.consumer_node = access.node_id;
        backend_requests.push_back({request_id, access.line.global_line_addr,
                                    access.size_bytes, access.operation,
                                    access.tier, routing});
    }

    void touch_lru(const CacheLineKey& key) {
        auto it = cache.find(key);
        if (it == cache.end()) {
            return;
        }
        lru_list.erase(it->second.lru_it);
        lru_list.push_front(key);
        it->second.lru_it = lru_list.begin();
    }

    void insert_line(const CacheLineKey& key, bool dirty) {
        auto it = cache.find(key);
        if (it != cache.end()) {
            it->second.dirty = it->second.dirty || dirty;
            touch_lru(key);
            return;
        }

        if (cache.size() >= max_lines && !lru_list.empty()) {
            const CacheLineKey victim = lru_list.back();
            lru_list.pop_back();
            const auto victim_it = cache.find(victim);
            if (victim_it != cache.end()) {
                if (victim_it->second.dirty) {
                    backend_requests.push_back(
                        {next_request_id++, victim.global_line_addr,
                         line_size_bytes, MemoryOperation::Writeback,
                         tensors.resolve_tier(victim.global_line_addr)});
                }
                cache.erase(victim_it);
            }
        }

        lru_list.push_front(key);
        cache.emplace(key, CacheLineState{dirty, lru_list.begin()});
    }

    int get_coalesce_factor(const DAGNode& node) const {
        int coalesce = node.memory_coalesce_bytes;
        if (coalesce <= 0) {
            coalesce = 128;
        }
        if (coalesce != 128 && coalesce != 64 && coalesce != 32) {
            std::cerr << "Invalid memory_coalesce_bytes=" << coalesce
                      << " for node " << node.name
                      << "; expected 128/64/32, defaulting to 128.\n";
            assert(false && "memory_coalesce_bytes must be 128/64/32");
            coalesce = 128;
        }
        if (coalesce > 128) {
            coalesce = 128;
        }
        return std::max(1, 128 / coalesce);
    }
};

inline constexpr int kMemoryControlBytes = 16;

struct TierMemoryStatistics {
    std::uint64_t request_count{};
    std::uint64_t read_requests{};
    std::uint64_t write_requests{};
    std::uint64_t read_bytes{};
    std::uint64_t write_bytes{};
    std::uint64_t completed_requests{};
    std::uint64_t total_latency_cycles{};
    std::uint64_t read_completions{}, read_latency_cycles{},
        unadmitted_alias_read_bytes{}, unadmitted_alias_read_requests{};

    double average_latency_cycles() const {
        return completed_requests == 0
                   ? 0.0
                   : static_cast<double>(total_latency_cycles) /
                         static_cast<double>(completed_requests);
    }
};

struct D2DLinkStatistics {
    std::uint64_t forward_bytes{};
    std::uint64_t reverse_bytes{};
    double forward_busy_cycles{};
    double reverse_busy_cycles{};
    double forward_utilization{};
    double reverse_utilization{};
};

struct MemorySystemStatistics {
    TierMemoryStatistics hbm{};
    TierMemoryStatistics hbf{};
    D2DLinkStatistics gpu_to_hbm{};
    D2DLinkStatistics gpu_to_hbf{};
    D2DLinkStatistics hbm_to_hbf{};
    bool has_gpu_to_hbm{};
    bool has_gpu_to_hbf{};
    bool has_hbm_to_hbf{};
};

// HBM controller with a shared read/write data path and an additional write
// throughput ceiling. Bandwidth is expressed in bytes per GPU core cycle.

} // namespace GTSim
