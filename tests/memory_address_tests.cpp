#include "memory.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <unordered_set>

using namespace GTSim;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

}  // namespace

int main() {
    try {
        TensorRegistry tensors;
        const TensorMetadata& tensor = tensors.allocate_tensor(
            7, "strided", {5, 8}, {16, 2}, DataType::FP16, MemoryTier::HBF);
        DAGNode node(3, "tile", "LD", "cp.dram2sram_tma", 0, {}, 0,
                     Tile(1, 2, 2, 3));
        node.matrix_id = tensor.id;

        const std::uint64_t first = compute_global_element_addr(node, tensor, 0);
        const std::uint64_t next_row = compute_global_element_addr(node, tensor, 3);
        require(first == tensor.global_base_address + 40,
                "tile offsets and non-contiguous tensor strides must form the global address");
        require(next_row == tensor.global_base_address + 72,
                "row-major tile enumeration must advance through tensor strides");
        require(tensors.resolve_tier(first) == MemoryTier::HBF,
                "tensor address ranges must preserve the registered memory tier");

        const auto lines = compute_dram_subop_lines(node, tensor, 4, 0, 128);
        require(lines.size() == 1, "addresses within one cache line must coalesce");
        require(lines.front().global_line_addr == tensor.global_base_address,
                "global cache-line address must be aligned to the cache-line size");
        require(lines.front().global_line_addr % 128 == 0,
                "global cache-line address must be aligned");

        const CacheLineKey first_key{7, 128, tensor.global_base_address};
        const CacheLineKey aliased_key{99, 256, tensor.global_base_address};
        require(first_key == aliased_key,
                "cache-line identity must use the global address, not legacy fields");
        std::unordered_set<CacheLineKey, CacheLineKeyHash> keys;
        keys.insert(first_key);
        keys.insert(aliased_key);
        require(keys.size() == 1, "global aliases must hash to one cache-line identity");

        MemorySystemConfig memory_config;
        memory_config.hbm = {10000.0, 10000.0, 0, 0, 8};
        memory_config.gpu_to_hbm = {10000.0, 0, 8};
        MemorySystem memory(0, 128, 0, 256, 128, 8, true,
                            memory_config, 1000.0, tensors);
        require(memory.l2()->enqueue_transaction_key(10, first_key, false),
                "first L2 access should enqueue");
        require(memory.l2()->enqueue_transaction_key(11, aliased_key, false),
                "second L2 access should enqueue");
        std::vector<int> completed;
        for (int cycle = 0; cycle < 16 && completed.size() < 2; ++cycle) {
            auto cycle_completed = memory.step(cycle);
            completed.insert(completed.end(), cycle_completed.begin(),
                             cycle_completed.end());
        }
        std::sort(completed.begin(), completed.end());
        require(completed == std::vector<int>({10, 11}),
                "same-line accesses must share one HBF-tagged backend request and response");
        require(memory.statistics(16).hbm.request_count == 1,
                "merged HBF-tagged access must use FullHBM's single controller");

        const TileMajorLayout padded{64, 32, 128, 3};
        require(padded.storage_elements(256, 64) == 40960 &&
                    padded.offset(0, 32, 64) == 10240 &&
                    padded.offset(128, 0, 64) == 20480,
                "column padding must separate columns and preserve expert boundaries");

        const auto& weights = tensors.allocate_tensor(
            8, "weights", {64, 64}, {64, 1}, DataType::BF16, MemoryTier::HBF,
            true, true, TileMajorLayout{64, 32, 64});
        const auto base = weights.global_base_address;
        MemorySystemConfig page_config;
        page_config.topology = MemoryTopology::FullHBF;
        page_config.hbf.page_reads = true;
        page_config.hbf.stride_prefetch = true;
        page_config.hbf.read_latency_cycles = 5;
        page_config.hbf.read_bw_GBps = 4096;
        page_config.gpu_to_hbf = {4096, 0, 8};
        MemorySystem page_memory(8192, 128, 2, 256, 0, 16, false, page_config,
                                 1000.0, tensors, 1);
        auto& page_cache = *page_memory.l2();
        require(page_memory.prefetch_hbf_page(base, 0), "prefetch must be admitted");
        require(page_cache.enqueue_transaction_key(12, {8, 128, base + 128}, false),
                "HBF demand must be admitted");
        require(page_cache.enqueue_transaction_key(13, {8, 3968, base + 3968}, false),
                "second HBF demand must be admitted");
        completed.clear();
        for (int cycle = 0; cycle < 48 && completed.size() < 2; ++cycle) {
            auto ready = page_memory.step(cycle);
            completed.insert(completed.end(), ready.begin(), ready.end());
        }
        require(completed == std::vector<int>({12, 13}), "the page must satisfy both demands");
        require(page_cache.resident_line_count() == 32, "the entire page must occupy L2");
        require(page_cache.hbf_residency_counters().unique_demand == 1,
                "two line misses must consume a single page demand entry");
        require(page_memory.statistics(48).hbf.read_bytes == 4096 &&
                    page_memory.hbf_page_counters().prefetches == 1 &&
                    page_memory.hbf_page_counters().promotions == 1 &&
                    page_cache.read_counters().merged_bytes == 128,
                "the controller must merge the first demand and prefetch, then fill L2");

        require(page_cache.enqueue_transaction_key(14, {8, 4096, base + 4096}, false),
                "an unprefetched page demand must enqueue");
        completed.clear();
        for (int cycle = 48; cycle < 96 && completed.empty(); ++cycle)
            completed = page_memory.step(cycle);
        require(completed == std::vector<int>{14} &&
                    page_memory.hbf_page_counters().requests == 2 &&
                    page_memory.hbf_page_counters().prefetches == 1,
                "an unprefetched demand must allocate its own controller page entry");

        L2Cache limited(4096, 128, 0, 256, 128, 8, false, tensors, 1);
        require(limited.enqueue_transaction_key(20, {7, 0, tensor.global_base_address}, false),
                "first limited miss must enqueue");
        require(limited.enqueue_transaction_key(21, {7, 128, tensor.global_base_address + 128}, false),
                "second limited miss must enqueue");
        limited.step(0);
        auto first_miss = limited.take_backend_requests();
        require(first_miss.size() == 1, "regular MSHR capacity must limit misses");
        limited.handle_response({first_miss[0].request_id, first_miss[0].global_addr,
                                 MemoryTier::HBF, true, 128}, 1);
        limited.step(1);
        require(limited.take_backend_requests().size() == 1,
                "waiting miss must proceed after MSHR release");

        std::cout << "Global memory address tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Global memory address test failure: " << error.what() << '\n';
        return 1;
    }
}
