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

        const auto& weights = tensors.allocate_tensor(
            8, "weights", {64, 64}, {64, 1}, DataType::BF16, MemoryTier::HBF,
            true, true, TileMajorLayout{64, 32, 64});
        const auto base = weights.global_base_address;
        L2Cache page_cache(8192, 128, 2, 256, 0, 16, false, tensors, 4);
        require(page_cache.prefetch_hbf_page(8, base), "prefetch must be admitted");
        require(page_cache.enqueue_transaction_key(12, {8, 128, base + 128}, false),
                "HBF demand must be admitted");
        require(page_cache.step(0).empty(), "a pending page cannot complete demand");
        const auto page_requests = page_cache.take_backend_requests();
        require(page_requests.size() == 1 && page_requests[0].size_bytes == 4096 &&
                page_requests[0].global_addr == base, "demand and prefetch must merge by page");
        page_cache.handle_response({page_requests[0].request_id, base, MemoryTier::HBF,
                                    true, 4096}, 1);
        for (int cycle = 1; cycle < 18; ++cycle)
            require(page_cache.step(cycle).empty(), "waiter must wait for full L2 fill");
        require(page_cache.step(18) == std::vector<int>{12}, "page fill must wake its waiter");
        require(page_cache.resident_line_count() == 32, "the entire page must occupy L2");
        require(page_cache.enqueue_transaction_key(13, {8, 3968, base + 3968}, false),
                "an untouched line in the filled page must be accessible");
        page_cache.step(19);
        require(page_cache.step(21) == std::vector<int>{13} &&
                page_cache.take_backend_requests().empty(), "the untouched line must hit");

        std::cout << "Global memory address tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Global memory address test failure: " << error.what() << '\n';
        return 1;
    }
}
