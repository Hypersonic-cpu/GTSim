#include "memory/system.h"
namespace GTSim {
MemorySystem::MemorySystem(int cache_size_bytes, int line_size_bytes,
                           int hit_latency_cycles,
                           int l2_bandwidth_bytes_per_cycle,
                           int l2_write_bandwidth_bytes_per_cycle,
                           int l2_queue_depth, bool bypass_cache,
                           const MemorySystemConfig& memory_config,
                           double core_frequency_mhz,
                           const TensorRegistry& tensors, int l2_mshr_entries)
    : memory_config_(memory_config),
      tensors_(tensors),
      l2_(std::make_unique<L2Cache>(
          cache_size_bytes, line_size_bytes, hit_latency_cycles,
          l2_bandwidth_bytes_per_cycle, l2_write_bandwidth_bytes_per_cycle,
          l2_queue_depth, bypass_cache, tensors, l2_mshr_entries)) {
    validate_memory_system_config(memory_config_);
    if (memory_config_.address_layout.enabled &&
        tensors_.address_layout() != memory_config_.address_layout) {
        throw std::invalid_argument("memory devices and TensorRegistry require "
                                    "identical explicit address layouts");
    }
    if (!std::isfinite(core_frequency_mhz) || core_frequency_mhz <= 0.0) {
        throw std::invalid_argument("core frequency must be positive");
    }
    switch (memory_config_.topology) {
    case MemoryTopology::FullHBM: build_full_hbm(core_frequency_mhz); break;
    case MemoryTopology::FullHBF: build_full_hbf(core_frequency_mhz); break;
    case MemoryTopology::CoLocated: build_co_located(core_frequency_mhz); break;
    case MemoryTopology::Cascaded: build_cascaded(core_frequency_mhz); break;
    default: throw std::invalid_argument("unsupported memory topology");
    }
    if (hbf_ && memory_config_.hbf.page_reads) {
        if (bypass_cache || cache_size_bytes < hbf_page_bytes ||
            hbf_page_bytes % line_size_bytes ||
            memory_config_.hbf.controller.page_bytes != hbf_page_bytes)
            throw std::invalid_argument("invalid HBF page-read configuration");
        for (const auto& [id, tensor] : tensors_.entries()) {
            if (tensor.initial_memory_tier != MemoryTier::HBF || !tensor.read_only ||
                !tensor.preloaded || tensor.global_base_address % hbf_page_bytes)
                continue;
            const auto pages = (tensor.byte_size() + hbf_page_bytes - 1) / hbf_page_bytes;
            hbf_page_ranges_.emplace(tensor.global_base_address,
                                     tensor.global_base_address + pages * hbf_page_bytes);
        }
    }
    if (tensors_.address_layout().enabled) {
        if ((memory_config_.topology == MemoryTopology::FullHBM &&
             tensors_.contains_tier(MemoryTier::HBF)) ||
            (memory_config_.topology == MemoryTopology::FullHBF &&
             tensors_.contains_tier(MemoryTier::HBM)))
            throw std::invalid_argument(
                "segmented allocations require a compatible explicit placement "
                "profile");
        // TensorRegistry is unordered. Legal NAND initialization must follow
        // physical address order, regardless of tensor IDs or hash iteration.
        std::vector<const TensorMetadata*> preloaded;
        for (const auto& [id, tensor] : tensors_.entries()) {
            (void)id;
            if (hbf_ && tensor.initial_memory_tier == MemoryTier::HBF &&
                tensor.preloaded)
                preloaded.push_back(&tensor);
        }
        std::sort(preloaded.begin(), preloaded.end(), [](auto a, auto b) {
            return a->global_base_address < b->global_base_address;
        });
        for (const auto* tensor : preloaded) {
            const auto bytes = (tensor->byte_size() + 4095) / 4096 * 4096;
            hbf_->preload_tensor(*tensor, bytes);
        }
    }
    report_placement_override();
}

bool MemorySystem::can_read_hbf_page(std::uint64_t address) const {
    const auto next = hbf_page_ranges_.upper_bound(address);
    return next != hbf_page_ranges_.begin() && address < std::prev(next)->second;
}

bool MemorySystem::prefetch_hbf_page(std::uint64_t address, int current_cycle) {
    if (!memory_config_.hbf.stride_prefetch || address % hbf_page_bytes ||
        !can_read_hbf_page(address))
        throw std::invalid_argument("invalid HBF page prefetch");
    if (hbf_page_mshrs_.contains(address)) return true;
    for (int offset = 0; offset < hbf_page_bytes; offset += l2_->get_line_size_bytes()) {
        if (l2_->contains_line(address + offset)) continue;
        if (!pending_hbf_page_demands_.empty() ||
            hbf_page_mshrs_.size() >= hbf_page_mshr_capacity)
            return false;
        issue_hbf_page(address, nullptr, current_cycle);
        return true;
    }
    return true;
}

bool MemorySystem::admit_hbf_page_demand(const MemRequest& request,
                                        int current_cycle) {
    const auto address = request.global_addr / hbf_page_bytes * hbf_page_bytes;
    if (auto miss = hbf_page_mshrs_.find(address); miss != hbf_page_mshrs_.end()) {
        miss->second.demands.push_back(request);
    } else if (l2_->contains_line(request.global_addr)) {
        l2_->handle_response({request.request_id, request.global_addr, request.tier,
                              true, request.size_bytes}, current_cycle);
    } else if (hbf_page_mshrs_.size() < hbf_page_mshr_capacity) {
        issue_hbf_page(address, &request, current_cycle);
    } else {
        return false;
    }
    return true;
}

void MemorySystem::issue_hbf_page(std::uint64_t address, const MemRequest* demand,
                                  int current_cycle) {
    tensors_.validate_access(address, hbf_page_bytes, MemoryTier::HBF, false);
    auto& miss = hbf_page_mshrs_[address];
    MemRequest page{next_hbf_page_request_id_++, address, hbf_page_bytes,
                    MemoryOperation::Read, MemoryTier::HBF};
    if (demand) {
        miss.demands.push_back(*demand);
        page.routing = demand->routing;
    } else {
        ++hbf_page_counters_.prefetches;
    }
    ++hbf_page_counters_.requests;
    route_request(page, current_cycle);
}

void MemorySystem::retry_hbf_page_demands(int current_cycle) {
    while (!pending_hbf_page_demands_.empty() &&
           admit_hbf_page_demand(pending_hbf_page_demands_.front(), current_cycle))
        pending_hbf_page_demands_.pop_front();
}

void MemorySystem::complete_hbf_page(const MemResponse& response,
                                     int current_cycle) {
    if (!response.completed || response.tier != MemoryTier::HBF ||
        response.size_bytes != hbf_page_bytes)
        throw std::runtime_error("invalid HBF page completion");
    const auto miss = hbf_page_mshrs_.find(response.global_addr);
    if (miss == hbf_page_mshrs_.end())
        throw std::logic_error("HBF page completed without a memory-controller MSHR");
    l2_->fill_lines(response.global_addr, hbf_page_bytes);
    hbf_page_counters_.fill_bytes += hbf_page_bytes;
    for (const auto& request : miss->second.demands)
        l2_->handle_response({request.request_id, request.global_addr, request.tier,
                              true, request.size_bytes}, current_cycle);
    hbf_page_mshrs_.erase(miss);
}
} // namespace GTSim
