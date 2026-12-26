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
            if (tensor.initial_memory_tier != MemoryTier::HBF ||
                !tensor.read_only || !tensor.preloaded ||
                tensor.global_base_address % hbf_page_bytes)
                continue;
            const auto pages =
                (tensor.byte_size() + hbf_page_bytes - 1) / hbf_page_bytes;
            hbf_page_ranges_.emplace(tensor.global_base_address,
                                     tensor.global_base_address +
                                         pages * hbf_page_bytes);
        }
        l2_->configure_hbf_pages(
            [this](auto page) { return can_read_hbf_page(page); },
            memory_config_.hbf.demand_page_mshrs,
            memory_config_.hbf.retain_prefetched_pages);
        const auto& geometry = memory_config_.hbf.controller;
        hbf_channel_queues_.resize(geometry.stacks *
                                   geometry.host_channels_per_stack);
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
    return next != hbf_page_ranges_.begin() &&
           address < std::prev(next)->second;
}

bool MemorySystem::prefetch_hbf_page(std::uint64_t address, int current_cycle) {
    if ((!memory_config_.hbf.stride_prefetch &&
         !memory_config_.hbf.oracle_prefetch) ||
        address % hbf_page_bytes || !can_read_hbf_page(address))
        throw std::invalid_argument("invalid HBF page prefetch");
    ++hbf_page_counters_.prefetch_attempts;
    if (hbf_page_transfers_.contains(address)) {
        ++hbf_page_counters_.duplicate_prefetches;
        return true;
    }
    for (int offset = 0; offset < hbf_page_bytes;
         offset += l2_->get_line_size_bytes()) {
        if (l2_->contains_line(address + offset)) continue;
        const bool residency_full =
            memory_config_.hbf.stride_prefetch &&
            hbf_prefetches_in_flight_ + l2_->unused_hbf_prefetch_pages() >=
                std::max<std::size_t>(1, l2_->hbf_page_capacity());
        if (hbf_prefetches_in_flight_ >= hbf_prefetch_capacity ||
            residency_full) {
            ++hbf_page_counters_.prefetch_blocked;
            return false;
        }
        issue_hbf_page(address, nullptr, current_cycle);
        return true;
    }
    ++hbf_page_counters_.prefetch_hits;
    return true;
}

void MemorySystem::accept_hbf_page_demand(const MemRequest& request,
                                          int current_cycle) {
    const auto address = request.global_addr;
    auto transfer = hbf_page_transfers_.find(address);
    if (transfer == hbf_page_transfers_.end()) {
        issue_hbf_page(address, &request, current_cycle);
        return;
    }
    auto& page = transfer->second;
    if (!page.speculative) return;
    page.speculative = false;
    --hbf_prefetches_in_flight_;
    ++hbf_page_counters_.promotions;
    if (page.phase == HBFPageTransfer::Phase::Queued) {
        auto& channel = hbf_channel_queues_[page.channel];
        page.queue_position->speculative = false;
        channel.demand.splice(channel.demand.end(), channel.prefetch,
                              page.queue_position);
    } else if (page.phase == HBFPageTransfer::Phase::Submitted) {
        hbf_->promote_read(address);
    }
}

void MemorySystem::issue_hbf_page(std::uint64_t address,
                                  const MemRequest* demand, int current_cycle) {
    const bool speculative = demand == nullptr;
    hbf_page_transfers_.try_emplace(address, HBFPageTransfer{speculative});
    MemRequest page{next_hbf_page_request_id_++, address, hbf_page_bytes,
                    MemoryOperation::Read, MemoryTier::HBF};
    page.speculative = speculative;
    if (demand) {
        page.routing = demand->routing;
    } else {
        ++hbf_prefetches_in_flight_;
        ++hbf_page_counters_.prefetches;
    }
    ++hbf_page_counters_.requests;
    hbf_page_counters_.peak_in_flight = std::max<std::uint64_t>(
        hbf_page_counters_.peak_in_flight, hbf_page_transfers_.size());
    route_request(page, current_cycle);
}

void MemorySystem::enqueue_hbf_device_request(const MemRequest& request) {
    if (request.request_id < hbf_page_request_id_base) {
        pending_hbf_device_.push_back(request);
        return;
    }
    auto& page = hbf_page_transfers_.at(request.global_addr);
    page.channel = hbf_->read_channel(request.global_addr);
    auto& channel = hbf_channel_queues_.at(page.channel);
    auto& queue = page.speculative ? channel.prefetch : channel.demand;
    queue.push_back(request);
    queue.back().speculative = page.speculative;
    page.phase = HBFPageTransfer::Phase::Queued;
    page.queue_position = std::prev(queue.end());
    active_hbf_channels_.insert(page.channel);
}

void MemorySystem::admit_hbf_channel_requests(int current_cycle) {
    HostProfile::Scope host(HostProfile::Component::HBF);
    for (auto it = active_hbf_channels_.begin();
         it != active_hbf_channels_.end();) {
        auto& channel = hbf_channel_queues_[*it];
        const auto submit = [&](auto& queue) {
            while (!queue.empty()) {
                const auto& request = queue.front();
                if (!hbf_->try_submit(request, current_cycle)) return false;
                hbf_page_transfers_.at(request.global_addr).phase =
                    HBFPageTransfer::Phase::Submitted;
                queue.pop_front();
            }
            return true;
        };
        if (submit(channel.demand) && submit(channel.prefetch))
            it = active_hbf_channels_.erase(it);
        else
            ++it;
    }
}

void MemorySystem::complete_hbf_page(const MemResponse& response,
                                     int current_cycle) {
    if (!response.completed || response.tier != MemoryTier::HBF ||
        response.size_bytes != hbf_page_bytes)
        throw std::runtime_error("invalid HBF page completion");
    const auto page = hbf_page_transfers_.find(response.global_addr);
    if (page == hbf_page_transfers_.end())
        throw std::logic_error(
            "HBF page completed without controller tracking");
    if (page->second.speculative) --hbf_prefetches_in_flight_;
    l2_->complete_hbf_page(response.global_addr, page->second.speculative,
                           current_cycle);
    hbf_page_counters_.fill_bytes += hbf_page_bytes;
    hbf_page_transfers_.erase(page);
}
} // namespace GTSim
