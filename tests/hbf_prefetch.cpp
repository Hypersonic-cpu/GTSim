#include "hbf_address.h"
#include "memory_backend.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace GTSim;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static void demand_priority() {
    HBFConfig config;
    config.backend = HBFBackend::HBFine;
    auto& c = config.controller;
    c.geometry = HBFGeometryProfile::GroupedPlanes;
    c.dies_per_stack = 8;
    c.planes_per_die = 96;
    c.planes_per_command_group = 32;
    c.banks_per_channel = 48;
    c.read_target_GBps_per_stack = 768;
    c.enable_read_sram = c.prioritize_demand = true;
    c.read_sram_access_latency_ns = 20;
    c.read_sram_bandwidth_GBps_per_stack = 1536;
    c.sram_bytes_per_plane = 32768;
    constexpr std::uint64_t page = 4096;
    constexpr std::uint64_t stride = 24 * 32 * page;
    auto device = make_hbf_backend(config, 1980, 0);
    device->preload_region(0, 3 * stride, true);
    const auto first = device->enqueue_prefetch(0, page);
    const auto matching = device->enqueue_prefetch(stride, page);
    const auto unrelated = device->enqueue_prefetch(2 * stride, page);
    device->step(0);
    require(device->device_counters().cumulative.at("prefetch_bytes") == page,
            "prefetch queued behind a running Sense in the controller");
    const auto alias = device->prefetch_alias(matching);
    require(alias && device->try_submit(
                {1, stride, 128, MemoryOperation::Read, MemoryTier::HBF, {}, alias}, 1),
            "foreground could not enter ahead of queued prefetch");
    require(device->device_counters().cumulative.at("prefetch_canceled_pages") == 1,
            "demand failed to remove its queued fill");
    int now = 1;
    for (; now < 20000 && device->pending_requests(); ++now)
        device->step(now);
    require(now < 20000 && !device->prefetch_ready(unrelated),
            "queued unrelated prefetch passed the demand");
    for (; now < 30000 && device->pending_background_requests(); ++now)
        device->step(now);
    require(device->prefetch_ready(first) && device->prefetch_ready(unrelated) &&
                !device->prefetch_ready(matching) &&
                device->device_counters().cumulative.at("prefetch_bytes") == 2 * page,
            "cancellation removed unrelated data or marked canceled data resident");
    for (auto handle : {first, matching, unrelated}) device->release_prefetch(handle);

    const auto single = device->enqueue_prefetch(0, page);
    device->on_demand_miss(single, 0, 128);
    require(device->pending_background_requests() == 0,
            "fully canceled descriptor remained queued");
    device->release_prefetch(single);

    const auto span = device->enqueue_prefetch(stride, 2 * page);
    device->on_demand_miss(span, stride, 128);
    for (; now < 42000 && device->pending_background_requests(); ++now)
        device->step(now);
    const auto counters = device->device_counters().cumulative;
    require(counters.at("prefetch_canceled_pages") == 3 &&
                counters.at("prefetch_bytes") == 3 * page && !device->prefetch_ready(span),
            "unadmitted multi-page descriptor lost its other page or became ready");
    device->release_prefetch(span);
}

int main() {
    demand_priority();
    HBFConfig config;
    config.backend = HBFBackend::HBFine;
    auto& c = config.controller;
    c.enable_read_sram = true;
    c.read_sram_access_latency_ns = 20;
    c.read_sram_bandwidth_GBps_per_stack = 1536;
    c.sram_bytes_per_plane = 4096;
    c.base_die_sram_bytes_per_stack = 65536;
    c.write_pages_per_channel = 1;

    auto device = make_hbf_backend(config, 1980, 0);
    device->preload_region(0, hbfine::capacity_bytes_per_stack(c), true);
    const auto first = device->reserve_prefetch(0, 4096);
    require(first != 0, "plane reservation failed");
    std::vector<std::uint64_t> spill;
    for (int i = 0; i < 16; ++i) {
        const auto token = device->reserve_prefetch(0, 4096);
        require(token != 0, "base die fallback failed");
        spill.push_back(token);
    }
    require(device->reserve_prefetch(0, 4096) == 0, "capacity overcommit");
    device->start_prefetch(first);
    device->step(0);
    require(device->pending_requests() == 0 &&
                device->pending_background_requests() == 1 &&
                !device->prefetch_ready(first),
            "ownership or early residency");
    require(
        device->try_submit(
            {1, 0, 128, MemoryOperation::Read, MemoryTier::HBF, {}, first}, 1),
        "fallback admission");
    auto at = 1;
    for (; at < 20000 && (device->pending_requests() ||
                          device->pending_background_requests());
         ++at)
        device->step(at);
    require(device->prefetch_ready(first), "prefetch failed to drain");
    auto snapshot = device->device_counters();
    require(snapshot.cumulative.at("fallback_read_bytes") == 128 &&
                snapshot.cumulative.at("prefetch_bytes") == 4096 &&
                device->hbf_statistics().host_read_bytes == 128 &&
                snapshot.cumulative.at("sensed_pages") == 1,
            "shared sense or traffic mismatch");

    require(
        device->try_submit(
            {2, 0, 128, MemoryOperation::Read, MemoryTier::HBF, {}, first}, at),
        "resident admission");
    device->release_prefetch(first);
    require(device->reserve_prefetch(0, 4096) == 0,
            "released live resident data");
    for (; at < 21000 && device->pending_requests(); ++at) device->step(at);
    const auto reused = device->reserve_prefetch(0, 4096);
    require(reused != 0, "capacity not reclaimed after consumer");
    snapshot = device->device_counters();
    require(snapshot.cumulative.at("resident_read_bytes") == 128 &&
                snapshot.cumulative.at("sensed_pages") == 1,
            "resident read sensed NAND");

    // An unaliased request still uses the ordinary read path.
    require(device->try_submit(
                {3, 0, 128, MemoryOperation::Read, MemoryTier::HBF}, at),
            "ordinary read admission");
    for (; at < 22000 && device->pending_requests(); ++at) device->step(at);
    require(device->device_counters().cumulative.at("resident_read_bytes") ==
                128,
            "ordinary read used an alias");

    device->start_prefetch(reused);
    device->release_prefetch(reused);
    require(device->reserve_prefetch(0, 4096) == 0, "released filling SRAM");
    for (; at < 23000 && device->pending_background_requests(); ++at)
        device->step(at);
    const auto after_fill = device->reserve_prefetch(0, 4096);
    require(after_fill != 0, "capacity not reclaimed after a released fill");
    device->release_prefetch(after_fill);
    for (const auto token : spill) device->release_prefetch(token);

    // Queued descriptors are owned by the SRAM-side engine.  Admission is
    // FIFO, a queued miss can cancel only before admission, and release of a
    // still-queued descriptor is not reported as a miss cancellation.
    auto queued_config = config;
    queued_config.prefetch_engine.queue_capacity = 4;
    queued_config.prefetch_engine.cancel_queued_on_demand_miss = true;
    auto queued = make_hbf_backend(queued_config, 1980, 0);
    queued->preload_region(0, hbfine::capacity_bytes_per_stack(c), true);
    const auto first_queued = queued->enqueue_prefetch(0, 4096);
    const auto second_queued = queued->enqueue_prefetch(4096, 4096);
    require(first_queued && second_queued &&
                queued->prefetch_alias(first_queued) == 0,
            "queued prefetch admitted before its engine tick");
    queued->advance_prefetch(0);
    require(queued->prefetch_alias(first_queued) != 0 &&
                queued->prefetch_alias(second_queued) != 0,
            "FIFO queued prefetch admission failed");
    const auto canceled_queued = queued->enqueue_prefetch(8192, 4096);
    queued->on_demand_miss(canceled_queued, 8192, 128);
    require(queued->prefetch_alias(canceled_queued) == 0,
            "queued miss cancellation left a stale alias");
    queued->release_prefetch(canceled_queued);
    require(queued->device_counters().cumulative.at("prefetch_canceled") == 1,
            "queued miss cancellation accounting is wrong");
    queued->release_prefetch(first_queued);
    queued->release_prefetch(second_queued);

    // Admission consumes a pending FIFO slot immediately; the active handle
    // remains resolvable until its explicit release.
    auto capacity_one = config;
    capacity_one.prefetch_engine.queue_capacity = 1;
    auto one = make_hbf_backend(capacity_one, 1980, 0);
    one->preload_region(0, hbfine::capacity_bytes_per_stack(c), true);
    const auto admitted = one->enqueue_prefetch(0, 4096);
    require(admitted != 0 && one->enqueue_prefetch(4096, 4096) == 0,
            "pending descriptor capacity was not enforced");
    one->advance_prefetch(0);
    require(one->prefetch_alias(admitted) != 0,
            "capacity-one descriptor was not admitted");
    const auto after_admission = one->enqueue_prefetch(4096, 4096);
    require(after_admission != 0,
            "admitted descriptor retained a pending FIFO slot");
    one->release_prefetch(after_admission);
    one->release_prefetch(admitted);

    auto shared = make_hbf_backend(config, 1980, 0);
    shared->preload_region(0, hbfine::capacity_bytes_per_stack(c), true);
    auto address = hbfine::decode_address(0, 0, c);
    address.page = 1;
    const auto other_page = hbfine::encode_address(address, 0, c);
    const auto background = shared->reserve_prefetch(0, 4096);
    require(background != 0, "contention reservation failed");
    shared->start_prefetch(background);
    shared->step(0);
    require(
        shared->try_submit(
            {4, other_page, 128, MemoryOperation::Read, MemoryTier::HBF}, 1),
        "contending read admission");
    int completion = -1;
    for (int cycle = 1; cycle < 20000 && completion < 0; ++cycle)
        if (!shared->step(cycle).empty()) completion = cycle;
    require(completion >= 2 * 7920 && shared->hbf_statistics().senses == 2,
            "foreground and background bypassed shared NAND sense engine");
    shared->release_prefetch(background);

    // Separate slots retain equal per-plane/base-die quotas and tile leases.
    for (const int count : {2, 4}) {
        auto banked_config = config;
        banked_config.controller.sram_bytes_per_plane = 16384;
        auto banked = make_hbf_backend(banked_config, 1980, 0);
        banked->preload_region(0, hbfine::capacity_bytes_per_stack(c), true);
        const PrefetchBuffer current{0, count, 0}, other{1, count, 1};
        const PrefetchBuffer next{0, count, static_cast<std::uint64_t>(count)};
        const auto first_slot = banked->reserve_prefetch(0, 4096, current);
        const auto second_slot = banked->reserve_prefetch(0, 4096, other);
        require(first_slot && second_slot, "independent buffer reservation");
        require(!banked->reserve_prefetch(0, 4096, next),
                "overwrote a live buffer");
        banked->start_prefetch(first_slot);
        banked->step(0);
        banked->release_prefetch(first_slot);
        require(!banked->reserve_prefetch(0, 4096, next),
                "overwrote an in-flight fill");
        int cycle = 1;
        while (banked->pending_background_requests() && cycle < 20000)
            banked->step(cycle++);
        std::vector<std::uint64_t> leases;
        for (int page = 0; page < (16384 + 65536) / count / 4096; ++page) {
            const auto lease = banked->reserve_prefetch(0, 4096, next);
            require(lease != 0, "fixed buffer quota unexpectedly unavailable");
            leases.push_back(lease);
        }
        require(!banked->reserve_prefetch(0, 4096, next),
                "buffer quota overcommit");
        for (const auto lease : leases) banked->release_prefetch(lease);
        banked->release_prefetch(second_slot);
    }

    // A one-page plane belongs to one bank as a whole, not two half-pages.
    auto small_config = config;
    small_config.controller.sram_bytes_per_plane = 4096;
    small_config.controller.base_die_sram_bytes_per_stack = 65536;
    auto small = make_hbf_backend(small_config, 1980, 0);
    small->preload_region(0, hbfine::capacity_bytes_per_stack(c), true);
    std::vector<std::uint64_t> small_leases;
    for (int page = 0; page < 9; ++page) {
        auto token = small->reserve_prefetch(0, 4096, PrefetchBuffer{0, 2, 0});
        require(token != 0, "one-page plane quota lost in partition");
        small_leases.push_back(token);
    }
    require(!small->reserve_prefetch(0, 4096, PrefetchBuffer{0, 2, 0}),
            "one-page plane bank exceeded quota");
    for (const auto token : small_leases) small->release_prefetch(token);

    std::cout << "HBF SRAM capacity, fallback, shared sense, alias isolation "
                 "and deferred release passed\n";
}
