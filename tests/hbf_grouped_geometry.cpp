#include "hbf_placement.h"
#include <hbfine/controller.hpp>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <array>
#include <cassert>
#include <iostream>

int main() {
    hbfine::Config c;
    c.geometry = hbfine::GeometryProfile::GroupedPlanes;
    c.stacks = 2;
    c.dies_per_stack = 8;
    c.planes_per_die = 96;
    c.planes_per_command_group = 32;
    c.banks_per_channel = 48;
    c.pages_per_block = 192;
    c.blocks_per_plane = 342;
    c.read_target_GBps_per_stack = 768;
    constexpr std::uint64_t base = 4096;
    constexpr std::uint64_t mp = 131072;
    constexpr std::uint64_t hp = 48 * mp;
    GTSim::HBFMegapageAllocator allocate(base, c);
    const auto a = allocate.allocate(mp + 64);
    const auto b = allocate.allocate(2 * mp);
    assert(a.map(mp).bytes == 64 && b.base == base + 2 * mp);
    for (std::uint64_t offset :
         std::array<std::uint64_t, 6>{0, 63, 4096, mp - 1, hp, hp * 192}) {
        auto p = hbfine::decode_address(base + offset, base, c);
        assert(hbfine::encode_address(p, base, c) == base + offset);
    }
    const auto capacity = 2 * hbfine::capacity_bytes_per_stack(c);
    for (std::uint64_t offset = 0; offset < capacity; offset += 81767) {
        assert(hbfine::encode_address(
                   hbfine::decode_address(base + offset, base, c), base, c) ==
               base + offset);
    }
    const auto last = hbfine::decode_address(base + capacity - 1, base, c);
    assert(hbfine::encode_address(last, base, c) == base + capacity - 1);
    const auto wrap = allocate.allocate(hp);
    assert(wrap.map(hp - 4 * mp).address == base + hp);
    assert(hbfine::decode_address(base + hp, base, c).page == 1);
    hbfine::Controller controller(c, base, 16);
    controller.preload_region(base, 2 * hp);
    assert(controller.try_submit({0, base, 64, hbfine::Operation::Read}, 0));
    assert(controller.try_submit({1, base + 4096, 64, hbfine::Operation::Read},
                                 0));
    assert(
        controller.try_submit({2, base + mp, 64, hbfine::Operation::Read}, 0));
    assert(
        controller.try_submit({3, base + hp, 64, hbfine::Operation::Read}, 0));
    assert(controller.try_submit(
        {4, base + 2 * mp, 64, hbfine::Operation::Read}, 0));
    auto first = controller.advance(4100000);
    assert(first.size() == 4);
    auto next = controller.advance(8100000);
    assert(next.size() == 1 && next[0].request_id == 3);
    const auto& stats = controller.statistics();
    assert(stats.senses == 128 && stats.sensed_bytes == 4 * mp);
    assert(stats.host_read_bytes == 320 && !stats.failed_requests);
    assert(stats.bank_busy_ps[0] == 8000000 &&
           stats.bank_busy_ps[1] == 4000000);
    std::cout
        << "4 group senses, " << stats.sensed_bytes << " NAND bytes, "
        << stats.host_read_bytes << " host bytes, "
        << "concurrent groups and serialized same-group offsets verified\n";

    c.stacks = 4;
    auto single_plane = c;
    single_plane.planes_per_command_group = 1;
    single_plane.planes_per_address_group = 32;
    hbfine::validate_config(single_plane);
    std::array<int, 4 * 8 * 96> pages_per_plane{};
    for (std::uint64_t offset = 0; offset < 64 * 1024 * 1024; offset += 4096) {
        const auto address = base + offset;
        const auto original = hbfine::decode_address(address, base, c);
        const auto mapped = hbfine::decode_address(address, base, single_plane);
        assert(original.stack == mapped.stack && original.die == mapped.die &&
               original.plane == mapped.plane && original.block == mapped.block &&
               original.page == mapped.page);
        assert(hbfine::encode_address(mapped, base, single_plane) == address);
        const auto read = hbfine::map_read(mapped, address, base, single_plane);
        assert(read.plane_count == 1 && read.buffer_key == address &&
               read.first_plane == hbfine::physical_plane_id(mapped, single_plane));
        ++pages_per_plane[read.first_plane];
    }
    for (int count : pages_per_plane) assert(count == 5 || count == 6);
    GTSim::HBFMegapageAllocator single_plane_allocator(base, single_plane);
    assert(single_plane_allocator.allocate(mp + 64).megapage_bytes == mp);
    assert(single_plane_allocator.allocate(mp).base == base + 2 * mp);

    hbfine::Controller independent(single_plane, base, 16);
    independent.preload_region(base, mp);
    assert(independent.try_submit({0, base, 64, hbfine::Operation::Read}, 0));
    assert(independent.try_submit({1, base + 4096, 64, hbfine::Operation::Read}, 0));
    assert(independent.advance(4100000).size() == 2);
    assert(independent.statistics().senses == 2 &&
           independent.statistics().sensed_bytes == 8192);
    std::cout << "Original 64 MiB placement across all 3072 planes verified; "
                 "two independent 4 KiB senses within one address group\n";
}
