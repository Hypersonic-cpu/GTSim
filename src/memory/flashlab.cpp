#include "memory/base.h"
#include "memory/clock.h"
#include <host/static_read_controller.hpp>
#include <physical/simulation_session.hpp>
#include <array>
#include <map>
#include <queue>
#include <set>
#include <deque>
#include <unordered_map>
namespace GTSim {
namespace {
namespace f = hbfsim::physical;
using CacheAdmission = hbfsim::host::StaticReadController::CacheAdmission;

CacheAdmission cache_admission(const std::string& policy) {
    if (policy == "lru") return CacheAdmission::Lru;
    if (policy == "history") return CacheAdmission::History;
    return CacheAdmission::HistorySecondReference;
}

class FlashLab final : public MemoryBackend {
    MemoryClock clock_;
    std::uint64_t base_, sequence_{}, static_bytes_{}, preload_end_{},
        raw_bytes_{};
    f::SimulationSessionConfig native_config_;
    double origin_{};
    int capacity_;
    FlashLabOnlineReadConfig online_config_;
    const int address_group_planes_;
    const bool channel_interleaved_;
    const std::uint64_t statistics_interval_ps_;
    std::map<std::uint64_t, std::uint64_t> read_bandwidth_bins_;
    std::uint64_t epoch_{}, scope_{};
    std::optional<HBFReadLookahead> lookahead_;
    enum Role { Unclassified, MainKV, IndexKey, Weight, RoleCount };
    struct StaticRegion {
        std::uint64_t begin, end;
        Role role;
        bool cacheable;
    };
    std::map<std::uint64_t, StaticRegion> static_regions_;
    struct RecentPages {
        std::uint64_t epoch{};
        std::set<std::uint64_t> addresses;
    };
    std::map<std::uint64_t, RecentPages> recent_demand_;
    std::array<std::uint64_t, RoleCount> role_senses_{};

    const StaticRegion* static_region(std::uint64_t address) const {
        auto region = static_regions_.upper_bound(address);
        if (region == static_regions_.begin()) return nullptr;
        --region;
        return address < region->second.end ? &region->second : nullptr;
    }
    std::unordered_map<std::uint64_t, MemRequest> online_requests_;
    std::unique_ptr<f::SimulationSession> session_;
    std::unique_ptr<hbfsim::host::StaticReadController> online_;
    struct Completion {
        double ps;
        MemRequest r;
        bool operator<(const Completion& b) const {
            return ps > b.ps;
        }
    };
    struct Staged {
        MemRequest request;
        double arrival_ns;
    };
    std::priority_queue<Completion> pending_;
    std::deque<Staged> staged_;
    MemoryBackendStatistics stats_;

public:
    FlashLab(const HBFConfig& c, double frequency, std::uint64_t base)
        : clock_(frequency, 1),
          base_(base),
          capacity_(c.queue_capacity),
          online_config_(c.flashlab_online_read),
          address_group_planes_(c.controller.planes_per_address_group),
          channel_interleaved_(c.address_mapping_policy ==
                               "channel_interleaved"),
          statistics_interval_ps_(c.controller.statistics_interval_ps) {
        f::SimulationSessionConfig cfg;
        cfg.enable_hbm = false;
        cfg.hbf.host.read_buffer_coalescing_enabled = true;
        cfg.hbf.host.mapping_mode = hbfsim::host::MappingMode::RawPhysical;
        auto& d = cfg.hbf.device;
        d.stacks = c.controller.stacks;
        d.channels_per_stack = c.controller.host_channels_per_stack;
        d.dies_per_channel = 1;
        d.planes_per_die = 16;
        d.blocks_per_plane = c.controller.blocks_per_plane *
                             (c.controller.banks_per_channel / 16);
        if (c.controller.geometry == HBFGeometryProfile::GroupedPlanes) {
            d.grouped_geometry = true;
            d.channels_per_stack = c.controller.dies_per_stack;
            d.planes_per_die = c.controller.planes_per_die;
            d.planes_per_command_group = c.controller.planes_per_command_group;
            d.blocks_per_plane = c.controller.blocks_per_plane;
        }
        d.pages_per_block = c.controller.pages_per_block;
        d.t_read_page_ns = c.controller.sense_latency_us * 1000;
        d.t_program_page_ns = c.controller.program_latency_us * 1000;
        if (c.controller.erase_latency_us > 0)
            d.t_erase_block_ns = c.controller.erase_latency_us * 1000;
        if (c.controller.enable_read_sram) {
            d.logic_sram_bandwidth_GBps =
                c.controller.read_sram_bandwidth_GBps_per_stack;
            d.read_sram_access_latency_ns =
                c.controller.read_sram_access_latency_ns;
        }
        if (online_config_.internal_payload_GBps_per_stack > 0) {
            const double raw_per_stack =
                online_config_.internal_payload_GBps_per_stack *
                (1.0 +
                 static_cast<double>(d.oob_bytes_per_page) / d.page_size_bytes);
            const double raw_per_die =
                raw_per_stack / (d.channels_per_stack * d.dies_per_channel);
            d.tsv_bandwidth_GBps = raw_per_stack;
            d.channel_bandwidth_GBps = raw_per_die;
            d.ecc_decode_raw_bandwidth_GBps_per_die = raw_per_die;
        }
        cfg.static_hbf_blocks_per_plane = 1;
        static_bytes_ = static_cast<std::uint64_t>(d.stacks) *
                        d.channels_per_stack * d.dies_per_channel *
                        d.planes_per_die * d.pages_per_block *
                        d.page_size_bytes;
        raw_bytes_ = static_bytes_ * d.blocks_per_plane;
        native_config_ = std::move(cfg);
    }

private:
    std::uint64_t channel_page(std::uint64_t page, bool inverse = false) const {
        const auto& d = native_config_.hbf.device;
        const auto stacks = std::uint64_t(d.stacks);
        const auto dies = std::uint64_t(d.channels_per_stack);
        const auto row = stacks * dies * d.planes_per_die;
        constexpr std::uint64_t channels = 16;
        const auto position = page % row / stacks;
        const auto group = position / (dies * channels);
        const auto within = position % (dies * channels);
        const auto remapped =
            inverse ? (within % dies) * channels + within / dies
                    : (within % channels) * dies + within / channels;
        return page - page % row +
               (group * dies * channels + remapped) * stacks + page % stacks;
    }

    std::uint64_t map_index_page(std::uint64_t page,
                                 const StaticRegion& region) const {
        const auto& d = native_config_.hbf.device;
        const auto stack_dies = std::uint64_t(d.stacks) * d.channels_per_stack;
        const auto pages_per_row = stack_dies * d.planes_per_die;
        const auto row_start = page / pages_per_row * pages_per_row;
        // Permute complete rows so the mapping cannot alias a neighboring tensor.
        if (base_ + row_start * d.page_size_bytes < region.begin ||
            base_ + (row_start + pages_per_row) * d.page_size_bytes >
                region.end)
            return page;

        const auto within_row = page - row_start;
        const auto lane = within_row % address_group_planes_;
        const auto group = within_row / address_group_planes_;
        return row_start + group % stack_dies +
               stack_dies * (group / stack_dies * address_group_planes_ + lane);
    }

    void observe_main_kv_demand(const MemRequest& r,
                                const StaticRegion& region) {
        auto& recent = recent_demand_[region.begin];
        if (recent.epoch != epoch_) recent = RecentPages{epoch_, {}};
        const auto page_bytes = native_config_.hbf.device.page_size_bytes;
        const auto max_pages =
            static_cast<std::size_t>(online_config_.mshrs_per_stack) *
            native_config_.hbf.device.stacks;
        const auto start = r.global_addr - base_;
        const auto end = start + std::min<std::uint64_t>(
                                     r.size_bytes, region.end - r.global_addr);
        for (auto addr = start; addr < end;
             addr += page_bytes - addr % page_bytes) {
            if (recent.addresses.size() < max_pages)
                recent.addresses.insert(addr - addr % page_bytes);
            if (lookahead_ && region.begin == lookahead_->source)
                online_->suggest_prefetch(lookahead_->target - base_ +
                                          (addr - (region.begin - base_)));
        }
    }

    void suggest_previous_step() {
        if (!lookahead_ || !epoch_) return;
        const auto previous = recent_demand_.find(lookahead_->target);
        if (previous == recent_demand_.end() ||
            previous->second.epoch != epoch_ - 1)
            return;
        for (auto address : previous->second.addresses)
            online_->suggest_prefetch(address);
    }

    void initialize() {
        if (session_) return;
        native_config_.static_hbf_blocks_per_plane =
            std::max<std::uint64_t>(1, preload_end_ / static_bytes_ +
                                           (preload_end_ % static_bytes_ != 0));
        session_ = std::make_unique<f::SimulationSession>(native_config_);
        if (online_config_.enabled) {
            const auto& d = native_config_.hbf.device;
            online_ = std::make_unique<hbfsim::host::StaticReadController>(
                *session_,
                hbfsim::host::StaticReadController::Config{
                    .stacks = d.stacks,
                    .dies = d.channels_per_stack,
                    .planes_per_die = d.planes_per_die,
                    .channels = 16,
                    .channel_pending = static_cast<unsigned>(
                        online_config_.pending_pages_per_channel),
                    .mshrs_per_stack =
                        static_cast<unsigned>(online_config_.mshrs_per_stack),
                    .queue_bytes = online_config_.queue_bytes_per_stack,
                    .total_cache_bytes =
                        online_config_.fast_memory_bytes_per_stack,
                    .kv_cache_bytes = online_config_.kv_cache_bytes_per_stack,
                    .command_interval_ns = online_config_.command_interval_ns,
                    .kv_latency_ns = online_config_.fast_memory_latency_ns,
                    .kv_bandwidth_GBps =
                        online_config_.fast_memory_bandwidth_GBps_per_stack,
                    .transfer_bandwidth_GBps =
                        online_config_.transfer_bandwidth_GBps_per_stack,
                    .sense_latency_ns = d.t_read_page_ns,
                    .ready_plane = online_config_.scheduler == "ready_plane",
                    .channel_by_physical_plane =
                        online_config_.channel_by_physical_plane,
                    .cache_admission =
                        cache_admission(online_config_.cache_admission),
                });
            online_->context(epoch_, scope_);
            suggest_previous_step();
            online_->observe_senses([this](std::uint64_t local_address) {
                if (channel_interleaved_) {
                    const auto bytes =
                        native_config_.hbf.device.page_size_bytes;
                    local_address =
                        channel_page(local_address / bytes, true) * bytes;
                }
                const auto* region = static_region(base_ + local_address);
                ++role_senses_[region ? region->role : Unclassified];
            });
        }
    }

public:
    bool try_submit(const MemRequest& r, int now) override {
        if (r.size_bytes <= 0 || r.global_addr < base_ ||
            r.operation != MemoryOperation::Read ||
            (online_config_.enabled && r.read_path != MemoryReadPath::Host))
            throw std::invalid_argument(
                "FlashLab static image requires valid reads");
        if (pending_requests() >= static_cast<std::size_t>(capacity_)) {
            ++stats_.admission_retries;
            return false;
        }
        const double at = clock_.first_edge_at_or_after(now) / 1000.0;
        if (online_config_.enabled) {
            initialize();
            const auto* region = static_region(r.global_addr);
            const bool cacheable = region && region->cacheable;
            std::function<std::uint64_t(std::uint64_t)> map_page;
            if (channel_interleaved_) {
                map_page = [this](std::uint64_t page) {
                    return channel_page(page);
                };
            } else if (region && region->role == IndexKey &&
                       address_group_planes_) {
                map_page = [this, region](std::uint64_t page) {
                    return map_index_page(page, *region);
                };
            }
            if (!online_->submit(r.request_id, r.global_addr - base_,
                                 r.size_bytes, cacheable, at, map_page,
                                 r.speculative)) {
                ++stats_.admission_retries;
                return false;
            }
            online_requests_.emplace(r.request_id, r);
            if (online_config_.layer_lookahead_prefetch && region &&
                region->role == MainKV)
                observe_main_kv_demand(r, *region);
        } else {
            staged_.push_back({r, at});
        }
        ++stats_.accepted_requests;
        return true;
    }
    std::size_t read_channel(std::uint64_t address) override {
        if (!online_config_.enabled) return 0;
        initialize();
        return online_->read_channel(mapped_read_page(address));
    }

    void promote_read(std::uint64_t address) override {
        if (online_) online_->promote(mapped_read_page(address));
    }

    std::uint64_t mapped_read_page(std::uint64_t address) const {
        const auto page =
            (address - base_) / native_config_.hbf.device.page_size_bytes;
        if (channel_interleaved_) return channel_page(page);
        const auto* region = static_region(address);
        if (region && region->role == IndexKey && address_group_planes_)
            return map_index_page(page, *region);
        return page;
    }

    std::vector<MemResponse> step(int now) override {
        if (online_ && (online_->pending() || online_->pending_prefetches())) {
            const auto at = clock_.first_edge_at_or_after(now) / 1000.0;
            for (const auto& response : online_->step(at)) {
                auto request = online_requests_.extract(response.id);
                pending_.push({response.finish_ns * 1000.0, request.mapped()});
            }
        }
        if (!staged_.empty()) {
            initialize();
            const double at = clock_.first_edge_at_or_after(now) / 1000.0;
            std::vector<f::SimulationTransaction> transactions;
            std::vector<MemRequest> requests;
            while (!staged_.empty() && staged_.front().arrival_ns <= at) {
                const auto staged = staged_.front();
                staged_.pop_front();
                f::SimulationTransaction transaction;
                transaction.id = std::to_string(++sequence_);
                transaction.target = f::SimulationTarget::HbfStatic;
                transaction.addr = staged.request.global_addr - base_;
                transaction.bytes = staged.request.size_bytes;
                transaction.issue_ns =
                    std::max(0.0, staged.arrival_ns - origin_);
                transaction.read_data_path =
                    staged.request.read_path == MemoryReadPath::Prefetch
                        ? f::ReadDataPath::Prefetch
                    : staged.request.read_path == MemoryReadPath::Resident
                        ? f::ReadDataPath::Resident
                        : f::ReadDataPath::Host;
                transactions.push_back(std::move(transaction));
                requests.push_back(staged.request);
            }
            if (!transactions.empty()) {
                f::SimulationBatchOptions options;
                options.frontier = std::vector<std::string>{};
                const auto result =
                    session_->run_batch("gtsim-" + std::to_string(sequence_),
                                        transactions, options);
                origin_ = result.blocking_finish_ns;
                if (result.completions.size() != requests.size())
                    throw std::runtime_error(
                        "invalid FlashLab completion batch");
                std::unordered_map<std::string, MemRequest> by_id;
                for (std::size_t i = 0; i < transactions.size(); ++i)
                    by_id.emplace(transactions[i].id, requests[i]);
                for (const auto& completion : result.completions) {
                    const auto request = by_id.at(completion.id);
                    pending_.push({completion.finish_ns * 1000.0, request});
                }
            }
        }
        std::vector<MemResponse> out;
        while (!pending_.empty() && pending_.top().ps <= clock_.ticks_at(now)) {
            auto r = pending_.top().r;
            if (statistics_interval_ps_) {
                const auto index =
                    static_cast<std::uint64_t>(pending_.top().ps) /
                    statistics_interval_ps_;
                read_bandwidth_bins_[index] += r.size_bytes;
            }
            pending_.pop();
            out.push_back({r.request_id, r.global_addr, r.tier, true,
                           r.size_bytes, r.operation, 0});
            ++stats_.completed_requests;
        }
        return out;
    }
    std::size_t pending_requests() const override {
        return pending_.size() + staged_.size() + online_requests_.size();
    }
    std::size_t pending_background_requests() const override {
        return online_ ? online_->pending_prefetches() : 0;
    }
    bool supports_sram_paths() const override {
        return !online_config_.enabled;
    }
    void read_context(std::uint64_t epoch, std::uint64_t scope,
                      std::optional<HBFReadLookahead> lookahead) override {
        lookahead_ =
            online_config_.layer_lookahead_prefetch ? lookahead : std::nullopt;
        if (lookahead_) {
            for (auto address : {lookahead_->source, lookahead_->target}) {
                const auto* region = static_region(address);
                if (!region || !region->cacheable || region->begin != address ||
                    region->end - address < lookahead_->bytes)
                    throw std::invalid_argument(
                        "invalid FlashLab KV lookahead region");
            }
        }
        epoch_ = epoch;
        scope_ = scope;
        if (online_) {
            online_->context(epoch, scope);
            suggest_previous_step();
        }
    }
    MemoryLocation locate(std::uint64_t address) const override {
        if (address < base_ || address - base_ >= raw_bytes_)
            throw std::invalid_argument("FlashLab SRAM address outside device");
        auto* self = const_cast<FlashLab*>(this);
        self->initialize();
        auto offset = address - base_;
        if (channel_interleaved_) {
            const auto bytes = native_config_.hbf.device.page_size_bytes;
            offset = channel_page(offset / bytes) * bytes + offset % bytes;
        }
        const auto a = session_->hbf_static_location(offset);
        return {
            static_cast<int>(a.stack),
            static_cast<int>(
                a.channel * native_config_.hbf.device.dies_per_channel + a.die),
            static_cast<int>(a.plane)};
    }
    MemoryBackendStatistics backend_statistics() const override {
        return stats_;
    }
    std::vector<MemoryBandwidthSample> bandwidth_samples() const override {
        std::vector<MemoryBandwidthSample> samples;
        samples.reserve(read_bandwidth_bins_.size());
        for (const auto& [index, bytes] : read_bandwidth_bins_) {
            const auto start = index * statistics_interval_ps_;
            samples.push_back({start,
                               start + statistics_interval_ps_,
                               {{"demand_read", bytes}},
                               {}});
        }
        return samples;
    }
    DeviceCounters device_counters() const override {
        DeviceCounters d;
        if (online_config_.enabled) {
            for (const auto* name :
                 {"nand_senses", "sense_commands", "sensed_bytes",
                  "kv_cache_hits", "kv_cache_misses", "merged_page_requests",
                  "kv_admissions", "kv_bypasses", "kv_evictions",
                  "kv_rereferences", "uncacheable_requests", "queue_rejections",
                  "sense_wait_ps", "array_busy_ps", "media_tail_ps",
                  "shared_transfer_ps", "prefetch_senses", "prefetch_hits",
                  "prefetch_merges"})
                d.cumulative.emplace(name, 0);
            for (const auto* name :
                 {"channel_pending_high_water", "mshr_high_water"})
                d.gauges.emplace(name, 0);
            const auto& dev = native_config_.hbf.device;
            const std::array<const char*, RoleCount> role_keys{
                "sensed_bytes_unclassified",
                "sensed_bytes_main_kv_history",
                "sensed_bytes_index_key_history",
                "sensed_bytes_weights",
            };
            for (std::size_t i = 0; i < role_keys.size(); ++i)
                d.cumulative.emplace(role_keys[i],
                                     role_senses_[i] * dev.page_size_bytes);
            d.unit_busy_ticks.resize(dev.stacks * dev.channels_per_stack *
                                     dev.planes_per_die);
            if (!online_) return d;
            for (unsigned i = 0; i < online_->stack_count(); ++i) {
                const auto& s = online_->stats(i);
                d.cumulative["nand_senses"] += s.senses;
                d.cumulative["sensed_bytes"] += s.senses * dev.page_size_bytes;
                d.cumulative["sense_commands"] += s.senses;
                d.cumulative["kv_cache_hits"] += s.cache_hits;
                d.cumulative["prefetch_senses"] += s.prefetch_senses;
                d.cumulative["prefetch_hits"] += s.prefetch_hits;
                d.cumulative["prefetch_merges"] += s.prefetch_merges;
                d.cumulative["kv_cache_misses"] += s.cache_misses;
                d.cumulative["merged_page_requests"] += s.merged;
                d.cumulative["kv_admissions"] += s.admissions;
                d.cumulative["kv_bypasses"] += s.bypasses;
                d.cumulative["kv_evictions"] += s.evictions;
                d.cumulative["kv_rereferences"] += s.rereferences;
                d.cumulative["uncacheable_requests"] += s.noncacheable;
                d.cumulative["queue_rejections"] += s.queue_rejected;
                d.cumulative["sense_wait_ps"] +=
                    static_cast<std::uint64_t>(s.wait_ns * 1000);
                d.cumulative["array_busy_ps"] +=
                    static_cast<std::uint64_t>(s.array_ns * 1000);
                d.cumulative["media_tail_ps"] +=
                    static_cast<std::uint64_t>(s.media_tail_ns * 1000);
                d.cumulative["shared_transfer_ps"] +=
                    static_cast<std::uint64_t>(s.transfer_ns * 1000);
                auto& channel = d.gauges["channel_pending_high_water"];
                channel = std::max(channel, s.channel_high_water);
                auto& mshr = d.gauges["mshr_high_water"];
                mshr = std::max(mshr, s.mshr_high_water);
            }
            const auto& busy = online_->plane_busy_ns();
            std::transform(busy.begin(), busy.end(), d.unit_busy_ticks.begin(),
                           [](double ns) {
                               return static_cast<std::uint64_t>(ns * 1000);
                           });
            return d;
        }
        if (!session_) {
            for (const auto* name :
                 {"nand_senses", "sense_commands", "sensed_bytes",
                  "setup_bytes", "setup_ps", "native_prefetch_fill_bytes",
                  "native_resident_read_bytes"})
                d.cumulative.emplace(name, 0);
            return d;
        }
        const auto* s = session_->hbf_stats();
        d.cumulative = {
            {"nand_senses", native_config_.hbf.device.grouped_geometry
                                ? s->group_sensed_pages
                                : s->page_reads},
            {"sense_commands", native_config_.hbf.device.grouped_geometry
                                   ? s->group_sense_commands
                                   : s->page_reads},
            {"sensed_bytes",
             (native_config_.hbf.device.grouped_geometry ? s->group_sensed_pages
                                                         : s->page_reads) *
                 native_config_.hbf.device.page_size_bytes},
            {"setup_bytes", 0},
            {"setup_ps", 0},
            {"native_prefetch_fill_bytes", s->prefetch_fill_bytes},
            {"native_resident_read_bytes", s->resident_read_bytes}};
        return d;
    }
    void preload_tensor(const TensorMetadata& tensor,
                        std::uint64_t bytes) override {
        preload_region(tensor.global_base_address, bytes, tensor.read_only);
        if (!online_config_.enabled) return;
        const bool main_kv =
            tensor.role.empty()
                ? std::any_of(online_config_.cache_tensor_suffixes.begin(),
                              online_config_.cache_tensor_suffixes.end(),
                              [&](const auto& suffix) {
                                  return tensor.name.ends_with(suffix);
                              })
                : tensor.role == "main_kv_history";
        Role role = Unclassified;
        if (main_kv)
            role = MainKV;
        else if (tensor.role == "index_key_history")
            role = IndexKey;
        else if (tensor.role == "weights")
            role = Weight;
        static_regions_.emplace(
            tensor.global_base_address,
            StaticRegion{
                tensor.global_base_address,
                tensor.global_base_address + bytes,
                role,
                main_kv && online_config_.kv_cache_bytes_per_stack != 0,
            });
    }
    void preload_region(std::uint64_t address, std::uint64_t bytes,
                        bool readonly) override {
        // Record the dense static image before session construction. Reserve enough
        // blocks per plane for the full declared weight extent, including large models.
        if (!readonly || address < base_ || address - base_ > raw_bytes_ ||
            bytes > raw_bytes_ - (address - base_))
            throw std::invalid_argument(
                "FlashLab preload exceeds device capacity");
        const auto end = address - base_ + bytes;
        if (session_ &&
            end > native_config_.static_hbf_blocks_per_plane * static_bytes_)
            throw std::invalid_argument(
                "cannot grow a measured FlashLab static image");
        preload_end_ = std::max(preload_end_, end);
    }
};
} // namespace
std::unique_ptr<MemoryBackend>
make_flashlab_backend(const HBFConfig& c, double f, std::uint64_t b) {
    return std::make_unique<FlashLab>(c, f, b);
}
} // namespace GTSim
