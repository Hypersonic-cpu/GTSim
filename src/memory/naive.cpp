#include "memory/naive.h"
namespace GTSim {
namespace {
// Per-channel copies of the existing HBM service law. Only active channels are
// advanced; historical aggregate-naive profiles retain their original model.
class ChannelizedHBM final : public MemoryBackend {
public:
    ChannelizedHBM(const HBMConfig& config, double frequency)
        : capacity_(config.capacity_bytes_per_stack * config.stacks) {
        const int count = config.stacks * config.channels_per_stack;
        auto channel = config;
        channel.read_bw_GBps /= count;
        channel.write_max_bw_GBps /= count;
        channel.queue_capacity = std::max(1, config.queue_capacity / count);
        active_flags_.resize(count);
        stats_.channel_transactions.resize(count);
        for (int i = 0; i < count; ++i)
            channels_.push_back(std::make_unique<HBMModel>(channel, frequency));
    }
    bool try_submit(const MemRequest& request, int now) override {
        if (request.size_bytes <= 0 || request.size_bytes > 128 ||
            request.global_addr % 128 + request.size_bytes > 128)
            throw std::invalid_argument(
                "channelized naive HBM transaction crosses a 128B stripe");
        if (request.global_addr >= capacity_ ||
            static_cast<std::uint64_t>(request.size_bytes) >
                capacity_ - request.global_addr)
            throw std::out_of_range(
                "physical address exceeds configured HBM stack capacity");
        const auto channel = (request.global_addr / 128) % channels_.size();
        if (!channels_[channel]->try_submit(request, now)) return false;
        if (!active_flags_[channel]) {
            active_flags_[channel] = true;
            active_.push_back(channel);
        }
        ++pending_;
        ++stats_.accepted_requests;
        ++stats_.channel_transactions[channel];
        return true;
    }
    std::vector<MemResponse> step(int now) override {
        std::vector<MemResponse> result;
        std::size_t retained = 0;
        for (int id : active_) {
            auto completed = channels_[id]->step(now);
            pending_ -= completed.size();
            stats_.completed_requests += completed.size();
            result.insert(result.end(), completed.begin(), completed.end());
            if (channels_[id]->pending_requests())
                active_[retained++] = id;
            else
                active_flags_[id] = false;
        }
        active_.resize(retained);
        return result;
    }
    std::size_t pending_requests() const override {
        return pending_;
    }
    MemoryBackendStatistics backend_statistics() const override {
        return stats_;
    }

    std::vector<MemoryBandwidthSample> bandwidth_samples() const override {
        std::map<std::pair<std::uint64_t, std::uint64_t>, MemoryBandwidthSample>
            merged;
        for (const auto& channel : channels_) {
            for (const auto& sample : channel->bandwidth_samples()) {
                auto& target = merged[{sample.start_ps, sample.end_ps}];
                target.start_ps = sample.start_ps;
                target.end_ps = sample.end_ps;
                for (const auto& [name, bytes] : sample.bytes)
                    target.bytes[name] += bytes;
                for (const auto& [name, count] : sample.counts)
                    target.counts[name] += count;
            }
        }
        std::vector<MemoryBandwidthSample> result;
        result.reserve(merged.size());
        for (auto& [interval, sample] : merged)
            result.push_back(std::move(sample));
        return result;
    }

private:
    const std::uint64_t capacity_;
    std::size_t pending_{};
    std::vector<std::unique_ptr<HBMModel>> channels_;
    std::vector<int> active_;
    std::vector<bool> active_flags_;
    MemoryBackendStatistics stats_;
};
} // namespace

#ifdef GTSIM_ENABLE_RAMULATOR2
std::unique_ptr<MemoryBackend>
make_ramulator_hbm_backend(const HBMConfig& config, double core_frequency_mhz);
#endif

std::unique_ptr<MemoryBackend> make_hbm_backend(const HBMConfig& config,
                                                double core_frequency_mhz) {
    switch (config.backend) {
    case HBMBackend::Naive:
        if (config.model_channels)
            return std::make_unique<ChannelizedHBM>(config, core_frequency_mhz);
        return std::make_unique<HBMModel>(config, core_frequency_mhz);
    case HBMBackend::Ramulator2:
#ifdef GTSIM_ENABLE_RAMULATOR2
        return make_ramulator_hbm_backend(config, core_frequency_mhz);
#else
        throw std::runtime_error("Ramulator2 backend requested; rebuild with "
                                 "-DGTSIM_ENABLE_RAMULATOR2=ON");
#endif
    }
    throw std::invalid_argument("unknown HBM backend");
}

} // namespace GTSim
