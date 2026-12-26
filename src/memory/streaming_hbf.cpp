#include "memory/base.h"

#include <queue>

namespace GTSim {
namespace {
class StreamingHBF final : public MemoryBackend {
public:
    StreamingHBF(const HBFConfig& config, double frequency, std::uint64_t base)
        : base_(base),
          page_bytes_(config.controller.page_bytes),
          sense_cycles_(config.read_latency_cycles),
          internal_cycles_(frequency * page_bytes_ *
                           config.controller.host_channels_per_stack /
                           (1000.0 * config.streaming_internal_GBps_per_stack)),
          external_cycles_(frequency * page_bytes_ *
                           config.controller.host_channels_per_stack *
                           config.controller.stacks /
                           (1000.0 * config.read_bw_GBps)),
          channels_(config.controller.stacks *
                    config.controller.host_channels_per_stack) {}

    std::size_t read_channel(std::uint64_t address) override {
        return (address - base_) / page_bytes_ % channels_.size();
    }

    bool try_submit(const MemRequest& request, int now) override {
        if (request.operation != MemoryOperation::Read ||
            request.size_bytes != page_bytes_ || request.global_addr < base_ ||
            (request.global_addr - base_) % page_bytes_)
            throw std::invalid_argument(
                "streaming HBF only accepts aligned page reads");
        auto& channel = channels_[read_channel(request.global_addr)];
        channel.internal_end =
            std::max(channel.internal_end,
                     static_cast<double>(now) + sense_cycles_) +
            internal_cycles_;
        channel.external_end =
            std::max(channel.external_end, channel.internal_end) +
            external_cycles_;
        completions_.push({channel.external_end, request});
        ++reads_;
        ++pending_;
        return true;
    }

    std::vector<MemResponse> step(int now) override {
        std::vector<MemResponse> result;
        while (!completions_.empty() && completions_.top().ready <= now) {
            const auto& request = completions_.top().request;
            result.push_back({request.request_id, request.global_addr,
                              MemoryTier::HBF, true, request.size_bytes});
            completions_.pop();
            --pending_;
        }
        return result;
    }

    std::size_t pending_requests() const override {
        return pending_;
    }

    DeviceCounters device_counters() const override {
        DeviceCounters result;
        result.cumulative["nand_senses"] = reads_;
        result.cumulative["sensed_bytes"] = reads_ * page_bytes_;
        return result;
    }

    void preload_region(std::uint64_t, std::uint64_t, bool read_only) override {
        if (!read_only)
            throw std::invalid_argument(
                "streaming HBF requires read-only data");
    }

private:
    struct Channel {
        double internal_end{}, external_end{};
    };
    struct Completion {
        double ready;
        MemRequest request;
        bool operator>(const Completion& other) const {
            return std::pair{ready, request.request_id} >
                   std::pair{other.ready, other.request.request_id};
        }
    };

    std::uint64_t base_;
    int page_bytes_, sense_cycles_;
    double internal_cycles_, external_cycles_;
    std::vector<Channel> channels_;
    std::priority_queue<Completion, std::vector<Completion>,
                        std::greater<Completion>>
        completions_;
    std::size_t pending_{};
    std::uint64_t reads_{};
};
} // namespace

std::unique_ptr<MemoryBackend>
make_streaming_hbf_backend(const HBFConfig& config, double frequency,
                           std::uint64_t base) {
    return std::make_unique<StreamingHBF>(config, frequency, base);
}
} // namespace GTSim
