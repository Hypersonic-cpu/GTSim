#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>

namespace GTSim::HostProfile {

enum class Component { Other, Core, L2, ICNT, HBM, HBF, Count };
constexpr std::array names{"other", "core_l1", "l2", "icnt", "hbm", "hbf"};

using Clock = std::chrono::steady_clock;

struct Profile {
    const char* output = std::getenv("GTSIM_HOST_PROFILE");
    std::array<std::uint64_t, static_cast<unsigned>(Component::Count)> ns{};
    std::uint64_t samples{};
    std::uint64_t memory_only_samples{};

    ~Profile() {
        if (!output || !*output) return;
        std::ofstream file(output);
        file << "{\n  \"cycle_sample_period\": 127,\n  \"gpu_samples\": "
             << samples - memory_only_samples
             << ",\n  \"memory_only_samples\": " << memory_only_samples
             << ",\n  \"sampled_ns\": {";
        for (unsigned i = 0; i < names.size(); ++i) {
            if (i) file << ',';
            file << "\n    \"" << names[i] << "\": " << ns[i];
        }
        file << "\n  }\n}\n";
    }
};

inline thread_local Profile profile;
inline thread_local bool sampling = false;

class SampleCycle {
public:
    explicit SampleCycle(int cycle, bool memory_only = false)
        : previous_(sampling) {
        if (previous_) return;
        if (cycle % 127 != 13 || !profile.output || !*profile.output) return;
        sampling = true;
        ++profile.samples;
        profile.memory_only_samples += memory_only;
    }
    ~SampleCycle() {
        sampling = previous_;
    }

private:
    bool previous_;
};

class Scope;
inline thread_local Scope* current = nullptr;

class Scope {
public:
    explicit Scope(Component component)
        : component_(component) {
        if (!sampling) return;
        parent_ = current;
        current = this;
        start_ = Clock::now();
    }

    ~Scope() {
        if (!sampling) return;
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() -
                                                                 start_)
                .count();
        profile.ns[static_cast<unsigned>(component_)] += elapsed - child_ns_;
        current = parent_;
        if (parent_) parent_->child_ns_ += elapsed;
    }

    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Component component_;
    Scope* parent_{};
    Clock::time_point start_{};
    std::uint64_t child_ns_{};
};

} // namespace GTSim::HostProfile
