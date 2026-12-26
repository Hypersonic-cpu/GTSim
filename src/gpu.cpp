#include "gpu.h"
#include "runtime/host_profile.h"
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <exception>
#include <string_view>

namespace GTSim {

// Route a completed remote access back to the originating subpartition
static void
route_completion_to_origin(int node_id, int src_sm_id, int current_cycle,
                           std::vector<Subpartition*>* node_id_to_sp,
                           std::vector<SM*>& sms) {
    if (!node_id_to_sp || node_id < 0 ||
        node_id >= static_cast<int>(node_id_to_sp->size())) {
        return;
    }
    auto* sp = (*node_id_to_sp)[node_id];
    if (!sp) return;

    bool finished = sp->handle_memory_completion(node_id, current_cycle);
    if (finished && src_sm_id >= 0 &&
        src_sm_id < static_cast<int>(sms.size())) {
        sms[src_sm_id]->on_node_complete(node_id);
    }
}

static bool enqueue_forward_to_destination_sram(
    const NoCRequest& req, int current_cycle, std::vector<SM*>& sms,
    std::unordered_multimap<int, NoCPendingEntry>& pending_remote_reads,
    std::unordered_multimap<int, NoCPendingEntry>& pending_remote_writes) {
    int dst = req.dst_sm_id;
    if (dst < 0 || dst >= static_cast<int>(sms.size())) {
        return true;
    }

    bool enqueued = sms[dst]->sram->enqueue(
        req.node_id, req.bytes, current_cycle, req.bank_conflict, req.is_write);
    if (!enqueued) {
        return false;
    }

    NoCPendingEntry entry{req.node_id, req.src_sm_id, req.dst_sm_id, req.bytes,
                          req.bank_conflict};
    if (req.is_write) {
        pending_remote_writes.insert({req.node_id, entry});
    } else {
        pending_remote_reads.insert({req.node_id, entry});
    }
    return true;
}

static int requested_core_threads() {
    const char* value = std::getenv("GTSIM_CORE_THREADS");
    if (!value) return 1;
    const std::string_view setting(value);
    int threads = 0;
    const auto end = setting.data() + setting.size();
    const auto parsed = std::from_chars(setting.data(), end, threads);
    if (parsed.ec != std::errc{} || parsed.ptr != end || threads < 1)
        throw std::invalid_argument(
            "GTSIM_CORE_THREADS must be a positive integer");
#ifndef _OPENMP
    if (threads > 1)
        throw std::invalid_argument(
            "parallel SM simulation requires an OpenMP build");
#endif
    return threads;
}

static bool has_sm_local_dependencies(const DAG& graph) {
    for (const auto* node : graph.nodes) {
        const bool runtime_dispatch =
            graph.unassigned_ctas.contains(node->thread_block_id);
        if (node->op_type == OpType::TCGEN05_MMA ||
            (!runtime_dispatch && node->sm_id < 0))
            return false;

        const auto on_same_sm = [&](const DAGNode* child) {
            if (runtime_dispatch ||
                graph.unassigned_ctas.contains(child->thread_block_id))
                return child->thread_block_id == node->thread_block_id;
            return child->sm_id == node->sm_id;
        };
        if (!std::ranges::all_of(node->children, on_same_sm) ||
            !std::ranges::all_of(node->issue_children, on_same_sm))
            return false;
    }
    return true;
}

void GPU::bind_core_graph(
    const DAG& graph, std::deque<std::vector<DAGNode*>> pending_ctas,
    const std::function<void(int, int)>& completion_observer,
    const std::function<void(int, int)>& tma_issue_observer) {
    core_threads_ = requested_core_threads();
    core_graph_bound_ = true;
    kernel_sms_.clear();
    const bool sm_local = !noc && has_sm_local_dependencies(graph);
    ordered_l2_admission_ =
        sm_local && std::ranges::any_of(graph.nodes, is_l2_dram_op);
    pending_ctas_ = std::move(pending_ctas);
    dispatch_ctas(0);
    for (auto* sm : sms)
        if (!sm->all_tb_ids.empty()) kernel_sms_.push_back(sm);
    independent_sms_ = sm_local && core_threads_ > 1 && kernel_sms_.size() >= 8;
    tma_issued_.resize(
        independent_sms_ || ordered_l2_admission_ ? kernel_sms_.size() : 0);
    completion_observer_ = &completion_observer;
    tma_issue_observer_ = &tma_issue_observer;
}

void GPU::unbind_core_graph() {
    core_graph_bound_ = false;
    independent_sms_ = false;
    ordered_l2_admission_ = false;
    kernel_sms_.clear();
    tma_issued_.clear();
    pending_ctas_.clear();
    completion_observer_ = nullptr;
    tma_issue_observer_ = nullptr;
}

void GPU::dispatch_ctas(int current_cycle) {
    if (pending_ctas_.empty()) return;
    for (auto* sm : sms) {
        if (!sm->can_claim_cta(current_cycle)) continue;
        sm->dispatch_unassigned_cta(pending_ctas_.front(), *node_id_to_sm);
        pending_ctas_.pop_front();
        if (pending_ctas_.empty()) return;
    }
}

void GPU::step_cores(int current_cycle) {
    dispatch_ctas(current_cycle);
    const bool parallel =
        independent_sms_ && !*completion_observer_ && !*tma_issue_observer_;
    if (parallel || ordered_l2_admission_) {
        const int threads =
            parallel
                ? std::min(core_threads_, static_cast<int>(kernel_sms_.size()))
                : 1;
        step_ordered_cores(current_cycle, threads);
        return;
    }
    const auto& cores = core_graph_bound_ ? kernel_sms_ : sms;
    for (auto* sm : cores) sm->step(current_cycle, l2);
}

void GPU::step_ordered_cores(int current_cycle, int threads) {
    const auto count = static_cast<int>(kernel_sms_.size());
    for (int i = 0; i < count; ++i)
        tma_issued_[i] = kernel_sms_[i]->tma->step(current_cycle, l2);

    const auto step_sm = [&](int index) {
        kernel_sms_[index]->step(current_cycle, l2, nullptr,
                                 std::move(tma_issued_[index]),
                                 ordered_l2_admission_);
    };
    if (threads == 1) {
        for (int i = 0; i < count; ++i) step_sm(i);
    } else {
#ifdef _OPENMP
        std::exception_ptr failure;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < count; ++i) {
            try {
                step_sm(i);
            } catch (...) {
#pragma omp critical(gtsim_core_exception)
                {
                    if (!failure) failure = std::current_exception();
                }
            }
        }
        if (failure) std::rethrow_exception(failure);
#endif
    }
    if (ordered_l2_admission_)
        for (auto* sm : kernel_sms_) sm->submit_l2_requests(current_cycle, l2);
}

void GPU::step(int current_cycle) {
    HostProfile::SampleCycle sample(current_cycle);
    HostProfile::Scope tick(HostProfile::Component::Other);
    // Step 1: Step L2 and its DRAM backend through the memory system.
    auto completed = memory_system->step(current_cycle);
    for (int node_id : completed) {
        if (node_id_to_sp && node_id >= 0 &&
            node_id < static_cast<int>(node_id_to_sp->size())) {
            if (auto* sp = (*node_id_to_sp)[node_id]) {
                bool finished =
                    sp->handle_memory_completion(node_id, current_cycle);
                if (finished && node_id_to_sm &&
                    node_id < static_cast<int>(node_id_to_sm->size())) {
                    int sm_id = (*node_id_to_sm)[node_id];
                    if (sm_id >= 0 && sm_id < static_cast<int>(sms.size())) {
                        sms[sm_id]->on_node_complete(node_id);
                    }
                }
            }
        }
    }

    {
        HostProfile::Scope interconnect(HostProfile::Component::ICNT);
        // Step 2: Retry forward->SRAM failures (destination SRAM backpressure).
        if (noc) {
            size_t forward_retry_count = forward_to_sram_retry_queue.size();
            while (forward_retry_count-- > 0) {
                NoCForwardRetryEntry retry =
                    forward_to_sram_retry_queue.front();
                forward_to_sram_retry_queue.pop_front();
                if (!enqueue_forward_to_destination_sram(
                        retry.req, current_cycle, sms, pending_remote_reads,
                        pending_remote_writes)) {
                    forward_to_sram_retry_queue.push_back(retry);
                }
            }
        }

        // Step 3: Step NoC and handle completed NoC requests
        if (noc) {
            auto noc_completed = noc->step(current_cycle);
            for (const auto& req : noc_completed) {
                if (req.phase == NoCPhase::FORWARD) {
                    // Forward complete: enqueue to target SM's SRAM.
                    // If SRAM is full, keep request and retry next cycle.
                    if (!enqueue_forward_to_destination_sram(
                            req, current_cycle, sms, pending_remote_reads,
                            pending_remote_writes)) {
                        forward_to_sram_retry_queue.push_back({req});
                    }
                } else {
                    // RETURN complete: read data arrived back at source SM
                    route_completion_to_origin(req.node_id, req.src_sm_id,
                                               current_cycle, node_id_to_sp,
                                               sms);
                }
            }

            // Retry return-hop enqueue after NoC step so freed queue slots are
            // visible before new forward traffic is injected by SM pipelines.
            size_t return_retry_count = return_retry_queue.size();
            while (return_retry_count-- > 0) {
                NoCReturnRetryEntry retry = return_retry_queue.front();
                return_retry_queue.pop_front();
                const auto& entry = retry.entry;
                if (!noc->enqueue_return(entry.node_id, entry.src_sm_id,
                                         entry.dst_sm_id, entry.bytes,
                                         entry.bank_conflict, current_cycle)) {
                    return_retry_queue.push_back(retry);
                }
            }
        }
    }

    HostProfile::Scope cores(HostProfile::Component::Core);
    // Step 4: Step each SM
    // If NoC is enabled, collect unhandled SRAM completions (remote accesses)
    if (noc) {
        for (auto* sm_inst : sms) {
            std::vector<int> unhandled;
            sm_inst->step(current_cycle, l2, &unhandled);

            for (int node_id : unhandled) {
                // Check pending_remote_reads: need NoC return hop
                auto read_range = pending_remote_reads.equal_range(node_id);
                auto read_it = read_range.first;
                if (read_it != pending_remote_reads.end()) {
                    const auto& entry = read_it->second;
                    // Enqueue return: data travels from dst_sm back to src_sm
                    if (!noc->enqueue_return(
                            entry.node_id, entry.src_sm_id, entry.dst_sm_id,
                            entry.bytes, entry.bank_conflict, current_cycle)) {
                        return_retry_queue.push_back({entry});
                    }
                    pending_remote_reads.erase(read_it);
                    continue;
                }

                // Check pending_remote_writes: route directly to origin
                auto write_range = pending_remote_writes.equal_range(node_id);
                auto write_it = write_range.first;
                if (write_it != pending_remote_writes.end()) {
                    const auto& entry = write_it->second;
                    route_completion_to_origin(entry.node_id, entry.src_sm_id,
                                               current_cycle, node_id_to_sp,
                                               sms);
                    pending_remote_writes.erase(write_it);
                }
            }
        }
    } else {
        step_cores(current_cycle);
    }
}

} // namespace GTSim
