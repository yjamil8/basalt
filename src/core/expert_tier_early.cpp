// src/core/expert_tier_early.cpp - the expert copies started one layer early (basalt/core/early_fetch.hpp).
#include "basalt/core/expert_tier.hpp"

#include "basalt/log.hpp"

#include <cstdint>
#include <string>

namespace basalt::core {

// Every expert has a RAM place that never moves (the card holds copies alone: a home there could trade places with a RAM
// expert), so a copy's source stays put however long it takes, and the bus belongs to one card.
bool ExpertTier::early_ready(int layer) const {
    return s_.early_fetch > 0 && layer >= 0 && layer < n_layers_ && fetch_scratch_ != nullptr && fetch_scratch_banks_ == 2 &&
           !tier_failed_ && !direct_vram_ssd_ && !reads_.is_open() && peers_.empty() && homes_.file == 0 &&
           homes_.main == 0 && cuda_pinned(layer);
}

bool ExpertTier::on_its_way(int layer, int e) const {
    for (const Pending& p : pending_)
        if (p.layer == layer && p.expert == e) return true;
    for (const Queued& q : queue_)
        if (q.p.layer == layer && q.p.expert == e) return true;
    return false;
}

int ExpertTier::fetch_early(int layer, const int32_t* ids, int rows, int k) {
    if (!early_ready(layer)) return 0;
    int32_t pick[EarlyFetch::kMax];
    const int want = EarlyFetch::pick(ids, rows, k, n_expert_, s_.early_fetch, [&](int e) {
        return res_[(size_t) layer * n_expert_ + e] >= 0 || !pinned(layer, e) || on_its_way(layer, e);
    }, pick);
    if (want == 0) return 0;
    uint64_t bytes[EarlyFetch::kMax], off[EarlyFetch::kMax];
    for (int i = 0; i < want; ++i) bytes[i] = blob_bytes_at(layer, pick[i]);
    const int n = early_.start(layer, fetch_scratch_bank_bytes_, pick, bytes, want, off);
    if (n == 0) return 0;
    // the bank `layer`'s own fetches take next, behind the last layer that computed from it
    const int bank = fetch_scratch_bank_;
    if (fetch_scratch_released_[bank]) {
        cudaStreamWaitEvent(fetch_stream_, fetch_done_ev_[bank], 0);
        fetch_scratch_released_[bank] = false;
    }
    // On the fetches' own stream: behind the running layer's copies, and ahead of anything written to this bank later.
    uint8_t* const base = fetch_scratch_ + (size_t) bank * (size_t) fetch_scratch_bank_bytes_;
    for (int i = 0; i < n; ++i) {
        early_ok_[i] = cudaMemcpyAsync(base + off[i], blob_of(layer, pick[i]), bytes[i], cudaMemcpyHostToDevice, fetch_stream_) == cudaSuccess &&
                       cudaEventRecord(early_ev_[i], fetch_stream_) == cudaSuccess;
    }
    (void) cudaStreamQuery(fetch_stream_);   // submit the copies now
    return n;
}

// The routed experts whose copies started a layer ago get their scratch blob. One that landed joins the experts the card
// holds; one still on its way is `fetched`, and await_fetch waits for it. Returns how many are still on their way.
int ExpertTier::take_early(Lookup& lk, bool& busy) {
    early_waits_ = early_taken_ = 0;
    busy = false;
    if (early_.outstanding() == 0) return 0;
    const EarlyFetch::Take t = early_.take(
        lk.experts, lk.k,
        [&](int i) { return !lk.dev[i] && !lk.peer[i] && !lk.dropped[i]; },
        [&](int c) { return cudaEventQuery(early_ev_[c]) == cudaSuccess; });
    busy = t.busy;
    const uint8_t* const base = fetch_scratch_ + (size_t) fetch_scratch_bank_ * (size_t) fetch_scratch_bank_bytes_;
    for (int u = 0; u < t.n; ++u) {
        const int i = t.entry[u];
        if (!early_ok_[t.copy[u]]) continue;   // the copy never started: the CPU computes the expert
        lk.dev[i] = base + t.off[u];
        lk.host[i] = nullptr;
        lk.fetched[i] = !t.landed[u];
        if (!t.landed[u]) early_wait_[early_waits_++] = early_ev_[t.copy[u]];
        early_entry_[early_taken_++] = i;
        --cpu_;
        ++fetched_;
    }
    return early_waits_;
}

// An expert taken from the scratch that earns a slot, by the rule of a bus fetch: its bytes are on the card, so the slot
// fills from them behind the layer's own fetches, and the layer computes from the scratch meanwhile.
void ExpertTier::admit_early(int layer, const Lookup& lk, int entry, uint64_t recent_span) {
    claim(layer, lk.experts[entry], lk.dev[entry], fetch_stream_, false, /*whole=*/true, /*later=*/false, recent_span,
          cudaMemcpyDeviceToDevice);
}

bool ExpertTier::open_early(std::string& err) {
    if (s_.early_fetch <= 0) return true;
    for (cudaEvent_t& e : early_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = s_.name + ": cannot create the early fetches' events";
            return false;
        }
    return true;
}

// The scratch opens and closes with the prompts' loans: a line whenever that turns the early fetch on or off.
void ExpertTier::say_early() {
    if (s_.early_fetch <= 0 || n_layers_ <= 0) return;
    const bool on = early_ready(0);
    if (early_said_ == (int) on) return;
    early_said_ = on;
    if (on)
        basalt::log::info(s_.area.c_str(), "early fetch: up to %d experts a layer, in the fetch scratch's 2 banks of %.1f MiB",
                          s_.early_fetch, (double) fetch_scratch_bank_bytes_ / 1048576.0);
    else
        basalt::log::warn(s_.area.c_str(), "early fetch is off: it needs one card, every expert pinned in RAM and a fetch scratch of 2 banks (%d open)",
                          fetch_scratch_banks_);
}

}  // namespace basalt::core
