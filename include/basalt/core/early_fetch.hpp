// include/basalt/core/early_fetch.hpp - the bookkeeping of expert copies started one layer early: which guessed experts to
// copy, where in the fetch scratch they land, and what the layer's lookup makes of them. Free of CUDA, so a CPU test can
// drive every hand-over; ExpertTier owns the copies themselves.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::core {

/// At most one layer has early copies at a time: they start after layer l's own fetches and end at the next lookup, which
/// takes the routed ones and discards the rest. They sit at the end of the scratch bank that lookup's fetches fill from
/// the start, so neither overwrites the other, and never in an expert slot, so no eviction can meet them.
class EarlyFetch {
public:
    static constexpr int kMax = 4;                 ///< guesses a layer
    static constexpr uint64_t kReadPast = 4096;    ///< bytes kept after the last blob (the kernels' last loads)

    struct Counts {
        int64_t started = 0;   ///< copies started
        int64_t used = 0;      ///< of them, routed by the layer: computed on the card
        int64_t wrong = 0;     ///< discarded: not routed, or on the card by then
        int64_t waited = 0;    ///< of the used ones, still on their way at the lookup
        int64_t late = 0;      ///< layers whose guesses had not reached the host in time: no copy
    };

    /// The first `want` experts to copy of the guessed `ids` [rows][k], each row's in descending score: by the best place
    /// any row gives them, then by row. `skip(e)`: already on the card or on its way, or its bytes cannot be copied.
    template <class Skip>
    static int pick(const int32_t* ids, int rows, int k, int n_expert, int want, Skip&& skip, int32_t* out) {
        int n = 0;
        want = std::min(want, kMax);
        for (int j = 0; j < k; ++j)
            for (int r = 0; r < rows; ++r) {
                if (n >= want) return n;
                const int32_t e = ids[r * k + j];
                if (e < 0 || e >= n_expert || std::find(out, out + n, e) != out + n || skip(e)) continue;
                out[n++] = e;
            }
        return n;
    }

    /// Places the copies of `layer`'s picked experts at the end of a bank of `bank_bytes`; off[i] is pick i's offset in it.
    /// Returns how many fit: at most half the bank, so the layer's own fetches keep the rest.
    int start(int layer, uint64_t bank_bytes, const int32_t* picks, const uint64_t* bytes, int n, uint64_t* off) {
        abandon();
        if (bank_bytes <= kReadPast) return 0;
        const uint64_t end = (bank_bytes - kReadPast) & ~uint64_t(255);
        uint64_t used = 0;
        for (int i = 0; i < std::min(n, kMax); ++i) {
            const uint64_t aligned = (bytes[i] + 255) & ~uint64_t(255);
            if (used + aligned > bank_bytes / 2) break;
            used += aligned;
            off[i] = off_[i] = end - used;
            expert_[i] = picks[i];
            ++n_;
        }
        if (n_ == 0) return 0;
        layer_ = layer;
        floor_ = end - used;
        c_.started += n_;
        return n_;
    }

    /// A lookup of `layer` begins. Copies made for another layer (a window that failed between layers) are discarded, and
    /// a finished layer's place in the bank is free again.
    void enter(int layer) {
        if (layer != layer_ || taken_) abandon();
    }

    /// What `layer`'s fetch may fill of a bank of `bank_bytes`, from its start.
    uint64_t room(uint64_t bank_bytes) const { return layer_ >= 0 ? std::min(floor_, bank_bytes) : bank_bytes; }

    struct Take {
        int n = 0;                ///< copies used
        int entry[kMax] = {};     ///< [used] the lookup entry it serves
        int copy[kMax] = {};      ///< [used] which copy it is
        uint64_t off[kMax] = {};  ///< [used] its offset in the bank
        bool landed[kMax] = {};   ///< [used] its copy had landed
        bool busy = false;        ///< a copy, used or wrong, is still on the bus
    };
    /// Hands the copies over to the lookup that `enter` opened: an entry i of `experts` [k] with a copy and `missing(i)` (no card
    /// has it) takes it; the copies nothing takes are wrong. `landed(copy)` asks whether a copy is done.
    template <class Missing, class Landed>
    Take take(const int* experts, int k, Missing&& missing, Landed&& landed) {
        Take t;
        if (n_ == 0) return t;
        for (int c = 0; c < n_; ++c) {
            const bool done = landed(c);
            t.busy = t.busy || !done;
            int i = 0;
            while (i < k && !(experts[i] == expert_[c] && missing(i))) ++i;
            if (i == k) {
                ++c_.wrong;
                continue;
            }
            t.entry[t.n] = i;
            t.copy[t.n] = c;
            t.off[t.n] = off_[c];
            t.landed[t.n] = done;
            ++t.n;
            ++c_.used;
            c_.waited += !done;
        }
        n_ = 0;
        taken_ = true;
        return t;
    }

    /// Whatever is under way serves nobody: the scratch closes, or another layer's lookup came.
    void abandon() {
        c_.wrong += n_;
        n_ = 0;
        layer_ = -1;
        floor_ = 0;
        taken_ = false;
    }

    void late() { ++c_.late; }
    int outstanding() const { return n_; }
    const Counts& counts() const { return c_; }

private:
    int layer_ = -1;        ///< the layer the copies are for; its place in the bank holds until the next lookup (-1: none)
    int n_ = 0;             ///< copies no lookup has seen yet
    bool taken_ = false;    ///< the layer's lookup came
    uint64_t floor_ = 0;    ///< where the copies begin in the bank
    int32_t expert_[kMax] = {};
    uint64_t off_[kMax] = {};
    Counts c_;
};

/// Whether finish_cpu may learn the bus's share of the misses from a layer: only when the layer's own fetches, which the
/// share sized, had the bus to themselves.
constexpr bool learns_bus_share(bool fetched, bool early_busy) { return fetched && !early_busy; }

}  // namespace basalt::core
