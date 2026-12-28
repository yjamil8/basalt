// src/models/mistral5/kv_ensure.hpp - which starts lend the KV tail, and recovery when KV backing hits a VRAM floor.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

/// Combine two populated pools' kv_pool_fits_after results. A pool already fitting (-1) needs no release.
constexpr int kv_pair_fits_after(int a, int b) {
    if (a == 0 || b == 0) return 0;
    return a == 1 || b == 1 ? 1 : -1;
}

enum class KvEnsureStep {
    Shrink,
    PartialLend,
    LendAll,
    DropPromptRoom,
    Refuse,
};

struct KvEnsureState {
    int attempt = 0;
    bool keep_prompt = true;
    bool lent = false;
    bool shrunk = false;

    bool needs_restore() const { return lent || shrunk; }
};

/// Bytes of mapped extension slots the prompt path can shrink before allocating.
inline uint64_t kv_ensure_shrinkable_ext(bool frozen, bool can_partial_lend, int64_t mapped_ext) {
    return !frozen && !can_partial_lend && mapped_ext > 0 ? (uint64_t) mapped_ext : 0;
}

/// Prompt staging gives up temporary decode copies and shrinkable extension slots before allocating.
/// Count that reclaimable space toward the soft prompt reserve, never toward the card's free-memory floor.
inline uint64_t kv_ensure_keep_free(uint64_t free_floor, uint64_t prompt_room, const KvEnsureState& st,
                                    uint64_t copies = 0, uint64_t ext_bytes = 0) {
    if (!st.keep_prompt) return free_floor;
    const uint64_t rem = prompt_room > copies ? prompt_room - copies : 0;
    return free_floor + (rem > ext_bytes ? rem - ext_bytes : 0);
}

/// Next recovery step after KV backing failed for device room (not a full KV pool, and the KV pool is usable).
/// Preserves the soft prompt reserve while borrowable copies can still be shrunk or lent, then drops it down to
/// `free_floor` rather than refusing the conversation (PromptPath::begin degrades to narrower chunks or decode windows).
inline KvEnsureStep kv_ensure_next_step(const KvEnsureState& st, bool frozen, bool has_homes, bool can_partial_lend,
                                        uint64_t prompt_room) {
    if (!frozen) {
        if (st.attempt == 0) return KvEnsureStep::Shrink;
        if (!has_homes) {
            if (st.attempt == 1 && can_partial_lend) return KvEnsureStep::PartialLend;
            if (st.attempt <= 2) return KvEnsureStep::LendAll;
        }
    }
    if (st.keep_prompt && prompt_room > 0) return KvEnsureStep::DropPromptRoom;
    return KvEnsureStep::Refuse;
}

/// Whether the start may place expert copies in the space of the KV cells past the default context, to be
/// returned as they map. One card's automatic copies may with one slot, and with several slots when `lazy_ok`
/// says the KV array can back lazily. Beside a second card only a one-slot start may, and only if `lazy_ok`
/// says so. `lazy_ok` reads the device, so it is asked only when the answer depends on it.
template <class LazyOk>
bool lends_kv_tail(bool past_default, bool one_card_copies, bool peer_copies, int slots, LazyOk&& lazy_ok) {
    if (!past_default) return false;
    if (one_card_copies) return slots == 1 || lazy_ok();
    return peer_copies && slots == 1 && lazy_ok();
}

}  // namespace basalt::models::mistral5
