// tests/core/early_fetch_test.cpp - the copies started one layer early (core::EarlyFetch): the choice of guess, every way a
// copy meets the layer's lookup, and a simulated scratch whose bus lags, with failed windows and loans between layers.
#include "basalt/core/early_fetch.hpp"

#include <cstdint>
#include <cstdio>
#include <deque>
#include <vector>

using basalt::core::EarlyFetch;
using basalt::core::learns_bus_share;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kExperts = 32, kK = 4;
constexpr uint64_t kBank = 1 << 20, kBlob = 100000;

const auto never = [](int) { return false; };
const auto always = [](int) { return true; };

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
    int below(int n) { return (int) (next() % (uint32_t) n); }
};

int start(EarlyFetch& e, int layer, std::vector<int32_t> picks, uint64_t* off, uint64_t bank = kBank, uint64_t blob = kBlob) {
    const std::vector<uint64_t> bytes(picks.size(), blob);
    return e.start(layer, bank, picks.data(), bytes.data(), (int) picks.size(), off);
}

void choice_of_guess() {
    int32_t out[EarlyFetch::kMax];
    const int32_t one[] = {7, 3, 9, 1};
    CHECK(EarlyFetch::pick(one, 1, 4, kExperts, 1, never, out) == 1 && out[0] == 7);
    // the best place any row gives an expert decides, then the row
    const int32_t two[] = {7, 3, 9, 1, 5, 9, 3, 2};
    CHECK(EarlyFetch::pick(two, 2, 4, kExperts, 4, never, out) == 4);
    CHECK(out[0] == 7 && out[1] == 5 && out[2] == 3 && out[3] == 9);
    // held experts and those on their way are passed over, never waited for
    CHECK(EarlyFetch::pick(two, 2, 4, kExperts, 1, [](int e) { return e == 7 || e == 5; }, out) == 1 && out[0] == 3);
    CHECK(EarlyFetch::pick(two, 2, 4, kExperts, 1, always, out) == 0);
    // an expert two rows guess is one copy; a dropped entry and a bad id are none
    const int32_t odd[] = {-1, 4, 99, 4};
    CHECK(EarlyFetch::pick(odd, 1, 4, kExperts, 4, never, out) == 1 && out[0] == 4);
    const int32_t same[] = {6, 6, 6, 6};
    CHECK(EarlyFetch::pick(same, 4, 1, kExperts, 4, never, out) == 1 && out[0] == 6);
    CHECK(EarlyFetch::pick(one, 1, 4, kExperts, 0, never, out) == 0);
    CHECK(EarlyFetch::pick(one, 1, 4, kExperts, 100, never, out) == EarlyFetch::kMax);
    // windows of every width read their own rows alone
    std::vector<int32_t> wide(8 * kK);
    for (size_t i = 0; i < wide.size(); ++i) wide[i] = (int32_t) i;
    for (int rows = 1; rows <= 8; ++rows) {
        const int n = EarlyFetch::pick(wide.data(), rows, kK, kExperts, 4, never, out);
        CHECK(n == 4);
        for (int i = 0; i < n; ++i) CHECK(out[i] < rows * kK);
        for (int i = 0; i < std::min(rows, n); ++i) CHECK(out[i] == i * kK);
    }
}

void place_in_the_bank() {
    EarlyFetch e;
    CHECK(e.room(kBank) == kBank);   // nothing early: a layer's own fetches have the whole bank
    uint64_t off[EarlyFetch::kMax] = {};
    CHECK(start(e, 3, {1, 2}, off) == 2);
    CHECK(off[0] % 256 == 0 && off[1] % 256 == 0);
    CHECK(off[0] + kBlob + EarlyFetch::kReadPast <= kBank && off[1] + kBlob <= off[0]);
    CHECK(e.room(kBank) == off[1]);   // the layer's own fetches stop where the copies begin
    // at most half the bank, and never a copy that does not fit
    CHECK(start(e, 3, {1, 2, 3, 4}, off, 4 * kBlob, kBlob) == 1);
    CHECK(start(e, 3, {1}, off, kBlob, kBlob) == 0 && e.room(kBank) == kBank && e.outstanding() == 0);
    CHECK(start(e, 3, {1}, off, EarlyFetch::kReadPast, 1) == 0);
}

void lookup_takes_or_discards() {
    uint64_t off[EarlyFetch::kMax] = {};
    const int routed[] = {5, 8, 2, 11};
    {   // right and landed: an expert the card holds
        EarlyFetch e;
        start(e, 1, {8}, off);
        e.enter(1);
        const auto t = e.take(routed, kK, always, always);
        CHECK(t.n == 1 && t.entry[0] == 1 && t.copy[0] == 0 && t.off[0] == off[0] && t.landed[0] && !t.busy);
        CHECK(e.counts().started == 1 && e.counts().used == 1 && e.counts().wrong == 0 && e.counts().waited == 0);
        CHECK(e.room(kBank) == off[0]);   // still in use by this layer
        CHECK(e.take(routed, kK, always, always).n == 0);   // and handed over once
        e.enter(2);
        CHECK(e.room(kBank) == kBank);
    }
    {   // right, still on its way: the card waits, and the layer teaches the bus share nothing
        EarlyFetch e;
        start(e, 1, {11}, off);
        e.enter(1);
        const auto t = e.take(routed, kK, always, never);
        CHECK(t.n == 1 && t.entry[0] == 3 && !t.landed[0] && t.busy && e.counts().waited == 1);
        CHECK(!learns_bus_share(true, t.busy));
    }
    {   // wrong: discarded, and while it still crosses the bus the layer teaches nothing either
        EarlyFetch e;
        start(e, 1, {9}, off);
        e.enter(1);
        const auto t = e.take(routed, kK, always, never);
        CHECK(t.n == 0 && t.busy && e.counts().wrong == 1 && e.counts().used == 0);
        CHECK(e.room(kBank) == off[0]);   // the layer's fetches do not write under it
    }
    {   // guessed early and promoted meanwhile: the slot serves it, the copy is discarded
        EarlyFetch e;
        start(e, 1, {8}, off);
        e.enter(1);
        const auto t = e.take(routed, kK, [](int i) { return i != 1; }, always);
        CHECK(t.n == 0 && e.counts().wrong == 1);
    }
    {   // two guesses, one right: each waits for its own copy alone
        EarlyFetch e;
        start(e, 1, {9, 2}, off);
        e.enter(1);
        const auto t = e.take(routed, kK, always, [](int c) { return c == 1; });
        CHECK(t.n == 1 && t.entry[0] == 2 && t.copy[0] == 1 && t.off[0] == off[1] && t.landed[0] && t.busy);
        CHECK(e.counts().used == 1 && e.counts().wrong == 1 && e.counts().waited == 0);
    }
    CHECK(learns_bus_share(true, false) && !learns_bus_share(false, false) && !learns_bus_share(false, true));
}

void ends_between_layers() {
    uint64_t off[EarlyFetch::kMax] = {};
    const int routed[] = {5, 8, 2, 11};
    {   // a window fails or is cancelled after layer 4 guessed layer 5: the next one starts at layer 0, and its layer 5 gets nothing
        EarlyFetch e;
        start(e, 5, {8}, off);
        e.enter(0);
        CHECK(e.outstanding() == 0 && e.counts().wrong == 1 && e.room(kBank) == kBank);
        CHECK(e.take(routed, kK, always, always).n == 0);
        e.enter(5);
        CHECK(e.take(routed, kK, always, always).n == 0 && e.counts().used == 0);
    }
    {   // the last layer guesses nothing: the next window's first lookup finds nothing
        EarlyFetch e;
        start(e, 7, {8}, off);
        e.enter(7);
        CHECK(e.take(routed, kK, always, always).n == 1);
        e.enter(0);
        const auto t = e.take(routed, kK, always, always);
        CHECK(t.n == 0 && !t.busy && e.room(kBank) == kBank);
    }
    {   // a prompt borrows the card mid flight and the scratch closes
        EarlyFetch e;
        start(e, 2, {8}, off);
        e.abandon();
        e.enter(2);
        CHECK(e.take(routed, kK, always, always).n == 0 && e.counts().wrong == 1 && e.room(kBank) == kBank);
    }
    {   // a layer whose fetch never came (its lookup failed) and the same layer of the next window
        EarlyFetch e;
        start(e, 0, {8}, off);
        start(e, 0, {5}, off);
        e.enter(0);
        const auto t = e.take(routed, kK, always, always);
        CHECK(t.n == 1 && t.entry[0] == 0 && e.counts().wrong == 1 && e.counts().used == 1);
    }
    {   // off: no copy is ever started, and nothing changes for a layer's own fetches
        EarlyFetch e;
        for (int l = 0; l < 8; ++l) {
            e.enter(l);
            const auto t = e.take(routed, kK, always, always);
            CHECK(t.n == 0 && !t.busy && e.room(kBank) == kBank && learns_bus_share(true, t.busy));
        }
        CHECK(e.counts().started == 0 && e.counts().used == 0 && e.counts().wrong == 0 && e.counts().late == 0);
    }
}

// The tier's two scratch banks, 256 bytes a cell, each holding the blob last written there. The bus runs its copies in order
// and as late as it can: only a wait for a copy, or luck, moves it on.
struct Scratch {
    static constexpr int kCells = (int) (kBank / 256), kBlobCells = (int) ((kBlob + 255) / 256);
    std::vector<int64_t> cell = std::vector<int64_t>((size_t) 2 * kCells, -1);
    struct Copy { int at; int64_t tag; int64_t seq; };
    std::deque<Copy> bus;
    int64_t queued = 0, done = 0;
    int64_t copy(int bank, uint64_t off, int64_t tag) {
        bus.push_back({bank * kCells + (int) (off / 256), tag, ++queued});
        return queued;
    }
    void run_to(int64_t seq) {
        for (; done < seq; bus.pop_front(), ++done)
            for (int c = 0; c < kBlobCells; ++c) cell[(size_t) (bus.front().at + c)] = bus.front().tag;
    }
    bool holds(int bank, uint64_t off, int64_t tag) const {
        for (int c = 0; c < kBlobCells; ++c)
            if (cell[(size_t) (bank * kCells + (int) (off / 256) + c)] != tag) return false;
        return true;
    }
};

void lagging_bus() {
    constexpr int kLayers = 6, kWindows = 4000;
    for (int guesses = 0; guesses <= EarlyFetch::kMax; ++guesses) {
        Lcg r{(uint64_t) (77 + guesses)};
        EarlyFetch e;
        Scratch s;
        int bank = 0;
        int64_t blobs = 0, seq[EarlyFetch::kMax] = {};
        const auto tag = [](int l, int x) { return (int64_t) l * kExperts + x; };
        for (int w = 0; w < kWindows; ++w) {
            const int stop = r.below(20) == 0 ? r.below(kLayers) : kLayers;   // a window that fails after layer `stop`
            for (int l = 0; l < kLayers && l <= stop; ++l) {
                int ids[kK];
                bool dev[kK];
                for (int i = 0; i < kK; ++i) {
                    ids[i] = (r.below(kExperts / kK)) * kK + i;
                    dev[i] = r.below(3) != 0;
                }
                e.enter(l);
                const auto t = e.take(ids, kK, [&](int i) { return !dev[i]; }, [&](int c) { return s.done >= seq[c]; });
                bool used = t.n > 0;
                struct Read { uint64_t off; int64_t tag, wait; };
                std::vector<Read> reads;
                for (int u = 0; u < t.n; ++u) {
                    CHECK(!dev[t.entry[u]]);
                    dev[t.entry[u]] = true;
                    reads.push_back({t.off[u], tag(l, ids[t.entry[u]]), t.landed[u] ? 0 : seq[t.copy[u]]});
                }
                uint64_t at = 0;
                for (int i = 0; i < kK; ++i) {   // the layer's own fetches fill the bank from its start
                    if (dev[i] || r.below(2) || at + Scratch::kBlobCells * 256 > e.room(kBank)) continue;
                    reads.push_back({at, tag(l, ids[i]), s.copy(bank, at, tag(l, ids[i]))});
                    at += Scratch::kBlobCells * 256;
                    used = true;
                }
                for (const Read& rd : reads) {   // the card computes once the copies it was told to wait for landed
                    s.run_to(rd.wait);
                    ++blobs;
                    CHECK(s.holds(bank, rd.off, rd.tag));
                }
                const int computed = bank;
                if (used) bank ^= 1;
                if (l + 1 < kLayers) {
                    int32_t guess[2 * kK], pick[EarlyFetch::kMax];
                    const int rows = 1 + r.below(2);
                    for (int i = 0; i < rows * kK; ++i) guess[i] = r.below(kExperts);
                    const int n = EarlyFetch::pick(guess, rows, kK, kExperts, guesses, [&](int) { return r.below(3) == 0; }, pick);
                    std::vector<uint64_t> bytes(EarlyFetch::kMax, kBlob);
                    uint64_t off[EarlyFetch::kMax];
                    const int m = n ? e.start(l + 1, kBank, pick, bytes.data(), n, off) : 0;
                    for (int i = 0; i < m; ++i) seq[i] = s.copy(bank, off[i], tag(l + 1, pick[i]));
                    if (r.below(4)) s.run_to(s.done + r.below((int) (s.queued - s.done) + 1));
                    if (used)   // the early copies left what this layer computes from alone
                        for (const Read& rd : reads) CHECK(s.holds(computed, rd.off, rd.tag));
                }
            }
            if (r.below(50) == 0) {   // a prompt takes the card: the scratch closes once the bus is idle
                s.run_to(s.queued);
                e.abandon();
                bank = 0;
            }
        }
        const EarlyFetch::Counts& c = e.counts();
        CHECK(c.started == c.used + c.wrong + e.outstanding());
        CHECK(guesses == 0 ? c.started == 0 : c.used > 100 && c.wrong > 100 && c.waited > 100 && c.waited <= c.used);
        std::printf("lagging bus, %d guesses a layer: %lld blobs read right; %lld copies, %lld used, %lld wrong, %lld waited for\n",
                    guesses, (long long) blobs, (long long) c.started, (long long) c.used, (long long) c.wrong, (long long) c.waited);
    }
}

}  // namespace

int main() {
    choice_of_guess();
    place_in_the_bank();
    lookup_takes_or_discards();
    ends_between_layers();
    lagging_bus();
    if (g_fail) return 1;
    std::printf("early_fetch_test: ok\n");
    return 0;
}
