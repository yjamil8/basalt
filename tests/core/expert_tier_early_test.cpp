// tests/core/expert_tier_early_test.cpp - ExpertTier::fetch_early on a synthetic pack: whatever the guess, every expert a
// lookup finds on the card holds the pack's bytes when the card reads it, through failed windows, loans mid flight and a
// frozen tier; with no guesses nothing is copied early. In half the windows the copy has landed by the next lookup, so slots
// are filled from it too. Once with experts of one size, once with three sizes in every layer.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 4, kExperts = 48, kSlots = 10, kDim = 512, kQ2K = 10, kQ4K = 12, kQ6K = 14, kK = 4, kMaxRows = 6;
constexpr int kRowChoices[] = {1, 2, kMaxRows};
constexpr int kMixedTypes[] = {kQ4K, kQ6K, kQ2K};

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
    int below(int n) { return (int) (next() % (uint32_t) n); }
};

struct Pack {
    std::string path;
    std::vector<uint8_t> data;
    std::vector<int> type;            // each expert's, the same in every layer
    std::vector<uint64_t> off, size;  // in its layer
    uint64_t layer = 0, blob = 0;     // a layer's bytes, the largest expert's
    bool mixed = false;
    int fd = -1;
    const uint8_t* at(int l, int e) const { return data.data() + (size_t) l * layer + off[(size_t) e]; }
};

// The rows of a window route to skewed experts, so slots hit, repeat and miss.
void route(Lcg& r, int rows, int32_t* ids) {
    for (int t = 0; t < rows; ++t)
        for (int k = 0; k < kK; ++k) {
            int e = 0;
            bool again = true;
            while (again) {
                e = std::min(r.below(kExperts), r.below(kExperts));
                again = std::find(ids + t * kK, ids + t * kK + k, e) != ids + t * kK + k;
            }
            ids[t * kK + k] = e;
        }
}

struct Result {
    core::EarlyFetch::Counts early;
    int64_t lookups = 0, seen = 0;
};

Result drive(const Pack& p, int early, bool frozen, int windows) {
    Result res;
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test-early";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = kK;
    spec.n_embd = spec.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) {
        core::ExpertTierSpec::Layer el;
        el.gu_type = el.d_type = kQ4K;
        el.offset = (uint64_t) l * p.layer;
        el.blob_bytes = p.blob;
        if (p.mixed) {
            el.expert_gu_type = el.expert_up_type = el.expert_d_type = p.type;
            el.expert_offset = p.off;
            el.expert_bytes = p.size;
        }
        spec.layers.push_back(el);
    }
    spec.path = p.path;
    spec.fd = p.fd;
    spec.range = core::FileRange(p.path, 0, p.data.size());
    spec.diag_tier_ram = kExperts;
    spec.diag_tier_vram = kSlots;
    spec.diag_tier_frozen = frozen;
    spec.fetch_scratch = 12;
    spec.early_fetch = early;
    spec.claims_per_row = 24;
    spec.admit_margin = 1;
    spec.victim_half_life = 256;
    core::ExpertTier::Reserve reserve;   // copies only: every expert keeps its RAM place
    size_t free_b = 0, total_b = 0;
    CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
    reserve.homes = total_b;
    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 64 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    uint8_t* back = nullptr;
    const size_t per_layer = (size_t) kMaxRows * kK;
    CHECK(cudaHostAlloc((void**) &back, kLayers * per_layer * p.blob, cudaHostAllocPortable) == cudaSuccess);
    cudaStream_t main = nullptr;
    CHECK(cudaStreamCreate(&main) == cudaSuccess);
    {
        auto tier_p = std::make_unique<core::ExpertTier>(spec);
        core::ExpertTier& tier = *tier_p;
        core::LoadPlan plan;
        std::string err;
        core::Loader loader;
        const bool ok = tier.open(reserve, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
        if (!ok) std::fprintf(stderr, "early %d: %s\n", early, err.c_str());
        CHECK(ok);
        Lcg r{4242};
        for (int w = 0; ok && w < windows && g_fail < 10; ++w) {
            const int rows = kRowChoices[r.below(3)];
            const int stop = r.below(16) == 0 ? r.below(kLayers) : kLayers;   // a window that fails after layer `stop`
            const bool loan = !frozen && r.below(24) == 0;
            const bool landed = r.below(2) == 0;   // the copy is on the card before the next lookup
            int32_t ids[kLayers][kMaxRows * kK];
            for (auto& l : ids) route(r, rows, l);
            struct Read { int layer, expert; const uint8_t* host; };
            std::vector<Read> reads;
            tier.begin_token(rows);
            for (int l = 0; l < kLayers && l <= stop; ++l) {
                int32_t uniq[kMaxRows * kK];
                int start[kMaxRows * kK + 1] = {}, n = 0;
                for (int i = 0; i < rows * kK; ++i)
                    if (std::find(uniq, uniq + n, ids[l][i]) == uniq + n) uniq[n++] = ids[l][i];
                for (int i = 0; i < n; ++i) start[i + 1] = start[i] + (int) std::count(ids[l], ids[l] + rows * kK, uniq[i]);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, uniq, n, lk, err));
                const int fetched = tier.fetch_rows(l, lk, start);
                int waits = 0;
                const auto read = [&](bool late) {
                    for (int i = 0; i < n; ++i) {
                        CHECK(lk.experts[i] == uniq[i]);   // where an expert runs may change, never which
                        if (!lk.dev[i] || lk.fetched[i] != late) continue;
                        uint8_t* to = back + ((size_t) l * per_layer + (size_t) i) * p.blob;
                        CHECK(cudaMemcpyAsync(to, lk.dev[i], p.size[(size_t) uniq[i]], cudaMemcpyDeviceToHost, main) == cudaSuccess);
                        reads.push_back({l, uniq[i], to});
                        waits += late;
                    }
                };
                read(false);
                if (fetched) {
                    CHECK(tier.await_fetch(main, err));
                    read(true);
                }
                CHECK(waits == fetched);
                tier.release_fetch(main);
                if (l + 1 < kLayers) {   // the next layer's own picks, most of the time
                    int32_t guess[kMaxRows * kK];
                    route(r, rows, guess);
                    if (r.below(10) < 7) std::copy(ids[l + 1], ids[l + 1] + rows * kK, guess);
                    const int started = tier.fetch_early(l + 1, guess, rows, kK);
                    CHECK(started <= early);
                    if (landed && started > 0) std::this_thread::sleep_for(std::chrono::microseconds(300));
                }
                if (loan && l == 1) {   // a prompt borrows the card while the copies are under way
                    CHECK(cudaStreamSynchronize(main) == cudaSuccess);
                    tier.settle();
                    tier.lend_all();
                    CHECK(tier.slots() == 0);
                    CHECK(tier.reclaim(err, /*restore_lent=*/true));
                }
                tier.promote(l, lk);
                tier.mark_gap(main);
                tier.pump(-1, 2 + rows);
            }
            tier.pump(-1, core::ExpertTier::kAllPieces);
            CHECK(cudaStreamSynchronize(main) == cudaSuccess);
            for (const Read& rd : reads) CHECK(std::memcmp(rd.host, p.at(rd.layer, rd.expert), p.size[(size_t) rd.expert]) == 0);
            res.seen += (int64_t) reads.size();
        }
        tier.settle();
        int resident = 0;
        for (int l = 0; ok && l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {   // the slots filled from the scratch included
                const core::ExpertTier::Source src = tier.locate(l, e);
                if (!src.dev) continue;
                CHECK(cudaMemcpy(back, src.dev, p.size[(size_t) e], cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back, p.at(l, e), p.size[(size_t) e]) == 0);
                if (frozen && !p.mixed) CHECK(e < kSlots);   // the start's placement holds
                ++resident;
            }
        CHECK(p.mixed ? resident > 0 : resident == kLayers * kSlots);   // mixed sizes: a slot count of the plan's own
        res.early = tier.early_counts();
        res.lookups = tier.lookups() + tier.offloaded();
    }
    cudaStreamDestroy(main);
    cudaFreeHost(back);
    cudaFreeHost(h_rows);
    return res;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_early_test: no GPU, skipped\n");
        return 77;
    }
    for (const bool mixed : {false, true}) {
        Pack p;
        p.mixed = mixed;
        for (int e = 0; e < kExperts; ++e) {
            p.type.push_back(mixed ? kMixedTypes[e % 3] : kQ4K);
            p.off.push_back(p.layer);
            p.size.push_back(kernels::native_expert_layout(p.type.back(), p.type.back(), kDim, kDim).bytes);
            p.layer += p.size.back();
            p.blob = std::max(p.blob, p.size.back());
        }
        p.path = std::string(BASALT_TEST_TMPDIR) + (mixed ? "/expert_tier_early_mixed.bin" : "/expert_tier_early.bin");
        p.data.resize((size_t) kLayers * p.layer);
        Lcg r{7};
        for (uint8_t& b : p.data) b = (uint8_t) r.next();
        {
            std::ofstream f(p.path, std::ios::binary | std::ios::trunc);
            f.write((const char*) p.data.data(), (std::streamsize) p.data.size());
        }
        p.fd = platform::open_fd_utf8(p.path);
        CHECK(p.fd >= 0);
        if (p.fd < 0) return 1;
        for (const bool frozen : {false, true})
            for (const int early : {0, 1, core::EarlyFetch::kMax}) {
                const Result a = drive(p, early, frozen, 1200);
                const core::EarlyFetch::Counts& c = a.early;
                std::printf("expert_tier_early_test: %d a layer%s%s: %lld blobs read back; %lld started, %lld used, %lld wrong, %lld waited for\n",
                            early, frozen ? ", frozen" : "", mixed ? ", three sizes" : "", (long long) a.seen, (long long) c.started,
                            (long long) c.used, (long long) c.wrong, (long long) c.waited);
                if (early == 0) CHECK(c.started == 0 && c.used == 0 && c.wrong == 0 && c.waited == 0 && c.late == 0);
                else CHECK(c.wrong > 0 && c.started >= c.used + c.wrong && c.waited > 0 && c.used > c.waited);   // on the bus, and landed
            }
    }
    if (g_fail) return 1;
    std::printf("expert_tier_early_test: ok\n");
    return 0;
}
