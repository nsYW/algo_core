#include "deqm_market.h"
#include "iwcoj_reljoin.h"
#include "msvc_umap_mirror.h"
#include "seqlock_ring.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                     \
        }                                                                     \
    } while (0)

static void TestDeqmMarketMath() {
    using namespace eng::algo::deqm_detail;

    CHECK(FloorDivPos(7, 3) == 2, "FloorDivPos(+7, 3)");
    CHECK(FloorDivPos(-7, 3) == -3, "FloorDivPos(-7, 3)");
    CHECK(FloorModPos(-7, 3) == 2, "FloorModPos(-7, 3)");

    const auto d1 = MulDivU64(1000000ULL, 250000ULL, 100000ULL);
    CHECK(d1.q == 2500000ULL && d1.r == 0ULL, "MulDivU64 exact scale");

    const auto d2 = MulDivU64((1ULL << 60), 100000ULL, 100000ULL);
    CHECK(d2.q == (1ULL << 60) && d2.r == 0ULL, "MulDivU64 128-bit intermediate");

    int64_t prod = 0;
    CHECK(CheckedMulI64(100000, 200000, prod) && prod == 20000000000LL, "CheckedMulI64 ok");
    CHECK(!CheckedMulI64(INT64_MAX / 2, 4, prod), "CheckedMulI64 overflow reject");
    CHECK(MulScaleFloorNonNeg(150000, 200000) == 300000, "MulScaleFloorNonNeg 1.5*2.0=3.0");
}

static void TestIwcojRelJoin() {
    using namespace eng::algo;

    const uint32_t sorted_arr[] = {2, 5, 11, 17, 29, 64, 100, 101, 500};
    CHECK(iwcoj_detail::GallopLowerBound(sorted_arr, 0, 9, 1) == 0, "Gallop < first");
    CHECK(iwcoj_detail::GallopLowerBound(sorted_arr, 0, 9, 17) == 3, "Gallop exact");
    CHECK(iwcoj_detail::GallopLowerBound(sorted_arr, 2, 9, 65) == 6, "Gallop mid");
    CHECK(iwcoj_detail::GallopLowerBound(sorted_arr, 0, 9, 999) == 9, "Gallop > last");

    IwcojAttrBitplanes bp;
    bp.Initialize(256u, 8u);
    CHECK(bp.Set(0u, 42u), "Set plane 0 entity 42");
    CHECK(!bp.Set(0u, 42u), "Duplicate Set returns false");
    CHECK(bp.Set(3u, 42u), "Set plane 3 entity 42");
    CHECK(bp.Set(0u, 199u), "Set plane 0 entity 199");
    CHECK(bp.Test(0u, 42u) && bp.Test(3u, 42u) && !bp.Test(1u, 42u), "Test planes");
    CHECK(bp.MatchesMask(42u, (1ULL << 0) | (1ULL << 3), (1ULL << 1)), "MatchesMask pos+neg hit");
    CHECK(!bp.MatchesMask(42u, (1ULL << 0) | (1ULL << 2), 0ULL), "MatchesMask missing pos");
    CHECK(!bp.MatchesMask(42u, (1ULL << 0), (1ULL << 3)), "MatchesMask hit forbidden neg");
    CHECK(bp.Clear(3u, 42u) && !bp.Test(3u, 42u), "Clear plane 3");
}

static void TestMsvcMirrorConcurrentReads() {
    std::unordered_map<std::string, void*> host_map;
    int v1 = 42, v2 = 99;
    host_map["key_alpha"] = &v1;
    host_map["key_beta"]  = &v2;

    eng::algo::MsvcStringMapMirror mirror;
    const std::string k_alpha = "key_alpha";
    const std::string k_beta  = "key_beta";
    const std::string k_miss  = "key_missing";

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> hits{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                void* out = nullptr;
                if (mirror.TryFind(&host_map, &k_alpha, out) && out == &v1) {
                    hits.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        });
    }

    for (uint32_t round = 0u; round < 16u; ++round) {
        const uint64_t before = hits.load(std::memory_order_relaxed);
        while (hits.load(std::memory_order_relaxed) == before) {
            std::this_thread::yield();
        }
        mirror.Reset(false);
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : readers) th.join();

    void* out = nullptr;
    CHECK(mirror.TryFind(&host_map, &k_alpha, out) && out == &v1, "MsvcStringMapMirror alpha lookup");
    CHECK(mirror.TryFind(&host_map, &k_beta, out) && out == &v2, "MsvcStringMapMirror beta lookup");
    CHECK(mirror.TryFind(&host_map, &k_miss, out) && out == nullptr, "MsvcStringMapMirror miss");
    CHECK(hits.load(std::memory_order_relaxed) > 0u, "MsvcStringMapMirror concurrent hits");
}

static void TestSeqlockSet2Way() {
    eng::algo::SeqlockSet2Way<uint64_t, uint64_t, 64u> cache;
    cache.Store(1u, 111ULL, 9001ULL);
    cache.Store(1u, 222ULL, 9002ULL);
    uint64_t out = 0u;
    CHECK(cache.TryLookupOnce(1u, 111ULL, out) && out == 9001ULL, "SeqlockSet2Way hit 1");
    CHECK(cache.TryLookupOnce(1u, 222ULL, out) && out == 9002ULL, "SeqlockSet2Way hit 2");
    CHECK(!cache.TryLookupOnce(2u, 111ULL, out), "SeqlockSet2Way epoch miss");
}

int main() {
    TestDeqmMarketMath();
    TestIwcojRelJoin();
    TestMsvcMirrorConcurrentReads();
    TestSeqlockSet2Way();
    if (g_failures > 0) {
        std::fprintf(stderr, "[FAILED] %d test failure(s)\n", g_failures);
        return 1;
    }
    std::printf("[ALL PASS] algo_core standalone unit tests green!\n");
    return 0;
}
