#include "var_simd_avx2.h"
#include "duplicate_key_index.h"
#include "flag_container_index.h"
#include "partitioned_memo.h"
#include "reachability_matrix.h"
#include "robin_hood_flat.h"
#include "script_var_fast.h"
#include "tls_verified_cache.h"
#include "alt_landmark_astar.h"
#include "csr_dijkstra.h"
#include "deqm_market.h"
#include "erlang2_hawkes_net.h"
#include "exact_fixed_math.h"
#include "flat_dary_heap.h"
#include "int_key_index.h"
#include "algo_bit_ops.h"
#include "fixed_point.h"
#include "grid_sdf_cache.h"
#include "hashed_str_index.h"
#include "hopf_graph_field.h"
#include "iwcoj_reljoin.h"
#include "msvc_umap_mirror.h"
#include "q16_transcendental.h"
#include "reroute_policy_bitset.h"
#include "seqlock_ring.h"
#include "sinkhorn_band_eot.h"
#include "spherical_niche_tracker.h"

#include <barrier>
#include <cmath>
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

static void TestInt32SearchBoundaries() {
    int32_t values[80]{};
    for (int n = 0; n <= 64; ++n) {
        for (int offset = 0; offset < 4; ++offset) {
            auto* data = values + offset;
            for (int pos = 0; pos <= n; ++pos) {
                std::fill_n(data, n + 8, 17);
                data[pos] = INT32_MIN;
                data[n] = INT32_MIN;
                CHECK(algo::SimdFindInt32_SSE2(data, n, INT32_MIN) == (pos < n ? pos : -1), "SSE2 first hit and tail");
                CHECK(algo::SimdAnyOf3Int32_SSE2(data, n, INT32_MAX, INT32_MIN, 0) == (pos < n), "SSE2 any-of-three tail");
            }
        }
    }
    CHECK(algo::SimdFindInt32_SSE2(values, INT32_MIN, 17) == -1 &&
          !algo::SimdAnyOf3Int32_SSE2(values, INT32_MIN, 17, 1, 2), "negative counts are empty");
}

static void TestFixedAddSubBoundaries() {
    constexpr int32_t inputs[] = {INT32_MIN, INT32_MIN + 1, -1000, -2, -1, 0, 1, 2, 1000, INT32_MAX - 1, INT32_MAX};
    for (int32_t a : inputs) {
        for (int32_t b : inputs) {
            const int64_t sum = static_cast<int64_t>(a) + b;
            const int64_t diff = static_cast<int64_t>(a) - b;
            const int64_t expected_add = (a == INT32_MIN && b == INT32_MIN) ? 0
                : std::clamp<int64_t>(sum, INT32_MIN, INT32_MAX);
            const int64_t expected_sub = (a == 0 && b == INT32_MIN) ? INT32_MIN
                : std::clamp<int64_t>(diff, INT32_MIN, INT32_MAX);
            CHECK(eng::fixed::FixedAdd(a, b) == expected_add, "FixedAdd agrees with Clausewitz boundary oracle");
            CHECK(eng::fixed::FixedSub(a, b) == expected_sub, "FixedSub agrees with Clausewitz boundary oracle");
        }
    }
}

static void TestGraphBoundaries() {
    using namespace algo_core;
    AltLandmarks<1> lm;
    const int32_t chain[] = {0, 1, 2, 2};
    AltDirectedEdge path[] = {{1, lm.kInf - 2}, {2, 1}};
    CHECK(lm.Build(3, 3, chain, path) == 1 && lm.ComputeLowerBound(1, 2) == 1,
          "ALT accepts a finite shortest distance one below the sentinel");
    path[0].weight++;
    CHECK(lm.Build(3, 3, chain, path) == 0 && !lm.valid && lm.ComputeLowerBound(1, 2) == 0,
          "ALT drops saturated landmarks instead of declaring a reachable pair disconnected");
    const int32_t fan[] = {0, 2, 3, 3};
    const AltDirectedEdge alternate[] = {{2, INT64_MAX}, {1, 3}, {2, 4}};
    CHECK(lm.Build(3, 3, fan, alternate) == 1 && lm.ComputeLowerBound(0, 2) == 7,
          "ALT keeps an exact finite alternative to a saturated edge");
    const int32_t malformed[] = {0, 2, 1};
    CHECK(lm.Build(2, 2, malformed, path) == 0 && !lm.valid, "ALT rejects an out-of-range row before reading it");
    path[0].weight = -1;
    CHECK(lm.Build(3, 3, chain, path) == 0, "ALT rejects negative weights");

    CsrDijkstraScratch s;
    s.EnsureCapacity(2);
    CHECK(!s.Reached(1), "CSR zero epoch has no reached vertices");
    uint32_t off[] = {0, 1, 1};
    CsrEdge64 edges[] = {{5, 1}, {3, 1}};
    const CsrGraph graph{off, edges, 2, 1};
    uint32_t epoch = 0;
    const auto run = [&] { return RunCsrDijkstraFrom(graph, 0, nullptr, 0, s, false, &epoch); };
    CHECK(graph.Valid() && run() && s.Reached(1) && s.Dist(1) == 5 && epoch != 0, "CSR valid single edge");
    off[1] = 2;
    CHECK(!graph.Valid() && !run() && !s.Reached(1) && epoch == 0, "CSR rejects an edge beyond num_edges");
    off[1] = 1;
    edges[0].w = -1;
    CHECK(!run() && !s.Reached(0) && epoch == 0, "CSR negative weight invalidates partial result");
    edges[0].w = 5;
    edges[0].to = 2;
    CHECK(!run() && !s.Reached(0), "CSR rejects an invalid destination");
    edges[0].to = 1;
    CHECK(run() && s.Reached(1) && s.Dist(1) == 5, "CSR scratch recovers after rejected queries");
}

static void TestSdfBoundaries() {
    using namespace algo_core;
    SdfCell2D cells[3]{};
    cells[0].dist_sq = INT32_MIN;
    cells[2].dist_sq = INT32_MAX;
    uint8_t out[3]{};
    QuantizeSdfCellsU8(cells, 3, 16.0f, out);
    CHECK(out[0] == 0 && out[1] == 127 && out[2] == 255, "SDF normal radius clamps both signs");
    for (float radius : {0x1p24f, (std::numeric_limits<float>::max)(), std::numeric_limits<float>::infinity()}) {
        QuantizeSdfCellsU8(cells, 3, radius, out);
        CHECK(out[0] == 127 && out[1] == 127 && out[2] == 127, "SDF large radius has a finite midpoint");
    }
    uint8_t small[] = {0, 3, 4, 8};
    BoxDownsampleU8InPlace(small, 2, 2, 2);
    CHECK(small[0] == 3, "ordinary box average still truncates");
    constexpr uint32_t side = 4105;
    std::vector<uint8_t> white(side * side, 255);
    BoxDownsampleU8InPlace(white.data(), side, side, side);
    CHECK(white.front() == 255, "large white box preserves intensity");
}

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
    struct Key {
        char bytes[16];
        uint64_t size, capacity = 15;
    };
    struct Node {
        Node* next;
        Node* prev;
        Key key;
        void* value;
    };
    struct Map {
        uint64_t reserved;
        Node* head;
        uint64_t size;
    };
    static_assert(offsetof(Node, key) == 0x10 && offsetof(Node, value) == 0x30);
    static_assert(offsetof(Map, head) == 8 && offsetof(Map, size) == 0x10);
    int v1 = 42, v2 = 99;
    const Key k_alpha{"key_alpha", 9};
    const Key k_beta{"key_beta", 8};
    const Key k_miss{"key_missing", 11};
    Node head{}, alpha{}, beta{};
    head.next = &alpha;
    head.prev = &beta;
    alpha = {&beta, &head, k_alpha, &v1};
    beta = {&head, &alpha, k_beta, &v2};
    Map host_map{0, &head, 2};

    eng::algo::MsvcStringMapMirror mirror;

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

    alpha.value = &v2;
    CHECK(mirror.TryFind(&host_map, &k_alpha, out) && out == &v2, "mirror reads a same-key replacement without Reset");
    alpha.value = nullptr;
    CHECK(mirror.TryFind(&host_map, &k_alpha, out) && out == nullptr, "mirror reads a live null value");
    Node replacement{&beta, &head, k_miss, &v1};
    head.next = &replacement;
    beta.prev = &replacement;
    CHECK(mirror.TryFindWithGeneration(&host_map, &k_alpha, out, 1) && !out, "generation invalidates removed key");
    CHECK(mirror.TryFindWithGeneration(&host_map, &k_miss, out, 1) && out == &v1, "generation finds replacement at unchanged size");
    mirror.Reset();
    head.next = &alpha;
    beta.prev = &alpha;
    alpha.value = &v2;
    CHECK(mirror.TryFind(&host_map, &k_alpha, out) && out == &v2, "Reset permits key replacement");

#if defined(_MSC_VER) && _ITERATOR_DEBUG_LEVEL == 0
    std::unordered_map<std::string, void*> native;
    const std::string heap_key(64, 'x');
    native[heap_key] = &v1;
    CHECK(mirror.TryFindWithGeneration(&native, &heap_key, out, 10) && out == &v1, "MSVC heap string");
    native[heap_key] = &v2;
    CHECK(mirror.TryFindWithGeneration(&native, &heap_key, out, 10) && out == &v2, "MSVC heap key unchanged, pointer updated");
    native.erase(heap_key);
    const std::string next_key(64, 'y');
    native[next_key] = &v1;
    CHECK(mirror.TryFindWithGeneration(&native, &next_key, out, 11) && out == &v1, "same-size MSVC erase and insert");
    mirror.Reset();
#endif
}

static void TestHashedStringIndexEpoch() {
    struct Key {
        char text[16]{};
        uint64_t len = 3, cap = 15;
        uint32_t hash = 0, padding = 0;
    };
    static_assert(sizeof(Key) == algo::TlsHashedStrIndex::kKeyStride);
    Key keys[20];
    for (int i = 0; i < 20; ++i) {
        std::snprintf(keys[i].text, sizeof(keys[i].text), "k%02d", i);
        keys[i].hash = static_cast<uint32_t>(i + 1);
    }
    algo::TlsHashedStrIndex index;
    const auto find = [&](uint64_t epoch) {
        return index.Find(reinterpret_cast<const uint8_t*>(keys), 20, keys[8].hash, 3, keys[8].text, epoch, 20);
    };
    CHECK(find(2) == 8, "initial unversioned lookup");
    const auto indexed = [&](int n, uint64_t generation) {
        return index.FindAppendOnly(reinterpret_cast<const uint8_t*>(keys), n, keys[8].hash, 3, keys[8].text, generation, 20);
    };
    CHECK(indexed(16, 2) == 8, "initial append-only lookup");
    keys[18] = keys[8];
    CHECK(indexed(20, 2) == 8, "append-only index preserves the first duplicate");
    keys[1] = keys[8];
    CHECK(find(2) == 1, "same epoch and unchanged samples do not hide an earlier duplicate");
    CHECK(indexed(20, 3) == 1, "odd epoch scans a changed prefix for its earliest match");
    CHECK(indexed(20, 4) == 1, "new stable epoch rebuilds after an earlier duplicate appears");
    const char query[] = "K08";
    for (int n = 0; n <= 20; ++n) {
        for (int first = 0; first <= n; ++first) {
            for (int i = 0; i < n; ++i) {
                keys[i].hash = 3;
                std::memcpy(keys[i].text, i >= first ? "k08\0x" : "k09\0x", 5);
            }
            const auto pos = index.Find(reinterpret_cast<const uint8_t*>(keys), n, 3, 3, query, 2, 20);
            CHECK(pos == (first == n ? -1 : first), "hash collisions, mutable prefixes, ASCII case and embedded NULs");
        }
    }

    char a[] = "abcdefghijklmnop-A";
    char b[] = "abcdefghijklmnop-B";
    Key heap[97]{};
    const auto set = [](Key& k, char* p) {
        std::memcpy(k.text, &p, sizeof(p));
        k.cap = 31;
        k.len = 18;
        k.hash = 37;
    };
    set(heap[96], b);
    const auto live = [&] {
        const auto* p = reinterpret_cast<const uint8_t*>(heap);
        const auto pos = index.Find(p, 97, 37, 18, b, 2, 97);
        const auto actual = index.FindLiveRecord(p, 97, reinterpret_cast<const uint8_t*>(&heap[96]));
        CHECK(actual == pos, "heap records and bare needles agree");
        return actual;
    };
    for (int i = 0; i < 96; ++i) {
        set(heap[i], a);
        CHECK(live() == 96, "same hash and length, different heap contents");
        a[17] = 'b';
        CHECK(live() == i, "an earlier heap key changed without relocating or changing its hash");
        a[17] = 'A';
        CHECK(live() == 96, "restoring heap bytes restores the later hit");
        heap[i] = Key{};
    }
    const auto check_pair = [&](Key& left, Key& right, char* x, char* y, int pos) {
        for (unsigned i = 0; i < 256; ++i) {
            for (unsigned j = 0; j < 256; ++j) {
                x[pos] = static_cast<char>(i);
                y[pos] = static_cast<char>(j);
                const bool same = index.AsciiStrCaseEqNul(x, y);
                const auto found = index.FindLiveRecord(reinterpret_cast<const uint8_t*>(&left), 1,
                                                        reinterpret_cast<const uint8_t*>(&right));
                if (found != (same ? 0 : -1)) return false;
            }
        }
        x[pos] = y[pos] = 'a';
        return true;
    };
    Key left{"aaaaaaaaaaaaaa",14}, right{"aaaaaaaaaaaaaa",14};
    CHECK(check_pair(left, right, left.text, right.text, 0), "inline record first-byte equality");
    CHECK(check_pair(left, right, left.text, right.text, 13), "inline record late-byte equality");
    set(left, a);
    set(right, b);
    a[17] = b[17] = 'a';
    for (int pos : {0, 7, 15, 16, 17})
        CHECK(check_pair(left, right, a, b, pos), "heap record equality across the SIMD boundary");
    a[6] = b[6] = 0;
    a[7] = 'x';
    b[7] = 'y';
    CHECK(index.FindLiveRecord(reinterpret_cast<const uint8_t*>(&left), 1,
                               reinterpret_cast<const uint8_t*>(&right)) == 0, "bytes after NUL do not count");

    Key needle{"b", 1, 15, 49, 0};
    for (int n = 0; n <= 97; ++n) {
        for (int at = 0; at <= n; ++at) {
            for (int i = 0; i < n; ++i) {
                heap[i].hash = (i == at || i == at + 1 || (i % 13) == 4) ? 49u : 0u;
                heap[i].cap = 15;
                std::memcpy(heap[i].text, i == at || i == at + 1 ? "B\0x" : "X\0b", 4);
            }
            const auto pos = index.Find(reinterpret_cast<const uint8_t*>(heap), n, 49, 1, "b", 2, 97);
            CHECK(pos == (at == n ? -1 : at), "mutable table, first match, collision and block boundaries");
            const auto actual = index.FindLiveRecord(reinterpret_cast<const uint8_t*>(heap), n,
                                                    reinterpret_cast<const uint8_t*>(&needle));
            CHECK(actual == pos, "record lookup respects embedded NULs and mixed case");
        }
    }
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

static void TestQ16TranscendentalAndPhilox() {
    using namespace eng::algo;

    const auto kat0 = philox::Next4x32(0ULL, 0u, 0u, 0u, 0u);
    CHECK(kat0[0] == 0x6627E8D5u && kat0[1] == 0xE169C58Du &&
          kat0[2] == 0xBC57AC4Cu && kat0[3] == 0x9B00DBD8u,
          "Philox4x32-10 zero KAT bit-exact");
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint32_t b = philox::NextBounded(12345ULL, 1u, 2u, i, 0u, 7u);
        CHECK(b < 7u, "Philox NextBounded in [0, bound)");
    }

    double max_sin_err = 0.0;
    for (uint32_t i = 0u; i < 4096u; ++i) {
        const uint16_t ph = static_cast<uint16_t>(i * 16u);
        const double approx = static_cast<double>(q16::Sin(ph)) / 65536.0;
        const double exact = std::sin(static_cast<double>(ph) * (6.2831853071795864769 / 65536.0));
        const double err = std::fabs(approx - exact);
        if (err > max_sin_err) max_sin_err = err;
    }
    CHECK(max_sin_err < 0.00001, "q16::Sin sub-LSB max error < 1e-5");
    CHECK(q16::Cos(0u) == q16::kOne && q16::Cos(16384u) == 0, "q16::Cos exact cardinal points");

    double max_tanh_err = 0.0;
    for (int32_t x = -393216; x <= 393216; x += 1024) {
        const double approx = static_cast<double>(q16::Tanh(x)) / 65536.0;
        const double exact = std::tanh(static_cast<double>(x) / 65536.0);
        const double err = std::fabs(approx - exact);
        if (err > max_tanh_err) max_tanh_err = err;
    }
    CHECK(max_tanh_err < 0.00001, "q16::Tanh sub-LSB max error < 1e-5");

    double max_expneg_err = 0.0;
    for (int32_t x = 0; x <= 786432; x += 256) {
        const double approx = static_cast<double>(q16::ExpNeg(x)) / 65536.0;
        const double exact = std::exp(-static_cast<double>(x) / 65536.0);
        const double err = std::fabs(approx - exact);
        if (err > max_expneg_err) max_expneg_err = err;
    }
    CHECK(max_expneg_err < 0.00001, "q16::ExpNeg sub-LSB max error < 1e-5");

    CHECK(q16::Ln(q16::kOne) == 0, "q16::Ln(1) == 0 exact");
    CHECK(q16::Log2(q16::kOne) == 0 && q16::Log2(q16::kOne * 8) == q16::kOne * 3 &&
          q16::Log2(q16::kOne * 16384) == q16::kOne * 14,
          "q16::Log2 exact on powers of 2");
    CHECK(q16::Log2U64(1ULL << 60) == 60 * q16::kOne, "q16::Log2U64(2^60) exact");
    const double lnu64_err = std::fabs(static_cast<double>(q16::LnU64(1ULL << 60)) / 65536.0 - std::log(static_cast<double>(1ULL << 60)));
    CHECK(lnu64_err < 0.00001, "q16::LnU64(2^60) sub-LSB error < 1e-5");
    const double exp4 = static_cast<double>(q16::ExpClamped(4 * q16::kOne, 6554, 100 * q16::kOne)) / 65536.0;
    CHECK(std::fabs(exp4 - std::exp(4.0)) < 0.001, "q16::ExpClamped(4.0, max=100) has no cliff jump");
    CHECK(std::abs(q16::Pow(q16::kOne * 2, q16::kOne * 2) - q16::kOne * 4) <= 2, "q16::Pow(2, 2) ~= 4");
    CHECK(q16::Pow(1, 0) == q16::kOne, "smallest positive Q16 base raised to zero");
    CHECK(q16::Pow(1, -q16::kOne) == 524288, "reciprocal of smallest positive Q16 saturates high");
    CHECK(q16::Pow(1, q16::kOne / 2, 0) == 256, "square root of 2^-16 is 2^-8");
    CHECK(q16::Pow(0, 0) == 6554 && q16::Pow(-1, 0) == 6554, "nonpositive Q16 bases keep their fallback");
    CHECK(q16::Pow(1, INT32_MIN) == 524288 && q16::Pow(1, INT32_MAX) == 6554,
          "smallest Q16 base saturates at both exponent extremes");
    CHECK(q16::Pow(q16::kOne, INT32_MIN) == q16::kOne, "unit base is stable at INT32_MIN");
    CHECK(q16::BandLogRatio((std::numeric_limits<int32_t>::max)(), 0, q16::kOne, 66) > 0,
          "q16::BandLogRatio int64 overflow-safe");

    double max_gumbel_tail_err = 0.0;
    for (uint64_t v = 1ULL; v < (1ULL << 27u); v += (v < 4096ULL ? 2ULL : ((v >> 7u) | 1ULL))) {
        const uint64_t num = (1ULL << 33u) - v;
        if ((num & 1ULL) == 0ULL) continue;
        const uint32_t r = static_cast<uint32_t>(num >> 1u);
        const double u = (static_cast<double>(r) + 0.5) / 4294967296.0;
        const double exact = -std::log(-std::log(u));
        const double approx = static_cast<double>(q16::Gumbel(r)) / 65536.0;
        const double err = std::fabs(approx - exact);
        if (err > max_gumbel_tail_err) max_gumbel_tail_err = err;
    }
    CHECK(max_gumbel_tail_err < 0.00002, "q16::Gumbel right tail sub-LSB max error < 2e-5");

    double sum = 0.0;
    double sum2 = 0.0;
    constexpr int kN = 10000;
    for (int i = 0; i < kN; ++i) {
        const uint32_t r = philox::NextU32(0x123456789ABCDEF0ULL, 1u, 704u, static_cast<uint32_t>(i), 0u);
        const double g = static_cast<double>(q16::Gumbel(r)) / 65536.0;
        sum += g;
        sum2 += g * g;
    }
    const double mean = sum / kN;
    const double var = (sum2 / kN) - mean * mean;
    const double stddev = std::sqrt(var);
    CHECK(std::fabs(mean - 0.5772) < 0.05, "q16::Gumbel mean ~= Euler-Mascheroni");
    CHECK(std::fabs(stddev - 1.2825) < 0.06, "q16::Gumbel std ~= pi/sqrt(6)");
}

static void TestBandConstrainedSinkhornEot() {
    using namespace eng::algo;

    {
        BandConstrainedSinkhornQ16 balanced(2u);
        constexpr uint32_t off[] = {0, 2}, col[] = {0, 1}, eligible[] = {1, 1};
        constexpr int32_t quota[] = {32768, 32768};
        BandConstrainedSinkhornQ16::Config cfg{};
        cfg.iterations = 128;
        int32_t unused[2]{}, unmodified[2] = {1, 2};
        balanced.SolveSparseQ16(SIZE_MAX, off, col, quota, unused, 0, 2, eligible, quota, quota, unmodified, cfg);
        CHECK(unmodified[0] == 1 && unmodified[1] == 2, "invalid row count is rejected without size overflow");
        for (const int32_t gap : {4 * q16::kOne, -4 * q16::kOne}) {
            const int32_t logits[] = {gap, 0};
            int32_t weight[2]{}, psi[2]{};
            balanced.Reset();
            balanced.SolveSparseQ16(1, off, col, logits, weight, 0, 2, eligible, quota, quota, psi, cfg);
            CHECK(std::abs(psi[0] - psi[1] - gap) <= 2, "equal quotas preserve the logit gap across gauge shifts");
            CHECK(std::abs(psi[0]) <= cfg.psi_max_q16 && std::abs(psi[1]) <= cfg.psi_max_q16,
                  "gauge shift respects both price limits");
        }
    }

    BandConstrainedSinkhornQ16 solver(8u);
    constexpr size_t kRows = 60u;
    constexpr size_t kCols = 4u;
    std::vector<uint32_t> row_off(kRows + 1u, 0u);
    std::vector<uint32_t> csr_col(kRows * kCols, 0u);
    std::vector<int32_t> csr_logit(kRows * kCols, 0);
    std::vector<int32_t> scratch(kRows * kCols, 0);
    std::vector<uint32_t> elig(kCols, static_cast<uint32_t>(kRows));
    for (size_t i = 0u; i < kRows; ++i) {
        row_off[i] = static_cast<uint32_t>(i * kCols);
        for (size_t k = 0u; k < kCols; ++k) {
            csr_col[i * kCols + k] = static_cast<uint32_t>(k);
            csr_logit[i * kCols + k] = (k == 0u) ? 117965 : 0;
        }
    }
    row_off[kRows] = static_cast<uint32_t>(kRows * kCols);

    std::array<int32_t, kCols> q_min = {{6554, 6554, 6554, 6554}};
    std::array<int32_t, kCols> q_max = {{22938, 22938, 22938, 22938}};
    std::array<int32_t, kCols> work_psi{};

    for (int round = 0; round < 6; ++round) {
        solver.SolveSparseQ16(kRows, row_off, csr_col, csr_logit, scratch, 0u, kCols, elig, q_min, q_max, work_psi);
    }
    CHECK(work_psi[0] > work_psi[1] + 25000, "Sinkhorn raises dual price on over-demanded action 0");

    std::vector<int32_t> zero_logit(kRows * kCols, 0);
    solver.SetDualPriceQ16(0u, 65536);
    solver.SetDualPriceQ16(1u, -21845);
    solver.SetDualPriceQ16(2u, -21845);
    solver.SetDualPriceQ16(3u, -21845);
    solver.SolveSparseQ16(kRows, row_off, csr_col, zero_logit, scratch, 0u, kCols, elig, q_min, q_max, work_psi);
    CHECK(std::abs(work_psi[0]) <= 16 && std::abs(work_psi[1]) <= 16,
          "Exact Dykstra clears stale warm-start hysteresis on interior optimum");

    std::array<int32_t, kCols> tight_max = {{6554, 6554, 6554, 6554}};
    solver.Reset();
    for (int round = 0; round < 6; ++round) {
        solver.SolveSparseQ16(kRows, row_off, csr_col, csr_logit, scratch, 0u, kCols, elig, q_min, tight_max, work_psi);
    }
    CHECK(work_psi[0] > work_psi[1] && work_psi[0] < 163840 && work_psi[1] > -163840,
          "Sinkhorn feasible-domain auto-relaxation stays bounded & monotonic");

    std::array<int32_t, kCols> mid_max = {{22938, 13107, 9830, 6554}};
    solver.Reset();
    solver.SolveSparseQ16(kRows, row_off, csr_col, csr_logit, scratch, 0u, kCols, elig, q_min, mid_max, work_psi);
    CHECK(work_psi[0] < 229376 && work_psi[3] > -229376, "Sinkhorn relaxes [0.75, 1.0) infeasible box");

    std::array<int32_t, kCols> zero_max = {{0, 0, 0, 0}};
    std::array<int32_t, kCols> zero_min = {{0, 0, 0, 0}};
    solver.Reset();
    solver.SolveSparseQ16(kRows, row_off, csr_col, csr_logit, scratch, 0u, kCols, elig, zero_min, zero_max, work_psi);
    CHECK(work_psi[0] > work_psi[1] && work_psi[0] < 229376, "Sinkhorn water-fill relaxes all-zero q_max safely");

    const std::array<uint64_t, 4> big_counts = {{0ULL, 1ULL << 50, 1ULL << 49, 1ULL << 49}};
    solver.UpdateDualPricesFromTelemetry(0u, big_counts, 1ULL << 51, 131, 2097, 66, 29491, 16384);
    CHECK(solver.DualPriceQ16(0u) >= -16384 && solver.DualPriceQ16(0u) <= 16384,
          "UpdateDualPricesFromTelemetry respects small psi_cap without UB");

    std::array<int32_t, 4> skills = {{301, 101, 101, 100}};
    std::array<int32_t, 4> comp{};
    BandConstrainedSinkhornQ16::ComputeZeroMeanComparativeAdvantageQ16(skills, comp, 200);
    CHECK(comp[0] > 0 && comp[1] < 0 && std::abs(comp[0] + comp[1] + comp[2] + comp[3]) <= 4,
          "Zero-mean comparative advantage has no mean-truncation drift");
}

static void TestErlang2HawkesNet() {
    using namespace eng::algo;

    {
        for (int mix : {0, 1, 32768, 65535, 65536}) {
            Erlang2HawkesNet<3> opt, ref;
            const HawkesExcitationRule rules[] = {{0, 2, 32767, mix}, {1, 2, 12345, mix}};
            opt.SetMotifParams(2, 49152, 0);
            ref.SetMotifParams(2, 49152, mix);
            CHECK(opt.TrySetRulesWithDestinationMix(rules), "matching per-destination delays accepted");
            ref.SetRules(rules);
            opt.TriggerEvent(1, 0, 0, 7);
            ref.TriggerEvent(1, 0, 0, 7);
            int64_t u = 32767, v = 0;
            for (int t = 0; t < 24; ++t) {
                if (t == 3) {
                    u += 12345;
                    opt.TriggerEvent(1, 1, t, 9);
                    ref.TriggerEvent(1, 1, t, 9);
                }
                int32_t mult = 0, ref_mult = 0;
                uint32_t anchor = 0, ref_anchor = 0;
                const auto expected = ((65536 - mix) * u + mix * v) >> 16;
                CHECK(opt.EvaluateDriveQ16(1, 2, mult, anchor) == expected, "exact destination mix impulse trace");
                CHECK(ref.EvaluateDriveQ16(1, 2, ref_mult, ref_anchor) == expected &&
                      mult == ref_mult && anchor == ref_anchor, "explicit delay import matches manual readout");
                opt.AdvanceStep(t + 1);
                ref.AdvanceStep(t + 1);
                v = (3 * v + u) >> 2;
                u = (3 * u) >> 2;
            }
        }
        Erlang2HawkesNet<3> model;
        const HawkesExcitationRule good[] = {{0, 1, 32768, 0}, {0, 2, 32768, 65536}};
        const HawkesExcitationRule conflict[] = {{0, 1, 1000, 65536}, {2, 1, 5000, 0}};
        const HawkesExcitationRule invalid[] = {{0, 1, 8000, -1}, {0, 1, 8000, 65537},
                                                {0, 3, 8000, 0}, {3, 1, 8000, 0}};
        CHECK(model.TrySetRulesWithDestinationMix(good), "independent destination delays accepted");
        CHECK(!model.TrySetRulesWithDestinationMix(conflict), "conflicting incoming delays rejected");
        for (const auto& bad : invalid) {
            CHECK(!model.TrySetRulesWithDestinationMix({&bad, 1}), "invalid rule rejected");
        }
        model.TriggerEvent(1, 0, 0);
        int32_t refractory = 0;
        uint32_t anchor = 0;
        CHECK(model.EvaluateDriveQ16(1, 1, refractory, anchor) == 32768 &&
              model.EvaluateDriveQ16(1, 2, refractory, anchor) == 0, "rejected updates preserve rules and both mixes");
        model.SetRules(conflict);
        CHECK(model.EvaluateDriveQ16(1, 1, refractory, anchor) == 32768, "legacy SetRules leaves motif readout unchanged");
    }

    {
        Erlang2HawkesNet<1> impulse;
        constexpr HawkesExcitationRule rule[] = {{0, 0, 32768, 32768}};
        impulse.SetRules(rule);
        impulse.TriggerEvent(1, 0, 0);
        int32_t refractory = 0;
        uint32_t anchor = 0;
        impulse.SetMotifParams(0, 32768, 0);
        CHECK(impulse.EvaluateDriveQ16(1, 0, refractory, anchor) == 32768, "immediate motif uses the input impulse");
        impulse.SetMotifParams(0, 32768, 65536);
        CHECK(impulse.EvaluateDriveQ16(1, 0, refractory, anchor) == 0, "delayed motif starts with no output");
        impulse.AdvanceStep(1);
        CHECK(impulse.EvaluateDriveQ16(1, 0, refractory, anchor) == 16384, "delayed motif responds after a step");
    }

    Erlang2HawkesNet<4> net;
    net.SetMotifParams(0u, 49152, 65536);
    net.SetMotifParams(1u, 45875, 49152);
    net.SetMotifParams(2u, 39322, 32768);
    net.SetMotifParams(3u, 45875, 49152);

    const std::array<HawkesExcitationRule, 4> subcrit_rules = {{
        {0u, 1u, 26214, 49152},
        {1u, 2u, 22938, 32768},
        {2u, 0u, 19661, 49152},
        {0u, 3u, 16384, 32768}
    }};
    net.SetRules(subcrit_rules);
    const auto b3 = net.ComputeSpectralRadiusBoundsQ16();
    CHECK(b3.lower_q16 <= 22781 && b3.upper_q16 >= 22780 && (b3.upper_q16 - b3.lower_q16) <= 4,
          "Certified Collatz-Wielandt brackets 3-cycle rho tightly");
    CHECK(net.ComputeSpectralRadiusQ16() < q16::kOne, "Subcritical Hawkes spectral radius rho(A) < 1");

    Erlang2HawkesNet<2> cyc2;
    const std::array<HawkesExcitationRule, 2> super_rules = {{
        {0u, 1u, 13107, 65536},
        {1u, 0u, 393216, 65536}
    }};
    cyc2.SetRules(super_rules);
    const auto b2 = cyc2.ComputeSpectralRadiusBoundsQ16(48);
    CHECK(b2.lower_q16 <= 71792 && b2.upper_q16 >= 71790 && b2.upper_q16 > q16::kOne,
          "Asymmetric 2-cycle spectral radius detects supercriticality (no even-iter false subcritical)");

    Erlang2HawkesNet<3> dag;
    const std::array<HawkesExcitationRule, 2> dag_rules = {{
        {0u, 1u, 131072, 65536},
        {1u, 2u, 131072, 65536}
    }};
    dag.SetRules(dag_rules);
    CHECK(dag.ComputeSpectralRadiusQ16() == 0, "Nilpotent DAG spectral radius == 0 exact");

    net.InjectImpulse(1001u, 0u, q16::kOne, 0, 2002u, false);
    int32_t peak_val = 0;
    int peak_lag = 0;
    int32_t lag0_val = 0;
    for (int step = 0; step <= 70; ++step) {
        int32_t ref_m = 0;
        uint32_t anc = 0u;
        const int32_t d = net.EvaluateDriveQ16(1001u, 0u, ref_m, anc);
        if (step == 0) lag0_val = d;
        if (d > peak_val) {
            peak_val = d;
            peak_lag = step;
        }
        net.AdvanceStep(step + 1);
    }
    int32_t final_ref = 0;
    uint32_t final_anc = 0u;
    const int32_t final_d = net.EvaluateDriveQ16(1001u, 0u, final_ref, final_anc);
    CHECK(lag0_val == 0 && peak_lag >= 2 && peak_lag <= 6 && peak_val > 12000,
          "Erlang-2 readout peaks at delayed lag 2..6");
    CHECK(final_d == 0 && net.ActiveEntityCount() == 0u,
          "Strict floor dissipation drains Erlang-2 state to exact 0 and evicts idle entity");

    net.InjectImpulse(1005u, 0u, 65536, 1, 9001u, false);
    const uint64_t imp_before = net.TotalImpulsesInjected();
    net.AdvanceStep(2);
    const int32_t quenched = net.QuenchAndReroute(1005u, 0u, 13107, 3u, 39322, 2, 9002u);
    CHECK(net.TotalImpulsesInjected() == imp_before, "QuenchAndReroute preserves impulse counter");
    int32_t r3 = 0;
    uint32_t a3 = 0u;
    net.AdvanceStep(3);
    const int32_t d3 = net.EvaluateDriveQ16(1005u, 3u, r3, a3);
    CHECK(quenched > 30000 && d3 > 5000 && a3 == 9002u, "QuenchAndReroute transfers energy & rebinds anchor");

    Erlang2HawkesNet<4> churn_net;
    for (uint32_t eid = 1u; eid <= 300u; ++eid) {
        churn_net.InjectImpulse(eid, 0u, 4096, 1, 0u, false);
    }
    for (int step = 2; step <= 60; ++step) {
        churn_net.AdvanceStep(step, 4);
    }
    CHECK(churn_net.ActiveEntityCount() == 0u, "FlatU32SlotMap backward-shift evicts all 300 churn entities cleanly");
}

static void TestSphericalNicheTracker() {
    using namespace eng::algo;

    constexpr size_t kDim = 8u;
    constexpr size_t kActions = 8u;
    constexpr size_t kEntities = 64u;
    SphericalNicheTracker<kDim> tracker(kActions);
    for (size_t a = 0u; a < kActions; ++a) {
        std::array<int32_t, kDim> basis{};
        basis[a] = 1000;
        tracker.SetActionLoading(a, basis);
    }

    std::vector<uint32_t> counts(kEntities * kActions, 0u);
    for (int step = 1; step <= 32; ++step) {
        for (size_t e = 0u; e < kEntities; ++e) {
            const uint32_t eid = static_cast<uint32_t>(5000u + e);
            std::array<int32_t, kDim> niche{};
            tracker.ComputeEffectiveNicheQ14(998877ULL, eid, niche);
            size_t best_a = 0u;
            int32_t best_s = (std::numeric_limits<int32_t>::min)();
            for (size_t a = 0u; a < kActions; ++a) {
                const int32_t align = q16::Mul(131072, tracker.ComputeAlignmentQ16(niche, a));
                const int32_t sat = tracker.ComputeSatiationPenaltyQ16(eid, a, step);
                const uint32_t r = philox::NextU32(998877ULL, static_cast<uint32_t>(step), 8801u, eid, static_cast<uint32_t>(a));
                const int32_t s = align - sat + q16::Gumbel(r);
                if (s > best_s) {
                    best_s = s;
                    best_a = a;
                }
            }
            tracker.RecordExecution(eid, best_a, true, step);
            ++counts[e * kActions + best_a];
        }
        tracker.DecayStep();
    }

    const int32_t mi_bits_q16 = SphericalNicheTracker<kDim>::ComputeMillerMadowMutualInfoBitsQ16(kEntities, kActions, counts);
    CHECK(mi_bits_q16 > 12000, "Identical entities differentiate on S^7 (I_MM > 0.18 bits)");

    SphericalNicheTracker<4> t_succ(2), t_att(2), t_fresh(2);
    const std::array<int32_t, 4> neg_load = {{-16384, 0, 0, 0}};
    t_succ.SetActionLoading(0u, neg_load);
    t_att.SetActionLoading(0u, neg_load);
    t_fresh.SetActionLoading(0u, neg_load);
    t_succ.RecordExecution(77u, 0u, true, 1);
    t_att.RecordExecution(77u, 0u, false, 1);
    std::array<int32_t, 4> n_succ{}, n_att{}, n_fresh{};
    t_succ.ComputeEffectiveNicheQ14(1234ULL, 77u, n_succ);
    t_att.ComputeEffectiveNicheQ14(1234ULL, 77u, n_att);
    t_fresh.ComputeEffectiveNicheQ14(1234ULL, 77u, n_fresh);
    CHECK(t_succ.ComputeAlignmentQ16(n_succ, 0u) > t_att.ComputeAlignmentQ16(n_att, 0u) + 500,
          "Unit-ball projection preserves step-1 success vs attempt learning-rate separation");

    for (int s = 2; s <= 250; ++s) {
        t_succ.DecayStep(s, -1);
    }
    std::array<int32_t, 4> n_decayed{};
    t_succ.ComputeEffectiveNicheQ14(1234ULL, 77u, n_decayed);
    CHECK(n_decayed == n_fresh, "Negative trace decays to exact 0 (zero -16 sticky floor, zero double-norm drift)");
    t_succ.DecayStep(260, 10);
    CHECK(t_succ.ActiveEntityCount() == 0u, "Idle entity with zero trace & expired ring is evicted cleanly");

    std::vector<uint32_t> wide_counts(2u * 300u, 0u);
    wide_counts[0u] = 100u;
    wide_counts[300u + 1u] = 100u;
    const int32_t wide_mi = SphericalNicheTracker<kDim>::ComputeMillerMadowMutualInfoBitsQ16(2u, 300u, wide_counts);
    CHECK(wide_mi > 60000 && wide_mi <= q16::kOne, "Zero-alloc Miller-Madow MI handles >256 actions");

    std::array<int32_t, kDim> anchor_a{};
    anchor_a[0] = SphericalNicheTracker<kDim>::kOneQ14;
    std::array<int32_t, kDim> anchor_b{};
    anchor_b[4] = SphericalNicheTracker<kDim>::kOneQ14;
    CHECK(!tracker.ObserveIdentityAndApplyPlasticity(5000u, 100u, anchor_a, 33), "First stamp sets signature");
    CHECK(!tracker.ObserveIdentityAndApplyPlasticity(5000u, 100u, anchor_a, 34), "Unchanged signature is no-op");
    CHECK(tracker.ObserveIdentityAndApplyPlasticity(5000u, 200u, anchor_b, 35), "Role change triggers 40/60 plasticity");
}

static void TestHopfGraphFieldQ16() {
    using namespace eng::algo;

    constexpr size_t kNodes = 12u;
    std::vector<std::vector<uint32_t>> adj_list(kNodes);
    auto add_edge = [&](uint32_t u, uint32_t v) {
        adj_list[u].push_back(v);
        adj_list[v].push_back(u);
    };
    for (uint32_t c = 0u; c < 3u; ++c) {
        const uint32_t b = c * 4u;
        add_edge(b, b + 1u); add_edge(b + 1u, b + 2u); add_edge(b + 2u, b + 3u); add_edge(b + 3u, b);
    }
    add_edge(3u, 4u);
    add_edge(7u, 8u);

    std::vector<uint32_t> row_off(kNodes + 1u, 0u);
    std::vector<uint32_t> flat_adj;
    for (size_t i = 0u; i < kNodes; ++i) {
        row_off[i] = static_cast<uint32_t>(flat_adj.size());
        flat_adj.insert(flat_adj.end(), adj_list[i].begin(), adj_list[i].end());
    }
    row_off[kNodes] = static_cast<uint32_t>(flat_adj.size());

    std::vector<int32_t> corridors(kNodes, -1);
    corridors[0] = 11;
    corridors[11] = 0;

    HopfGraphFieldQ16 field;
    field.Initialize(kNodes, row_off, flat_adj, 202612ULL, corridors);

    int32_t min_u = q16::kOne, max_u = 0;
    int32_t min_v = q16::kOne, max_v = 0;
    double r2_acc = 0.0;
    int r2_cnt = 0;
    const HopfGraphFieldQ16::MacroParams def_p{};
    for (int step = 0; step < 120; ++step) {
        field.Step(def_p);
        if (step >= 40) {
            min_u = (std::min)(min_u, field.MacroUQ16());
            max_u = (std::max)(max_u, field.MacroUQ16());
            min_v = (std::min)(min_v, field.MacroVQ16());
            max_v = (std::max)(max_v, field.MacroVQ16());
            const double du = static_cast<double>(field.MacroUQ16() - def_p.u_eq_q16) / 65536.0;
            const double dv = static_cast<double>(field.MacroVQ16() - def_p.v_eq_q16) / 65536.0;
            r2_acc += du * du + dv * dv;
            ++r2_cnt;
        }
    }
    const int32_t span_u = max_u - min_u;
    const int32_t span_v = max_v - min_v;
    const double mean_r2 = r2_acc / static_cast<double>(r2_cnt);
    CHECK(span_u >= 5243 && span_v >= 4588, "Supercritical Hopf sustains endogenous limit cycle with zero tide");
    CHECK(min_u > 7864 && max_u < 57672, "Endogenous oscillation stays strictly bounded away from rails");
    CHECK(std::fabs(mean_r2 - 0.012897) < 0.0005, "Strang-Bernoulli integrator matches true Hopf r^2 without Euler drift");

    HopfGraphFieldQ16 sub_field;
    HopfGraphFieldQ16::MacroParams sub_p{};
    sub_p.target_r2_q16 = 0;
    sub_field.Initialize(0u, {}, {}, 1ULL, {}, sub_p);
    for (int s = 0; s < 120; ++s) sub_field.Step(sub_p);
    const double sub_du = static_cast<double>(sub_field.MacroUQ16() - sub_p.u_eq_q16) / 65536.0;
    const double sub_dv = static_cast<double>(sub_field.MacroVQ16() - sub_p.v_eq_q16) / 65536.0;
    CHECK(std::sqrt(sub_du * sub_du + sub_dv * sub_dv) < 0.02, "target_r2==0 decays cleanly without spurious limit cycle");

    HopfGraphFieldQ16 fast_field;
    HopfGraphFieldQ16::MacroParams fast_p{};
    fast_p.omega_rot_q16 = 357469;
    fast_field.Initialize(0u, {}, {}, 1ULL, {}, fast_p);
    for (int s = 0; s < 80; ++s) fast_field.Step(fast_p);
    CHECK(fast_field.MacroUQ16() > fast_p.min_state_q16 + 4000 && fast_field.MacroUQ16() < fast_p.max_state_q16 - 4000,
          "Strang-Bernoulli stays unconditionally stable at omega*dt=3.0");

    const std::array<uint64_t, 8> unif = {{100, 100, 100, 100, 100, 100, 100, 100}};
    CHECK(HopfGraphFieldQ16::ComputeShannonEntropyBitsQ16(unif) == 196608,
          "Shannon entropy of uniform 8-channel distribution == exact 3.0 bits");
    const std::array<uint64_t, 4> huge = {{1ULL << 50, 1ULL << 50, 1ULL << 50, 1ULL << 50}};
    CHECK(HopfGraphFieldQ16::ComputeShannonEntropyBitsQ16(huge) == 131072,
          "Shannon entropy 128-bit safe for counts >= 2^50 (exact 2.0 bits)");
}

static void TestReroutePolicyBitsetAndFlatMask() {
    using namespace eng::algo;

    static_assert(sizeof(PolicyBitset<640>) == 80u, "PolicyBitset<640> must be exactly 80 bytes");
    PolicyBitset<640> mask;
    mask.SetDisabled(7u, true);
    mask.SetDisabled(517u, true);
    CHECK(mask.IsDisabled(7u) && mask.IsDisabled(517u) && mask.IsEnabled(8u), "PolicyBitset get/set");
    CHECK(mask.CountDisabled(518u) == 2u, "PolicyBitset CountDisabled");
    CHECK(mask.ComputeFnv64() != PolicyBitset<640>{}.ComputeFnv64(), "PolicyBitset hash sensitive");
    PolicyBitset<640> mask2 = mask;
    mask2.SetDisabled(639u, true);
    CHECK((static_cast<uint32_t>(mask.ComputeFnv64()) != static_cast<uint32_t>(mask2.ComputeFnv64())) &&
          (static_cast<uint32_t>(mask.ComputeHash64()) != static_cast<uint32_t>(mask2.ComputeHash64())),
          "PolicyBitset bit-639 flip avalanches into low 32 bits");

    constexpr size_t kCh = 4u;
    const std::array<int64_t, kCh> total = {{1000 * q16::kOne, 1000 * q16::kOne, 1000 * q16::kOne, 1000 * q16::kOne}};
    const std::array<int64_t, kCh> active = {{0, 1000 * q16::kOne, 1000 * q16::kOne, 500 * q16::kOne}};
    const std::array<std::array<int32_t, kCh>, kCh> subst = {{
        {{    0, 32768, 32768,     0}},
        {{32768,     0, 32768,     0}},
        {{32768, 32768,     0,     0}},
        {{    0, 32768, 32768,     0}}
    }};
    const auto res = ConservedRerouteCompensatorQ16<kCh>::Compute(total, active, subst);
    CHECK(!res.all_blocked, "Partial disable is not full lockdown");
    CHECK(res.gain_q16[1] > q16::kOne && res.gain_q16[1] <= 196608, "Rerouted substitute channel boosted in [1.0, 3.0]");
    CHECK(res.conserved_flux_ratio_q16 >= 52429, "Theorem-2 conserves >= 80% flux");

    const std::array<int64_t, 3> wf_tot = {{3000LL * q16::kOne, 1000LL * q16::kOne, 1000LL * q16::kOne}};
    const std::array<int64_t, 3> wf_act = {{0LL, 1000LL * q16::kOne, 1000LL * q16::kOne}};
    const std::array<std::array<int32_t, 3>, 3> wf_sub = {{
        {{0, 58982, 6554}},
        {{0, 0, 65536}},
        {{0, 65536, 0}}
    }};
    const auto wf_res = ConservedRerouteCompensatorQ16<3>::Compute(wf_tot, wf_act, wf_sub);
    CHECK(wf_res.conserved_flux_ratio_q16 >= 65500, "Water-filling cascades saturated overflow to achieve ~100% conservation");

    const std::array<int64_t, 3> dead_tot = {{1LL << 50, 1LL << 50, 0LL}};
    const std::array<int64_t, 3> dead_act = {{0LL, 1LL << 50, 1LL << 49}};
    const std::array<std::array<int32_t, 3>, 3> dead_sub = {{
        {{32768, 32768, 32768}},
        {{32768, 32768, 32768}},
        {{32768, 32768, 32768}}
    }};
    const auto dead_res = ConservedRerouteCompensatorQ16<3>::Compute(dead_tot, dead_act, dead_sub);
    CHECK(dead_res.gain_q16[1] == 131072 && dead_res.conserved_flux_ratio_q16 == q16::kOne,
          "Reroute ignores dead channels, diagonal self-loops, and handles 2^50 flux without overflow");

    const std::array<int64_t, kCh> zero_active = {{0, 0, 0, 0}};
    const auto lock_res = ConservedRerouteCompensatorQ16<kCh>::Compute(total, zero_active, subst);
    CHECK(lock_res.all_blocked && lock_res.gain_q16[0] == q16::kOne, "100% lockdown is safe and bounded");

    FlatWaitFreeMaskIndex<6> idx(128u);
    idx.SetBit(42u, 319u);
    CHECK(idx.TestBit(42u, 319u) && idx.HasAnyBit(42u) && !idx.HasAnyBit(43u), "FlatWaitFreeMaskIndex basic ops");
    std::array<uint64_t, 6> qmask{};
    qmask[319u >> 6] = 1ULL << (319u & 63u);
    CHECK(idx.IntersectsMask(42u, qmask) && !idx.IntersectsMask(43u, qmask), "FlatWaitFreeMaskIndex IntersectsMask");
    idx.ClearBit(42u, 319u);
    CHECK(!idx.HasAnyBit(42u), "FlatWaitFreeMaskIndex ClearBit");

    FlatWaitFreeMaskIndex<1> race_idx(1u);
    int lost_rounds = 0;
    for (int round = 0; round < 100; ++round) {
        race_idx.ClearAll();
        std::atomic<int> ready{0};
        std::thread tA([&]() {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (ready.load(std::memory_order_acquire) < 2) {}
            for (int rep = 0; rep < 100; ++rep) {
                for (size_t b = 0u; b < 32u; ++b) race_idx.SetBit(0u, b);
            }
        });
        std::thread tB([&]() {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (ready.load(std::memory_order_acquire) < 2) {}
            for (int rep = 0; rep < 100; ++rep) {
                for (size_t b = 32u; b < 64u; ++b) race_idx.SetBit(0u, b);
                for (size_t b = 32u; b < 64u; ++b) race_idx.ClearBit(0u, b);
            }
            for (size_t b = 32u; b < 64u; ++b) race_idx.SetBit(0u, b);
        });
        tA.join();
        tB.join();
        for (size_t b = 0u; b < 64u; ++b) {
            if (!race_idx.TestBit(0u, b)) {
                ++lost_rounds;
                break;
            }
        }
    }
    CHECK(lost_rounds == 0, "FlatWaitFreeMaskIndex concurrent bit RMW has zero lost updates");

    constexpr int kRounds = 2000;
    std::barrier<> phase(3);
    const auto writer = [&](size_t first) {
        for (int round = 0; round < kRounds; ++round) {
            phase.arrive_and_wait();
            for (size_t b = first; b < first + 32u; ++b) race_idx.SetBitRelaxed(0, b);
            phase.arrive_and_wait();
            phase.arrive_and_wait();
            for (size_t b = first; b < first + 32u; ++b) race_idx.ClearBitRelaxed(0, b);
            phase.arrive_and_wait();
        }
    };
    std::thread low(writer, 0u), high(writer, 32u);
    int lost_sets = 0, lost_clears = 0;
    for (int round = 0; round < kRounds; ++round) {
        race_idx.ClearAll();
        phase.arrive_and_wait();
        phase.arrive_and_wait();
        for (size_t b = 0; b < 64u; ++b) {
            if (!race_idx.TestBit(0, b)) ++lost_sets;
        }
        phase.arrive_and_wait();
        phase.arrive_and_wait();
        if (race_idx.HasAnyBit(0)) ++lost_clears;
    }
    low.join();
    high.join();
    CHECK(lost_sets == 0 && lost_clears == 0, "relaxed bit updates on the same word preserve disjoint writes");
}

static void TestU16Tails() {
    using namespace algo::bitset_simd;
    if (!HasVarSimdAvx2()) return;
    uint16_t values[280]{};
    for (int n = 0; n <= 257; ++n) {
        for (int offset = 0; offset < 16; ++offset) {
            auto* data = values + offset;
            std::fill_n(data, n, uint16_t{23});
            data[n] = UINT16_MAX;
            CHECK(!ScanU16ArrayAvx2(data, data+n, UINT16_MAX), "outside sentinel");
            CHECK(!ScanU16ArrayAvx2(data, data+n, 0), "zero ID is absent");
            for (int pos = 0; pos < n; ++pos) {
                data[pos] = UINT16_MAX;
                CHECK(ScanU16ArrayAvx2(data, data+n, UINT16_MAX), "u16 membership");
                data[pos] = 23;
            }
        }
    }
}

static void TestFlagScansAndKeys() {
    using namespace algo::bitset_simd;
    uint16_t values[74]{};
    for (int n = 0; n <= 68; ++n) {
        auto* first = values + 1;
        std::fill_n(first, n, uint16_t{23});
        first[n] = 0;
        CHECK(!SimdScanU16Array(first, first+n, 0), "u16 dispatch excludes sentinel and padding");
        for (int p = 0; p < n; ++p) {
            first[p] = 0;
            CHECK(SimdScanU16Array(first, first+n, 0), "u16 dispatch accepts zero at each lane");
            first[p] = 23;
        }
    }
    uintptr_t keys[]{0, 0x100000002ULL, 0x200000001ULL, 7, 9, 11};
    CHECK(!SimdScanU64Flat(keys+1, 4, 0x100000001ULL), "u64 halves must match in one lane");
    CHECK(SimdScanU64Flat(keys+1, 5, 11) && !SimdScanU64Flat(keys+1, 4, 11), "u64 tail bounds");
    int32_t pairs[]{0, 3, 1, 3, 2, 3, 3, 4, 4, 5, 3, 6, 6, 7, 7, 8, 8, 9};
    for (bool avx : {false, HasVarSimdAvx2()}) {
        CHECK(FindPairI32KeyFast(pairs, 9, 3, avx) == 3, "pair scan takes first key, ignoring values");
        CHECK(FindPairI32KeyFast(pairs, 9, 9, avx) == -1, "pair scan miss");
    }
    CHECK(algo::HashVarSlice64("", 0) == 0xCA813BF4C7ABF0A9ULL, "empty variable key");
    CHECK(algo::HashVarSlice64("tag\0id-1234", 11) == 0x08EE9118E3C27AA3ULL, "variable key with embedded NUL and tail");
    CHECK(algo::HashVarSlice64("0123456789abcdef", 16) == 0x4C3CF93CC0A06673ULL, "variable key full words");

    eng::algo::FrequentFlagIndex<6, 2> map;
    const auto a = map.PackKey(1, 3), b = map.PackKey(2, 3), c = map.PackKey(1, 4);
    std::vector<uint32_t> flags{c, b, a, b, c, b, a};
    map.Build(flags);
    CHECK(map.Find(2, 3) == 6 && map.Find(1, 3) == 7 && map.Find(1, 4) == 0xFF, "flag frequency and key tie order");
    flags.clear();
    map.Build(flags);
    CHECK(map.Find(2, 3) == 0xFF, "empty rebuild discards prior keys");
    uint32_t i, j, k;
    eng::algo::PointerBloom256Indices(reinterpret_cast<const void*>(uintptr_t{0x12345678}), i, j, k);
    CHECK(i == 128 && j == 161 && k == 172, "pointer Bloom hash ordering");
}

static void TestDuplicateKeyIndex() {
    using namespace eng::algo;
    struct Row {
        IndexKey80 key;
        bool enabled;
        static bool Project(const Row& r, IndexKey80& k) noexcept { k = r.key; return r.enabled; }
    };
    DuplicateKeyIndex80<Row, Row> table;
    Row a{{123, 0}, true}, b{{123, 1}, true}, excluded{{123, 1}, false};
    Row* rows[]{&a, nullptr, &b, &a, &excluded};
    table.Rebuild(&a, 8, rows, 5);
    CHECK(table.IsSynced(&a, 8, rows, 5) && !table.IsSynced(&b, 8, rows, 5), "index owner check");
    CHECK(table.Size() == 2 && table.Find(b.key).ptr == &b, "index projection and high 16 bits");
    for (uint64_t n = 0; n < 300; ++n) table.InsertUnique({n, 2}, &b);
    CHECK(table.Find(a.key).state == IndexLookupState::MultiDuplicate && !table.Find(a.key).ptr, "duplicate survives growth");
    CHECK(table.Erase(a.key) && !table.Erase(a.key) && table.Find(b.key).ptr == &b, "index backshift after erase");
    for (uint64_t n = 0; n < 300; ++n) CHECK(table.Find({n, 2}).ptr == &b, "index collision chain");
}

static void TestReachabilityMatrix() {
    struct Version {
        bool TryReadBegin(uint64_t& start) const { start = 0; return true; }
        bool ReadRetry(uint64_t) const { return false; }
        struct WriteGuard { explicit WriteGuard(Version&) {} };
    };
    eng::algo::ReachabilityMatrix<65, Version> matrix;
    uint64_t epoch = 1;
    auto current = [&] { return epoch; };
    int visits = 0;
    bool bad = false, value = false;
    auto edges = [&](int32_t from, auto emit) {
        ++visits;
        if (from == 0) return emit(1);
        return from != 1 || emit(bad ? 65 : 64);
    };
    auto query = [&](size_t x, size_t y) { return matrix.TryQuery(&epoch, 1, 65, x, y, current, edges, value); };
    CHECK(query(0, 64) && value && query(64, 0) && !value && visits == 65, "cross-word closure and cache hit");
    CHECK(query(64, 64) && value && !query(65, 0), "diagonal and invalid source");
    bad = true;
    ++epoch;
    CHECK(!query(0, 64) && !query(0, 64) && visits == 67, "invalid edge cancels publication for this epoch");
    bad = false;
    matrix.Invalidate();
    CHECK(query(0, 64) && value && visits == 132, "rebuild after invalidation");
}

static void TestMemoScopes() {
    eng::algo::RecursivePairMemo<8> cache;
    int calls = 0;
    auto value = [&]() -> uint8_t { return static_cast<uint8_t>(++calls); };
    auto inner = [&]() -> uint8_t {
        const auto a = cache.Lookup(32, 16, false, 0, value);
        CHECK(cache.Lookup(32, 16, false, 0, value) == a, "memo reused in one recursion");
        return a;
    };
    CHECK(cache.Lookup(0, 0, false, 0, inner) == 1 && cache.Lookup(0, 0, false, 0, inner) == 2, "mutable root invalidation");
    CHECK(cache.Lookup(32, 16, true, 1, value) == 3 && cache.Lookup(32, 16, true, 1, value) == 3, "stable reuse");
    CHECK(cache.Lookup(32, 16, true, 2, value) == 4, "stable epoch invalidation");

    algo::ScanPredicateMemo<2> memo(3);
    int evaluated = 0;
    auto accept = [&] { ++evaluated; return true; };
    CHECK(memo.Test(1, accept) && memo.Test(1, accept) && memo.Test(2, accept) &&
          memo.Test(2, accept) && evaluated == 3, "scan memo cache and overflow");
    CHECK(!memo.Test(0, [] { return false; }) && !memo.Test(0, accept) && evaluated == 3, "scan caches false");
    alignas(8) uint8_t buckets[96]{};
    buckets[4] = 1; buckets[8] = 'x'; buckets[24] = 1; buckets[52] = 255;
    auto probe = [&](const char* key) { return algo::RobinHoodProbeSso<48, 4, 8>(buckets, 0, 0, key, 1); };
    CHECK(probe("x") == buckets && !probe("y"), "SSO probe sentinel and equality");
}

static void TestScaledProductAndMasks() {
    using P = algo::Mul1e5Policy;
    constexpr int64_t values[] = {INT64_MIN, -92233720368548LL, -92233720368547LL,
        -3037000500LL, -100001, -100000, -1, 0, 1, 99999, 100000, 100001, 3037000500LL,
        92233720368547LL, 92233720368548LL, INT64_MAX};
    for (int64_t a : values) for (int64_t b : values) {
        const uint64_t product = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
        const int64_t ref = std::bit_cast<int64_t>(product) / 100000;
        CHECK(algo::Mul1e5Wrapped(a,b) == ref && algo::Mul1e5Wrapped<P::Identity>(a,b) == ref &&
              algo::Mul1e5Wrapped<P::IdentityMagic>(a,b) == ref, "signed division of low 64 product bits");
    }
    CHECK(eng::algo::Mul1e5Exact(4000000001LL, -4000000001LL) == -160000000080000LL &&
          eng::algo::Mul1e5Exact(4000000001LL, 4000000001LL) == 160000000080000LL,
          "split product preserves high bits and truncates toward zero");
    CHECK(eng::algo::Floor1e5ToInt32(-100001) == -2 &&
          eng::algo::Floor1e5ToInt32(-100000) == -1 && eng::algo::Floor1e5ToInt32(-1) == -1,
          "negative floor");
    int64_t row[130];
    for (uint32_t i = 0; i < 130; ++i) row[i] = values[i % 16];
    for (uint32_t n = 0; n <= 130; ++n) {
        uint64_t result[3]{}, expected[3]{};
        for (uint32_t i = 0; i < n; ++i)
            if (row[i] > 0) expected[i / 64] |= 1ULL << (i % 64);
        algo::PackPositiveInt64RowSse2(result, row, n, _mm_setzero_si128());
        CHECK(!std::memcmp(result, expected, sizeof(result)), "signed straddle and SIMD mask tails");
    }
    for (uint32_t i = 0; i < 64; ++i) {
        CHECK(algo::Transpose8x8Bits(1ULL << i) == (1ULL << (8 * (i % 8) + i / 8)), "transpose single bit");
    }
    constexpr uint64_t key = 0x123456789ABCDEF0ULL;
    uint32_t ref = 0x811C9DC5u;
    for (unsigned i = 0; i < 8; ++i) ref = (ref ^ static_cast<uint8_t>(key >> (8 * i))) * 0x01000193u;
    using namespace eng::algo::bits;
    CHECK(Fnv1a32U64(key) == ref && Fnv1a32U32(Fnv1a32U32(uint32_t(key & UINT32_MAX)), uint32_t(key >> 32)) == ref,
          "FNV byte order");
}

static void TestLookupBoundaries() {
    uintptr_t table[8]{};
    uint32_t count = 0;
    CHECK(algo::PtrSetInsert(table, 8, 0, count) && !count && !algo::PtrSetContains(table, 8, 0), "null key");
    for (uintptr_t i = 1; i <= 6; ++i)
        CHECK(algo::PtrSetInsert(table, 8, i, count) && algo::PtrSetContains(table, 8, i), "pointer membership");
    CHECK(count == 6 && algo::PtrSetInsert(table, 8, 3, count) && count == 6 &&
          !algo::PtrSetInsert(table, 8, 7, count), "load limit keeps existing keys");

    eng::algo::SparseFirstIndex<32> first;
    int32_t keys[]{99, 3, -4, 3, 7};
    int32_t index = -9;
    auto find = [&](int32_t id, uint32_t epoch) { return first.TryFind(keys, 5, id, 1, epoch, false, index); };
    CHECK(!find(3, 1) && find(3, 1) && index == 1, "warm-up and first duplicate");
    CHECK(find(-4, 1) && index == 2 && find(99, 1) && index == 0, "out-of-bound keys use the original scan");
    keys[1] = 8;
    CHECK(find(3, 2) && index == 3 && find(8, 2) && index == 1, "epoch covers interior mutations");
    CHECK(find(1, 2) && index == -1, "absent key");
}

static void TestPriorityTiesAndSearch() {
    using namespace eng::algo;
    struct Item { int key, id; };
    constexpr auto higher = [](const Item& a, const Item& b) { return a.key < b.key; };
    using Queue = RightTieBinaryHeap<Item, higher, int32_t>;
    std::vector<Item> a, b;
    for (int i = 1; i <= 4; ++i) {
        Queue::PushSwap(a, {1, i});
        Queue::PushHole(b, {1, i});
    }
    for (int id : {4, 2, 3, 1}) {
        const auto x = Queue::PopSwap(a), y = Queue::PopHole(b);
        CHECK(x.id == id && y.id == id, "equal priority order");
    }
    CHECK(AsciiCaseInsensitiveEqNulStop("ABCDEFGH\0X", "abcdefgh\0Y", 10) &&
          !AsciiCaseInsensitiveEqNulStop("aaaaaaa@", "aaaaaaa\x60", 8), "ASCII and NUL stop");
    int x[18]{};
    const void* ptrs[18]{};
    uint64_t keys[18]{};
    for (int i = 0; i < 18; ++i) {
        ptrs[i] = x + i;
        keys[i] = (static_cast<uint64_t>(i) << 32) | 7;
    }
    for (int n = 0; n < 18; ++n) {
        CHECK(!ScanPtrArraySse2U8(ptrs, n, ptrs[n]) && FindUint64KeySse2(keys, n, keys[n]) == -1, "scan end");
        if (n) CHECK(ScanPtrArraySse2U8(ptrs, n, ptrs[n-1]) &&
                     FindUint64KeySse2(keys, n, keys[n-1]) == n-1, "last distinct high half");
    }
    uint8_t bytes[17]{};
    bytes[2] = 2; bytes[6] = 255; bytes[14] = 3; bytes[16] = 128;
    for (int n : {15, 16, 17}) {
        uint32_t indices[]{0, 0, 99};
        CHECK(ScanUint8GeSse2<3>(bytes, n, indices, 2) == (n > 16 ? 3 : 2) &&
              indices[0] == 6 && indices[1] == 14 && indices[2] == 99, "bounded match output");
    }
}

static void TestVectorAndDivision() {
    using namespace eng::algo;
    for (int n = 0; n <= 17; ++n) for (int delta : {-2, -1, 0, 1, 2}) {
        int64_t data[22], expected[22], dec[22];
        for (int i = 0; i < 22; ++i) {
            data[i] = expected[i] = (i & 1) ? INT64_MAX - i : i + 1;
            dec[i] = (i % 3) ? 0 : (1LL << 32);
        }
        for (int op = 0; op < 4; ++op) {
            int64_t* dst = data + 2;
            if (op == 0) AddI64Sse2(dst, dst + delta, n);
            if (op == 1) SubI64Sse2(dst, dst + delta, n);
            if (op == 2) FusedAddSubI64Sse2(dst, dst + delta, dec, n);
            if (op == 3) MaskClearI64Sse2(dst, dec, n);
            for (int i = 0; i < n;) {
                const int group = n - i >= 4 ? 4 : n - i >= 2 ? 2 : 1;
                int64_t next[4]{};
                for (int j = 0; j < group; ++j) {
                    const uint64_t x = expected[2+i+j], y = expected[2+i+j+delta];
                    const uint64_t z = dec[i+j];
                    next[j] = std::bit_cast<int64_t>(op == 0 ? x+y : op == 1 ? x-y : op == 2 ? x+y-z : z ? 0ULL : x);
                }
                std::memcpy(expected + 2 + i, next, sizeof(int64_t) * group);
                i += group;
            }
            CHECK(!std::memcmp(data, expected, sizeof(data)), "overlapping SIMD lanes and wrap");
        }
    }
    constexpr int64_t vals[]{INT64_MIN, -100003, -9, -2, -1, 0, 1, 2, 3, 7, 100000, INT64_MAX};
    for (int64_t d : vals) {
        MagicDivS64 magic{};
        BuildMagicDivS64(d, magic);
        for (int64_t n : vals) {
            const int64_t expected = !d || (n == INT64_MIN && d == -1) ? n : n / d;
            CHECK(ApplyMagicDivS64(n, magic) == expected, "signed division boundaries");
        }
    }
}

int main() {
    TestPriorityTiesAndSearch();
    TestVectorAndDivision();
    TestLookupBoundaries();
    TestScaledProductAndMasks();
    TestFlagScansAndKeys();
    TestDuplicateKeyIndex();
    TestReachabilityMatrix();
    TestMemoScopes();
    TestU16Tails();
    TestInt32SearchBoundaries();
    TestFixedAddSubBoundaries();
    TestGraphBoundaries();
    TestSdfBoundaries();
    TestDeqmMarketMath();
    TestIwcojRelJoin();
    TestMsvcMirrorConcurrentReads();
    TestHashedStringIndexEpoch();
    TestSeqlockSet2Way();
    TestQ16TranscendentalAndPhilox();
    TestBandConstrainedSinkhornEot();
    TestErlang2HawkesNet();
    TestSphericalNicheTracker();
    TestHopfGraphFieldQ16();
    TestReroutePolicyBitsetAndFlatMask();
    if (g_failures > 0) {
        std::fprintf(stderr, "[FAILED] %d test failure(s)\n", g_failures);
        return 1;
    }
    std::printf("[ALL PASS] algo_core standalone unit tests green!\n");
    return 0;
}
