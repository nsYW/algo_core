#include "deqm_market.h"
#include "erlang2_hawkes_net.h"
#include "hopf_graph_field.h"
#include "iwcoj_reljoin.h"
#include "msvc_umap_mirror.h"
#include "q16_transcendental.h"
#include "reroute_policy_bitset.h"
#include "seqlock_ring.h"
#include "sinkhorn_band_eot.h"
#include "spherical_niche_tracker.h"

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

static void TestQ16TranscendentalAndPhilox() {
    using namespace eng::algo;

    // 1. Sin/Cos accuracy across full circle
    double max_sin_err = 0.0;
    for (uint32_t i = 0u; i < 1024u; ++i) {
        const uint16_t ph = static_cast<uint16_t>(i * 64u);
        const double approx = static_cast<double>(q16::Sin(ph)) / 65536.0;
        const double exact = std::sin(static_cast<double>(ph) * (6.2831853071795864769 / 65536.0));
        const double err = std::fabs(approx - exact);
        if (err > max_sin_err) max_sin_err = err;
    }
    CHECK(max_sin_err < 0.00005, "q16::Sin max error < 5e-5");
    CHECK(q16::Cos(0u) == q16::kOne && q16::Cos(16384u) == 0, "q16::Cos exact cardinal points");

    // 2. Tanh accuracy across [-6, +6]
    double max_tanh_err = 0.0;
    for (int32_t x = -393216; x <= 393216; x += 2048) {
        const double approx = static_cast<double>(q16::Tanh(x)) / 65536.0;
        const double exact = std::tanh(static_cast<double>(x) / 65536.0);
        const double err = std::fabs(approx - exact);
        if (err > max_tanh_err) max_tanh_err = err;
    }
    CHECK(max_tanh_err < 0.00005, "q16::Tanh max error < 5e-5");

    // 3. Ln / Log2 / ExpNeg / Pow consistency
    CHECK(std::abs(q16::Ln(q16::kOne)) <= 1, "q16::Ln(1) == 0");
    CHECK(std::abs(q16::Log2(q16::kOne * 8) - q16::kOne * 3) <= 16, "q16::Log2(8) == 3.0");
    CHECK(std::abs(q16::Pow(q16::kOne * 2, q16::kOne * 2) - q16::kOne * 4) <= 64, "q16::Pow(2, 2) ~= 4");

    // 4. Philox-driven Gumbel(0, 1) moments (mean ~= 0.5772, std ~= 1.2825)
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
            // Action 0 has massive raw utility bias (+1.8 nats)
            csr_logit[i * kCols + k] = (k == 0u) ? 117965 : 0;
        }
    }
    row_off[kRows] = static_cast<uint32_t>(kRows * kCols);

    std::array<int32_t, kCols> q_min = {{6554, 6554, 6554, 6554}};    // 0.10 min each
    std::array<int32_t, kCols> q_max = {{22938, 22938, 22938, 22938}}; // 0.35 max each
    std::array<int32_t, kCols> work_psi{};

    for (int round = 0; round < 6; ++round) {
        solver.SolveSparseQ16(kRows, row_off, csr_col, csr_logit, scratch, 0u, kCols, elig, q_min, q_max, work_psi);
    }
    CHECK(work_psi[0] > work_psi[1] + 25000, "Sinkhorn raises dual price on over-demanded action 0");

    // Feasible-domain auto-relaxation under collapsed upper bounds (sum(q_max) = 0.40 < 0.75)
    std::array<int32_t, kCols> tight_max = {{6554, 6554, 6554, 6554}};
    solver.Reset();
    for (int round = 0; round < 6; ++round) {
        solver.SolveSparseQ16(kRows, row_off, csr_col, csr_logit, scratch, 0u, kCols, elig, q_min, tight_max, work_psi);
    }
    CHECK(work_psi[0] > work_psi[1] && work_psi[0] < 163840 && work_psi[1] > -163840,
          "Sinkhorn feasible-domain auto-relaxation stays bounded & monotonic");

    // Zero-mean comparative advantage sorting
    std::array<int32_t, 4> skills = {{300, 100, 100, 100}};
    std::array<int32_t, 4> comp{};
    BandConstrainedSinkhornQ16::ComputeZeroMeanComparativeAdvantageQ16(skills, comp, 200);
    CHECK(comp[0] > 0 && comp[1] < 0 && std::abs(comp[0] + comp[1] + comp[2] + comp[3]) <= 4,
          "Zero-mean comparative advantage centers skill vector");
}

static void TestErlang2HawkesNet() {
    using namespace eng::algo;

    Erlang2HawkesNet<4> net;
    net.SetMotifParams(0u, 49152, 65536);  // gamma=0.75, pure delayed Erlang-2 readout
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
    const int32_t rho_sub = net.ComputeSpectralRadiusQ16();
    CHECK(rho_sub > 0 && rho_sub < q16::kOne, "Subcritical Hawkes spectral radius rho(A) < 1");

    // Delayed Erlang-2 peak verification: inject into motif 0 at step 0, verify peak occurs at lag >= 2, decays to 0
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
    CHECK(final_d == 0, "Strict floor dissipation drains Erlang-2 state to exact 0");

    // Conservative Quench-and-Reroute interruption
    net.InjectImpulse(1005u, 0u, 65536, 1, 9001u, false);
    net.AdvanceStep(2);
    const int32_t quenched = net.QuenchAndReroute(1005u, 0u, 13107, 3u, 39322, 2, 9002u);
    int32_t r3 = 0;
    uint32_t a3 = 0u;
    net.AdvanceStep(3);
    const int32_t d3 = net.EvaluateDriveQ16(1005u, 3u, r3, a3);
    CHECK(quenched > 30000 && d3 > 5000 && a3 == 9002u, "QuenchAndReroute transfers energy & rebinds anchor");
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

    // 64 identical entities choose actions over 32 steps via Philox Gumbel + Niche alignment + Satiation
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

    // Identity transition plasticity (40/60 anchor shift)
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

    // 12-node non-ring CSR graph (3 clusters connected by bridges + long-range corridor 0 <-> 11)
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
    for (int step = 0; step < 90; ++step) {
        field.Step();  // Pure endogenous limit cycle (zero external forcing / zero seasonal tide)
        if (step >= 20) {
            min_u = (std::min)(min_u, field.MacroUQ16());
            max_u = (std::max)(max_u, field.MacroUQ16());
            min_v = (std::min)(min_v, field.MacroVQ16());
            max_v = (std::max)(max_v, field.MacroVQ16());
        }
    }
    const int32_t span_u = max_u - min_u;
    const int32_t span_v = max_v - min_v;
    CHECK(span_u >= 5243 && span_v >= 4588, "Supercritical Hopf sustains endogenous limit cycle with zero tide");
    CHECK(min_u > 7864 && max_u < 57672, "Endogenous oscillation stays strictly bounded away from rails");

    // Uniform 8-channel entropy == 3.0 bits (196608 Q16)
    const std::array<uint64_t, 8> unif = {{100, 100, 100, 100, 100, 100, 100, 100}};
    const int32_t h_bits = HopfGraphFieldQ16::ComputeShannonEntropyBitsQ16(unif);
    CHECK(std::abs(h_bits - 196608) <= 64, "Shannon entropy of uniform 8-channel distribution == 3.0 bits");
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

    // Theorem-2 Conserved Reroute Compensator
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

    const std::array<int64_t, kCh> zero_active = {{0, 0, 0, 0}};
    const auto lock_res = ConservedRerouteCompensatorQ16<kCh>::Compute(total, zero_active, subst);
    CHECK(lock_res.all_blocked && lock_res.gain_q16[0] == q16::kOne, "100% lockdown is safe and bounded");

    // 384-bit wait-free entity mask filter
    FlatWaitFreeMaskIndex<6> idx(128u);
    idx.SetBit(42u, 319u);
    CHECK(idx.TestBit(42u, 319u) && idx.HasAnyBit(42u) && !idx.HasAnyBit(43u), "FlatWaitFreeMaskIndex basic ops");
    std::array<uint64_t, 6> qmask{};
    qmask[319u >> 6] = 1ULL << (319u & 63u);
    CHECK(idx.IntersectsMask(42u, qmask) && !idx.IntersectsMask(43u, qmask), "FlatWaitFreeMaskIndex IntersectsMask");
    idx.ClearBit(42u, 319u);
    CHECK(!idx.HasAnyBit(42u), "FlatWaitFreeMaskIndex ClearBit");
}

int main() {
    TestDeqmMarketMath();
    TestIwcojRelJoin();
    TestMsvcMirrorConcurrentReads();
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
