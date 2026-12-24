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
