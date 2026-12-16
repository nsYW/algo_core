#pragma once

// D-EQM: Differential Equilibrium & Perturbation-Cluster Market Coalescing
// Zero-dependency header-only C++20 reference implementation for Jomini-class
// Pop x Market economies (Victoria 3 / EU5).
//
// Hard invariants:
//   1. 100% deterministic integer fixed-point arithmetic (kScale = 100000, zero FP).
//   2. 0-LSB bit-exact equivalence to brute-force scalar Pop-by-Pop evaluation,
//      guaranteed by the Exact Rounding-Boundary Witness Certificate (Theorem 1).
//   3. Zero heap allocations on hot paths after Reserve().
//   4. Zero OS headers, zero third-party dependencies, baseline SSE2 / pure C++20 safe.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace eng::algo {

namespace deqm_detail {

inline constexpr int64_t kScale = 100000LL;
inline constexpr int64_t kMaxPriceDev1e5 = 75000LL; // +/- 75% bounded price band
inline constexpr int64_t kMinMult1e5 = 10000LL;     // 0.10x floor multiplier

inline uint32_t Ctz64(uint64_t x) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t n = 0u;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

// Exact Euclidean floor division for signed numerator and positive divisor d > 0.
[[nodiscard]] inline int64_t FloorDivPos(int64_t num, int64_t d) noexcept {
    const int64_t q = num / d;
    const int64_t r = num % d;
    return (r < 0) ? (q - 1) : q;
}

// Exact Euclidean remainder in [0, d - 1] for signed numerator and d > 0.
[[nodiscard]] inline int64_t FloorModPos(int64_t num, int64_t d) noexcept {
    const int64_t r = num % d;
    return (r < 0) ? (r + d) : r;
}

// Unsigned 64x64 -> 128-bit product divided by positive 64-bit divisor d > 0.
// Returns {quotient, remainder}. Assumes quotient fits in uint64_t.
struct UDivResult {
    uint64_t q;
    uint64_t r;
};

[[nodiscard]] inline UDivResult MulDivU64(uint64_t a, uint64_t b, uint64_t d) noexcept {
    if (d == 0u) {
        return {(std::numeric_limits<uint64_t>::max)(), 0u};
    }
#if defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    const uint64_t lo = _umul128(a, b, &hi);
    if (hi >= d) {
        return {(std::numeric_limits<uint64_t>::max)(), 0u};
    }
    uint64_t rem = 0;
    const uint64_t q = _udiv128(hi, lo, d, &rem);
    return {q, rem};
#elif defined(__SIZEOF_INT128__)
    const unsigned __int128 prod = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    const uint64_t hi = static_cast<uint64_t>(prod >> 64);
    if (hi >= d) {
        return {(std::numeric_limits<uint64_t>::max)(), 0u};
    }
    return {static_cast<uint64_t>(prod / d), static_cast<uint64_t>(prod % d)};
#else
    const uint64_t a_lo = a & 0xFFFFFFFFULL;
    const uint64_t a_hi = a >> 32;
    const uint64_t b_lo = b & 0xFFFFFFFFULL;
    const uint64_t b_hi = b >> 32;
    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;
    const uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    const uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    const uint64_t lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
    if (hi >= d) {
        return {(std::numeric_limits<uint64_t>::max)(), 0u};
    }
    uint64_t rem = hi;
    uint64_t q = 0;
    for (int bit = 63; bit >= 0; --bit) {
        const uint64_t carry = rem >> 63;
        rem = (rem << 1) | ((lo >> bit) & 1ULL);
        if (carry != 0ULL || rem >= d) {
            rem -= d;
            q |= (1ULL << bit);
        }
    }
    return {q, rem};
#endif
}

// Signed 64x64 product checked against int64_t bounds before witness arithmetic.
[[nodiscard]] inline bool CheckedMulI64(int64_t a, int64_t b, int64_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    constexpr int64_t kLim = (std::numeric_limits<int64_t>::max)() / 4; // conservative headroom for additions
    const uint64_t ua = (a < 0) ? static_cast<uint64_t>(-(a + 1)) + 1ULL : static_cast<uint64_t>(a);
    const uint64_t ub = (b < 0) ? static_cast<uint64_t>(-(b + 1)) + 1ULL : static_cast<uint64_t>(b);
    if (ua > static_cast<uint64_t>(kLim) / ub) {
        return false;
    }
    out = a * b;
    return true;
}

// Exact non-negative floor((a * b) / kScale) with 128-bit intermediate product.
[[nodiscard]] inline int64_t MulScaleFloorNonNeg(int64_t a, int64_t b) noexcept {
    if (a <= 0 || b <= 0) {
        return 0;
    }
    const UDivResult res = MulDivU64(static_cast<uint64_t>(a), static_cast<uint64_t>(b), static_cast<uint64_t>(kScale));
    constexpr uint64_t kMaxI64 = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
    return (res.q > kMaxI64) ? (std::numeric_limits<int64_t>::max)() : static_cast<int64_t>(res.q);
}

struct ScaleDivMod {
    int64_t q;
    int64_t r;
};

[[nodiscard]] inline ScaleDivMod MulScaleDivModNonNeg(int64_t a, int64_t b) noexcept {
    if (a <= 0 || b <= 0) {
        return {0, 0};
    }
    const UDivResult res = MulDivU64(static_cast<uint64_t>(a), static_cast<uint64_t>(b), static_cast<uint64_t>(kScale));
    constexpr uint64_t kMaxI64 = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
    if (res.q > kMaxI64) {
        return {(std::numeric_limits<int64_t>::max)(), 0};
    }
    return {static_cast<int64_t>(res.q), static_cast<int64_t>(res.r)};
}

} // namespace deqm_detail

// Exact Vic3/EU5-class fixed-point market pricing utilities (kScale = 100000).
struct DeqmFixed {
    static constexpr int64_t kScale = deqm_detail::kScale;
    static constexpr int64_t kMaxPriceDev1e5 = deqm_detail::kMaxPriceDev1e5;

    // Computes signed price deviation in [-75000, +75000] (representing [-75%, +75%]).
    // Formula: clamp(0.75 * (buy - sell) / min(buy, sell), -0.75, +0.75) in exact 1e5 integer math.
    [[nodiscard]] static inline int64_t ComputePriceDeviation1e5(int64_t buy_total, int64_t sell_total) noexcept {
        if (buy_total == sell_total) {
            return 0;
        }
        if (buy_total > sell_total) {
            if (sell_total <= 0) {
                return kMaxPriceDev1e5;
            }
            const int64_t diff = buy_total - sell_total;
            if (diff >= sell_total) {
                return kMaxPriceDev1e5;
            }
            const auto res = deqm_detail::MulDivU64(
                static_cast<uint64_t>(kMaxPriceDev1e5),
                static_cast<uint64_t>(diff),
                static_cast<uint64_t>(sell_total));
            return static_cast<int64_t>(res.q);
        }
        // sell_total > buy_total
        if (buy_total <= 0) {
            return -kMaxPriceDev1e5;
        }
        const int64_t diff = sell_total - buy_total;
        if (diff >= buy_total) {
            return -kMaxPriceDev1e5;
        }
        const auto res = deqm_detail::MulDivU64(
            static_cast<uint64_t>(kMaxPriceDev1e5),
            static_cast<uint64_t>(diff),
            static_cast<uint64_t>(buy_total));
        return -static_cast<int64_t>(res.q);
    }

    // Computes bounded market price in 1e5 fixed-point:
    //   price_1e5 = floor(base_price_1e5 * (100000 + dev_1e5) / 100000)
    [[nodiscard]] static inline int64_t ComputeMarketPrice1e5(
        int64_t base_price_1e5, int64_t buy_total, int64_t sell_total) noexcept {
        const int64_t dev = ComputePriceDeviation1e5(buy_total, sell_total);
        return deqm_detail::MulScaleFloorNonNeg(base_price_1e5, kScale + dev);
    }

    // Computes buyer or seller price-elasticity multiplier M in [kMinMult1e5, +inf):
    //   buyer:  max(kMinMult1e5, 100000 - trunc(elasticity_1e5 * dev_1e5 / 100000))
    //   seller: max(kMinMult1e5, 100000 + trunc(elasticity_1e5 * dev_1e5 / 100000))
    [[nodiscard]] static inline int64_t ComputeElasticityMult1e5(
        int64_t dev_1e5, int64_t elasticity_1e5, bool is_seller) noexcept {
        if (elasticity_1e5 <= 0 || dev_1e5 == 0) {
            return kScale;
        }
        const bool neg = (dev_1e5 < 0);
        const uint64_t abs_dev = neg ? static_cast<uint64_t>(-dev_1e5) : static_cast<uint64_t>(dev_1e5);
        const auto res = deqm_detail::MulDivU64(
            static_cast<uint64_t>(elasticity_1e5), abs_dev, static_cast<uint64_t>(kScale));
        const int64_t signed_adj = neg ? -static_cast<int64_t>(res.q) : static_cast<int64_t>(res.q);
        const int64_t mult = is_seller ? (kScale + signed_adj) : (kScale - signed_adj);
        return (mult < deqm_detail::kMinMult1e5) ? deqm_detail::kMinMult1e5 : mult;
    }

    // Damped Walrasian step in exact integer arithmetic (damping_1e5 in [1, 100000]).
    // Truncates toward zero so step is deterministic and monotone toward target_price.
    [[nodiscard]] static inline int64_t DampPrice1e5(
        int64_t curr_price, int64_t target_price, int64_t damping_1e5) noexcept {
        if (curr_price == target_price || damping_1e5 >= kScale) {
            return target_price;
        }
        const int64_t diff = target_price - curr_price;
        const bool neg = (diff < 0);
        const uint64_t abs_diff = neg ? static_cast<uint64_t>(-diff) : static_cast<uint64_t>(diff);
        const auto res = deqm_detail::MulDivU64(
            abs_diff, static_cast<uint64_t>(damping_1e5), static_cast<uint64_t>(kScale));
        int64_t step = static_cast<int64_t>(res.q);
        if (step == 0) {
            step = 1; // Guarantee finite convergence in Z[1e-5] (Theorem 3)
        }
        return neg ? (curr_price - step) : (curr_price + step);
    }
};

// Diagnostic telemetry for D-EQM performance & witness hit-rate monitoring.
struct DeqmTelemetry {
    uint64_t ticks_executed = 0;
    uint64_t clusters_skipped_clean = 0;
    uint64_t clusters_witness_fast = 0;
    uint64_t clusters_scalar_reanchor = 0;
    uint64_t hot_outliers_evaluated = 0;
    uint64_t hysteresis_splits = 0;
    uint64_t hysteresis_merges = 0;
    uint64_t dirty_markets_updated = 0;
    uint64_t equilibrium_early_stops = 0;

    void Reset() noexcept { *this = DeqmTelemetry{}; }
};

// 64-byte cache-line aligned cluster descriptor for Perturbation-Cluster Coalescing.
// Each cluster groups Pops sharing (market_id, good_id, strata_id, is_seller).
// Cold Pops in the cluster satisfy the Exact Rounding-Boundary Witness Certificate;
// boundary-straddling outliers are isolated into `hot` slots with 2x hysteresis.
struct alignas(64) DeqmClusterMeta {
    int64_t anchor_mult_1e5 = DeqmFixed::kScale; // M_0 at last anchor
    int64_t base_unit_u = 0;                     // \bar{u}_c (cluster reference base volume)
    int64_t cold_sum_at_anchor = 0;              // Q_cold(M_0) = sum_{i in cold} floor(u_i * M_0 / S)
    int64_t r_min = 0;                           // min_{i in cold} ((u_i * M_0) % S)
    int64_t r_max = 0;                           // max_{i in cold} ((u_i * M_0) % S)
    int64_t eps_min = 0;                         // min_{i in cold} (u_i - \bar{u}_c)
    int64_t eps_max = 0;                         // max_{i in cold} (u_i - \bar{u}_c)
    int64_t last_emitted_total = 0;              // Exact contribution currently in DeqmMarketLedger

    uint32_t market_id = 0;
    uint32_t good_id = 0;
    uint32_t strata_id = 0;
    uint32_t cold_count = 0;
    uint32_t hot_count = 0;
    uint32_t pop_head = 0xFFFFFFFFu;             // Intrusive doubly-linked list head (zero heap alloc!)
    uint8_t is_seller = 0;                       // 0 = buyer, 1 = seller
    uint8_t witness_valid = 0;                   // 1 if cold anchor/bounds are up-to-date
    uint8_t active = 0;
    uint8_t hot_sum_valid = 0;                   // 1 if hot_sum_at_last_mult matches last_evaluated_mult_1e5
    uint32_t pad1 = 0;                           // Explicit alignment padding (no C4324)
    int64_t last_evaluated_mult_1e5 = -1;        // Cached multiplier M for O(1) delta when unchanged
    int64_t sum_u = 0;                           // Incremental sum of pop_base_u_ (eliminates Pass 1)
    int64_t hot_sum_at_last_mult = 0;            // Exact sum_{p in hot} floor(u_p * last_evaluated_mult / S)
    uint64_t reserved_pad = 0;                   // Exact 128-byte (2 cache line) footprint
};

static_assert(sizeof(DeqmClusterMeta) == 128, "DeqmClusterMeta must occupy exactly 2 cache lines (128 B).");

// Dense bitset helper for O(|dirty|) cluster and market-good cell traversal.
class DeqmDirtyBitset {
public:
    void Resize(uint32_t num_bits) {
        num_bits_ = num_bits;
        words_.assign((static_cast<size_t>(num_bits) + 63u) >> 6, 0ULL);
    }

    void ClearAll() noexcept {
        std::fill(words_.begin(), words_.end(), 0ULL);
    }

    inline void Set(uint32_t idx) noexcept {
        words_[idx >> 6] |= (1ULL << (idx & 63u));
    }

    inline void Clear(uint32_t idx) noexcept {
        words_[idx >> 6] &= ~(1ULL << (idx & 63u));
    }

    [[nodiscard]] inline bool Test(uint32_t idx) const noexcept {
        return (words_[idx >> 6] & (1ULL << (idx & 63u))) != 0ULL;
    }

    template <typename Fn>
    void ForEachAndClear(Fn&& fn) {
        const size_t n = words_.size();
        for (size_t w = 0; w < n; ++w) {
            uint64_t mask = words_[w];
            if (mask == 0ULL) {
                continue;
            }
            words_[w] = 0ULL;
            const uint32_t base = static_cast<uint32_t>(w << 6);
            while (mask != 0ULL) {
                const uint32_t bit = deqm_detail::Ctz64(mask);
                mask &= (mask - 1ULL);
                fn(base + bit);
            }
        }
    }

    [[nodiscard]] bool Any() const noexcept {
        for (uint64_t w : words_) {
            if (w != 0ULL) {
                return true;
            }
        }
        return false;
    }

private:
    uint32_t num_bits_ = 0;
    std::vector<uint64_t> words_;
};

// Market-good cell state (1 cache line = 64 bytes).
struct alignas(64) DeqmMarketCell {
    int64_t base_price_1e5 = 2000000LL;  // Base price (e.g., 20.00000)
    int64_t price_1e5 = 2000000LL;       // Current market price
    int64_t dev_1e5 = 0;                 // Current deviation in [-75000, +75000]
    int64_t buy_total = 0;               // Exact sum of all buyer Pop orders in this cell
    int64_t sell_total = 0;              // Exact sum of all seller Pop orders in this cell
    int64_t buy_mult_1e5 = DeqmFixed::kScale;
    int64_t sell_mult_1e5 = DeqmFixed::kScale;
    int64_t elasticity_1e5 = 25000LL;    // Price elasticity (0.25 default)
};

static_assert(sizeof(DeqmMarketCell) == 64, "DeqmMarketCell must occupy exactly 1 cache line (64 B).");

// D-EQM Engine: combines DeqmPopClusterTable (Exact Rounding-Boundary Witness Certificate +
// 2x Hysteresis Outlier Stripping) and DeqmMarketLedger (O(|dirty|) incremental delta ledger).
class DeqmEngine {
public:
    static constexpr uint32_t kInvalidId = 0xFFFFFFFFu;

    // Hysteresis tuning knobs (2x split/merge band prevents boundary thrashing).
    struct Config {
        int64_t split_rem_margin = 5000LL;       // Strip cold Pop if r_i within [0, 5000) or (95000, 99999]
        int64_t merge_rem_margin = 10000LL;      // Merge hot Pop back only if r_i within [10000, 90000] (2x)
        int64_t split_eps_ratio_1e5 = 10000LL;   // Strip cold Pop if |u_i - base_u| > 10% of max(1, base_u)
        int64_t merge_eps_ratio_1e5 = 5000LL;    // Merge hot Pop back only if |u_i - base_u| <= 5% (2x tighter)
        uint32_t min_cold_for_strip = 4u;        // Do not strip below 4 cold Pops
    };

    DeqmEngine() = default;

    void Initialize(uint32_t num_markets, uint32_t num_goods, uint32_t num_strata, uint32_t max_pops) {
        Initialize(num_markets, num_goods, num_strata, max_pops, Config{});
    }

    void Initialize(
        uint32_t num_markets, uint32_t num_goods, uint32_t num_strata, uint32_t max_pops, const Config& cfg) {
        cfg_ = cfg;
        num_markets_ = num_markets;
        num_goods_ = num_goods;
        num_strata_ = num_strata;
        max_pops_ = max_pops;

        const uint32_t num_cells = num_markets * num_goods;
        const uint32_t num_clusters = num_cells * num_strata * 2u;

        cells_.assign(num_cells, DeqmMarketCell{});
        cell_cluster_head_.assign(num_cells, kInvalidId);
        dirty_cells_.Resize(num_cells);

        clusters_.assign(num_clusters, DeqmClusterMeta{});
        cluster_hot_head_.assign(num_clusters, kInvalidId);
        cluster_cell_next_.assign(num_clusters, kInvalidId);
        dirty_clusters_.Resize(num_clusters);

        // Pre-wire static cluster metadata & cell->cluster adjacency (zero hot-path allocations).
        for (uint32_t m = 0; m < num_markets; ++m) {
            for (uint32_t g = 0; g < num_goods; ++g) {
                const uint32_t cell = CellIndex(m, g);
                for (uint32_t s = 0; s < num_strata; ++s) {
                    for (uint32_t side = 0; side < 2u; ++side) {
                        const uint32_t cid = ClusterIndex(m, g, s, side != 0u);
                        auto& meta = clusters_[cid];
                        meta.market_id = m;
                        meta.good_id = g;
                        meta.strata_id = s;
                        meta.is_seller = static_cast<uint8_t>(side);
                        meta.active = 0;
                        meta.witness_valid = 0;
                        meta.pop_head = kInvalidId;
                        meta.last_evaluated_mult_1e5 = -1;
                        cluster_cell_next_[cid] = cell_cluster_head_[cell];
                        cell_cluster_head_[cell] = cid;
                    }
                }
            }
        }

        // SoA Pop storage (preallocated; zero heap allocations on hot paths).
        pop_alive_.assign(max_pops, 0u);
        pop_is_hot_.assign(max_pops, 0u);
        pop_cluster_.assign(max_pops, kInvalidId);
        pop_prev_.assign(max_pops, kInvalidId);
        pop_next_.assign(max_pops, kInvalidId);
        pop_workforce_.assign(max_pops, 0LL);
        pop_coeff_1e5_.assign(max_pops, 0LL);
        pop_base_u_.assign(max_pops, 0LL);

        telemetry_.Reset();
    }

    void ConfigureGood(uint32_t market_id, uint32_t good_id, int64_t base_price_1e5, int64_t elasticity_1e5) noexcept {
        const uint32_t cell = CellIndex(market_id, good_id);
        auto& c = cells_[cell];
        c.base_price_1e5 = base_price_1e5;
        c.price_1e5 = base_price_1e5;
        c.dev_1e5 = 0;
        c.buy_mult_1e5 = DeqmFixed::kScale;
        c.sell_mult_1e5 = DeqmFixed::kScale;
        c.elasticity_1e5 = elasticity_1e5;
        dirty_cells_.Set(cell);
    }

    // O(1) Pop insertion (zero heap allocation; preserves existing cold witness when active).
    void AddPop(
        uint32_t pop_id,
        uint32_t market_id,
        uint32_t good_id,
        uint32_t strata_id,
        bool is_seller,
        int64_t workforce,
        int64_t coeff_1e5) noexcept {
        if (pop_alive_[pop_id] != 0u) {
            RemovePop(pop_id);
        }
        const uint32_t cid = ClusterIndex(market_id, good_id, strata_id, is_seller);
        const int64_t u = deqm_detail::MulScaleFloorNonNeg(workforce, coeff_1e5);
        pop_alive_[pop_id] = 1u;
        pop_workforce_[pop_id] = workforce;
        pop_coeff_1e5_[pop_id] = coeff_1e5;
        pop_base_u_[pop_id] = u;
        auto& meta = clusters_[cid];
        meta.sum_u += u;
        meta.active = 1u;
        if (meta.witness_valid != 0u) {
            AttachToHotList(pop_id, cid);
            if (meta.hot_sum_valid != 0u && meta.last_evaluated_mult_1e5 >= 0) {
                meta.hot_sum_at_last_mult += deqm_detail::MulScaleFloorNonNeg(u, meta.last_evaluated_mult_1e5);
            }
        } else {
            AttachToColdList(pop_id, cid);
            meta.hot_sum_valid = 0u;
        }
        dirty_clusters_.Set(cid);
    }

    // O(1) Pop removal (zero heap allocation; preserves cold witness via monotone subset property).
    void RemovePop(uint32_t pop_id) noexcept {
        if (pop_alive_[pop_id] == 0u) {
            return;
        }
        const uint32_t cid = pop_cluster_[pop_id];
        const bool was_hot = (pop_is_hot_[pop_id] != 0u);
        const int64_t old_u = pop_base_u_[pop_id];
        DetachFromCurrentList(pop_id);
        pop_alive_[pop_id] = 0u;
        pop_workforce_[pop_id] = 0;
        pop_coeff_1e5_[pop_id] = 0;
        pop_base_u_[pop_id] = 0;
        auto& meta = clusters_[cid];
        meta.sum_u -= old_u;
        if (was_hot) {
            if (meta.hot_sum_valid != 0u && meta.last_evaluated_mult_1e5 >= 0) {
                meta.hot_sum_at_last_mult -= deqm_detail::MulScaleFloorNonNeg(old_u, meta.last_evaluated_mult_1e5);
            }
        } else if (meta.witness_valid != 0u) {
            meta.cold_sum_at_anchor -= deqm_detail::MulScaleFloorNonNeg(old_u, meta.anchor_mult_1e5);
        }
        dirty_clusters_.Set(cid);
    }

    // O(1) Pop workforce / coefficient perturbation mutation.
    // Maintains O(1) incremental hot_sum and cold witness without list traversal.
    void UpdatePop(uint32_t pop_id, int64_t new_workforce, int64_t new_coeff_1e5) noexcept {
        if (pop_alive_[pop_id] == 0u) {
            return;
        }
        const int64_t new_u = deqm_detail::MulScaleFloorNonNeg(new_workforce, new_coeff_1e5);
        pop_workforce_[pop_id] = new_workforce;
        pop_coeff_1e5_[pop_id] = new_coeff_1e5;
        const int64_t old_u = pop_base_u_[pop_id];
        if (new_u == old_u) {
            return; // Zero effective change -> O(0) skip!
        }
        pop_base_u_[pop_id] = new_u;
        const uint32_t cid = pop_cluster_[pop_id];
        auto& meta = clusters_[cid];
        meta.sum_u += (new_u - old_u);
        if (pop_is_hot_[pop_id] != 0u) {
            if (meta.hot_sum_valid != 0u && meta.last_evaluated_mult_1e5 >= 0) {
                meta.hot_sum_at_last_mult +=
                    deqm_detail::MulScaleFloorNonNeg(new_u, meta.last_evaluated_mult_1e5) -
                    deqm_detail::MulScaleFloorNonNeg(old_u, meta.last_evaluated_mult_1e5);
            }
        } else if (meta.witness_valid != 0u) {
            meta.cold_sum_at_anchor -= deqm_detail::MulScaleFloorNonNeg(old_u, meta.anchor_mult_1e5);
            DetachFromCurrentList(pop_id);
            AttachToHotList(pop_id, cid);
            if (meta.hot_sum_valid != 0u && meta.last_evaluated_mult_1e5 >= 0) {
                meta.hot_sum_at_last_mult += deqm_detail::MulScaleFloorNonNeg(new_u, meta.last_evaluated_mult_1e5);
            }
        }
        dirty_clusters_.Set(cid);
    }

    // O(1) Pop migration across markets / strata / goods.
    void MovePop(
        uint32_t pop_id, uint32_t new_market_id, uint32_t new_good_id, uint32_t new_strata_id, bool new_is_seller) noexcept {
        if (pop_alive_[pop_id] == 0u) {
            return;
        }
        const uint32_t old_cid = pop_cluster_[pop_id];
        const uint32_t new_cid = ClusterIndex(new_market_id, new_good_id, new_strata_id, new_is_seller);
        if (old_cid == new_cid) {
            return;
        }
        const bool was_hot = (pop_is_hot_[pop_id] != 0u);
        const int64_t u = pop_base_u_[pop_id];
        DetachFromCurrentList(pop_id);
        auto& old_meta = clusters_[old_cid];
        old_meta.sum_u -= u;
        if (was_hot) {
            if (old_meta.hot_sum_valid != 0u && old_meta.last_evaluated_mult_1e5 >= 0) {
                old_meta.hot_sum_at_last_mult -= deqm_detail::MulScaleFloorNonNeg(u, old_meta.last_evaluated_mult_1e5);
            }
        } else if (old_meta.witness_valid != 0u) {
            old_meta.cold_sum_at_anchor -= deqm_detail::MulScaleFloorNonNeg(u, old_meta.anchor_mult_1e5);
        }
        dirty_clusters_.Set(old_cid);

        auto& new_meta = clusters_[new_cid];
        new_meta.sum_u += u;
        new_meta.active = 1u;
        if (new_meta.witness_valid != 0u) {
            AttachToHotList(pop_id, new_cid);
            if (new_meta.hot_sum_valid != 0u && new_meta.last_evaluated_mult_1e5 >= 0) {
                new_meta.hot_sum_at_last_mult += deqm_detail::MulScaleFloorNonNeg(u, new_meta.last_evaluated_mult_1e5);
            }
        } else {
            AttachToColdList(pop_id, new_cid);
            new_meta.hot_sum_valid = 0u;
        }
        dirty_clusters_.Set(new_cid);
    }

    // Single exact D-EQM market tick:
    //   1. Evaluates ONLY dirty clusters (via O(1) Rounding-Boundary Witness fast-path or exact re-anchor).
    //   2. Applies O(|dirty|) incremental deltas to DeqmMarketLedger.
    //   3. Updates prices ONLY for dirty market-good cells, and propagates new multipliers only to
    //      cells whose multiplier actually changed.
    // Returns number of market-good cells whose price changed.
    uint32_t StepTick(int64_t damping_1e5 = DeqmFixed::kScale) noexcept {
        ++telemetry_.ticks_executed;

        // Phase 1: Flush dirty clusters -> incremental market ledger deltas.
        dirty_clusters_.ForEachAndClear([this](uint32_t cid) { EvaluateAndEmitCluster(cid); });

        // Phase 2: Recompute prices ONLY for dirty market-good cells.
        uint32_t price_changes = 0u;
        dirty_cells_.ForEachAndClear([this, damping_1e5, &price_changes](uint32_t cell) {
            ++telemetry_.dirty_markets_updated;
            auto& c = cells_[cell];
            const int64_t target_price = DeqmFixed::ComputeMarketPrice1e5(c.base_price_1e5, c.buy_total, c.sell_total);
            const int64_t next_price = DeqmFixed::DampPrice1e5(c.price_1e5, target_price, damping_1e5);
            if (next_price != target_price) {
                // Damped trajectory still in transit toward target_price; schedule next tick.
                dirty_cells_.Set(cell);
            }
            if (next_price == c.price_1e5) {
                return;
            }
            c.price_1e5 = next_price;
            ++price_changes;

            // Derive effective deviation from current damped price relative to base_price_1e5:
            //   dev_eff = clamp(((price_1e5 - base_price_1e5) * kScale) / base_price_1e5, -75000, +75000)
            int64_t new_dev = 0;
            if (c.base_price_1e5 > 0) {
                const int64_t diff = c.price_1e5 - c.base_price_1e5;
                const bool neg = (diff < 0);
                const uint64_t abs_diff = neg ? static_cast<uint64_t>(-diff) : static_cast<uint64_t>(diff);
                const auto res = deqm_detail::MulDivU64(
                    abs_diff, static_cast<uint64_t>(DeqmFixed::kScale), static_cast<uint64_t>(c.base_price_1e5));
                new_dev = neg ? -static_cast<int64_t>(res.q) : static_cast<int64_t>(res.q);
                if (new_dev > DeqmFixed::kMaxPriceDev1e5) new_dev = DeqmFixed::kMaxPriceDev1e5;
                if (new_dev < -DeqmFixed::kMaxPriceDev1e5) new_dev = -DeqmFixed::kMaxPriceDev1e5;
            }
            c.dev_1e5 = new_dev;

            const int64_t new_buy_mult = DeqmFixed::ComputeElasticityMult1e5(new_dev, c.elasticity_1e5, false);
            const int64_t new_sell_mult = DeqmFixed::ComputeElasticityMult1e5(new_dev, c.elasticity_1e5, true);
            const bool buy_changed = (new_buy_mult != c.buy_mult_1e5);
            const bool sell_changed = (new_sell_mult != c.sell_mult_1e5);
            c.buy_mult_1e5 = new_buy_mult;
            c.sell_mult_1e5 = new_sell_mult;

            if (buy_changed || sell_changed) {
                for (uint32_t cid = cell_cluster_head_[cell]; cid != kInvalidId; cid = cluster_cell_next_[cid]) {
                    const auto& meta = clusters_[cid];
                    if (meta.active == 0u) {
                        continue;
                    }
                    if ((meta.is_seller == 0u && buy_changed) || (meta.is_seller != 0u && sell_changed)) {
                        dirty_clusters_.Set(cid);
                    }
                }
            }
        });

        return price_changes;
    }

    // Runs up to max_iters damped Walrasian iterations until exact fixed-point (price_changes == 0).
    // Returns number of iterations executed.
    uint32_t StepEquilibrium(uint32_t max_iters, int64_t damping_1e5 = 50000LL) noexcept {
        uint32_t it = 0u;
        for (; it < max_iters; ++it) {
            const uint32_t changed = StepTick(damping_1e5);
            if (changed == 0u && !dirty_clusters_.Any() && !dirty_cells_.Any()) {
                ++telemetry_.equilibrium_early_stops;
                return it + 1u;
            }
        }
        // Flush any remaining dirty clusters from the final price update so buy/sell ledger is 100% synced.
        dirty_clusters_.ForEachAndClear([this](uint32_t cid) { EvaluateAndEmitCluster(cid); });
        return it;
    }

    [[nodiscard]] const DeqmMarketCell& Cell(uint32_t market_id, uint32_t good_id) const noexcept {
        return cells_[CellIndex(market_id, good_id)];
    }

    [[nodiscard]] const DeqmTelemetry& Telemetry() const noexcept { return telemetry_; }
    void ResetTelemetry() noexcept { telemetry_.Reset(); }

    [[nodiscard]] uint32_t NumMarkets() const noexcept { return num_markets_; }
    [[nodiscard]] uint32_t NumGoods() const noexcept { return num_goods_; }
    [[nodiscard]] uint32_t NumStrata() const noexcept { return num_strata_; }

private:
    [[nodiscard]] inline uint32_t CellIndex(uint32_t m, uint32_t g) const noexcept {
        return m * num_goods_ + g;
    }

    [[nodiscard]] inline uint32_t ClusterIndex(uint32_t m, uint32_t g, uint32_t s, bool is_seller) const noexcept {
        return ((m * num_goods_ + g) * num_strata_ + s) * 2u + (is_seller ? 1u : 0u);
    }

    inline void AttachToColdList(uint32_t pop_id, uint32_t cid) noexcept {
        auto& meta = clusters_[cid];
        const uint32_t old_head = meta.pop_head;
        pop_cluster_[pop_id] = cid;
        pop_is_hot_[pop_id] = 0u;
        pop_prev_[pop_id] = kInvalidId;
        pop_next_[pop_id] = old_head;
        if (old_head != kInvalidId) {
            pop_prev_[old_head] = pop_id;
        }
        meta.pop_head = pop_id;
        ++meta.cold_count;
    }

    inline void AttachToHotList(uint32_t pop_id, uint32_t cid) noexcept {
        auto& meta = clusters_[cid];
        const uint32_t old_head = cluster_hot_head_[cid];
        pop_cluster_[pop_id] = cid;
        pop_is_hot_[pop_id] = 1u;
        pop_prev_[pop_id] = kInvalidId;
        pop_next_[pop_id] = old_head;
        if (old_head != kInvalidId) {
            pop_prev_[old_head] = pop_id;
        }
        cluster_hot_head_[cid] = pop_id;
        ++meta.hot_count;
    }

    inline void DetachFromCurrentList(uint32_t pop_id) noexcept {
        const uint32_t cid = pop_cluster_[pop_id];
        auto& meta = clusters_[cid];
        const uint32_t prev = pop_prev_[pop_id];
        const uint32_t next = pop_next_[pop_id];
        if (prev != kInvalidId) {
            pop_next_[prev] = next;
        } else if (pop_is_hot_[pop_id] != 0u) {
            cluster_hot_head_[cid] = next;
        } else {
            meta.pop_head = next;
        }
        if (next != kInvalidId) {
            pop_prev_[next] = prev;
        }
        if (pop_is_hot_[pop_id] != 0u) {
            --meta.hot_count;
        } else {
            --meta.cold_count;
        }
        pop_prev_[pop_id] = kInvalidId;
        pop_next_[pop_id] = kInvalidId;
        pop_cluster_[pop_id] = kInvalidId;
    }

    // Theorem 1: Exact Rounding-Boundary Witness Certificate evaluation.
    // Returns true and writes exact cold_total iff ALL cold Pops share the exact same
    // quotient shift (k_c + delta_k), guaranteeing 0-LSB bit-exactness in O(1).
    [[nodiscard]] bool TryColdWitnessFastPath(const DeqmClusterMeta& meta, int64_t mult_1e5, int64_t& cold_total) const noexcept {
        if (meta.witness_valid == 0u) {
            return false;
        }
        if (meta.cold_count == 0u) {
            cold_total = 0;
            return true;
        }
        const int64_t dm = mult_1e5 - meta.anchor_mult_1e5;
        if (dm == 0) {
            cold_total = meta.cold_sum_at_anchor;
            return true;
        }

        int64_t base_prod = 0;
        int64_t e1 = 0;
        int64_t e2 = 0;
        if (!deqm_detail::CheckedMulI64(meta.base_unit_u, dm, base_prod) ||
            !deqm_detail::CheckedMulI64(meta.eps_min, dm, e1) ||
            !deqm_detail::CheckedMulI64(meta.eps_max, dm, e2)) {
            return false;
        }

        const int64_t k_c = deqm_detail::FloorDivPos(base_prod, DeqmFixed::kScale);
        const int64_t rho_c = base_prod - k_c * DeqmFixed::kScale; // guaranteed in [0, kScale - 1]
        const int64_t eps_lo = (e1 < e2) ? e1 : e2;
        const int64_t eps_hi = (e1 < e2) ? e2 : e1;

        const int64_t L = meta.r_min + rho_c + eps_lo;
        const int64_t U = meta.r_max + rho_c + eps_hi;
        const int64_t shift_lo = deqm_detail::FloorDivPos(L, DeqmFixed::kScale);
        const int64_t shift_hi = deqm_detail::FloorDivPos(U, DeqmFixed::kScale);
        if (shift_lo != shift_hi) {
            return false; // At least one rounding boundary may be straddled -> exact fallback
        }

        cold_total = meta.cold_sum_at_anchor + static_cast<int64_t>(meta.cold_count) * (k_c + shift_lo);
        return true;
    }

    // Re-anchors the cluster at mult_1e5 in a single pass using incremental sum_u,
    // applies 2x Split/Merge Hysteresis outlier management, and returns exact (cold + hot).
    int64_t ReanchorClusterExact(uint32_t cid, int64_t mult_1e5) noexcept {
        ++telemetry_.clusters_scalar_reanchor;
        auto& meta = clusters_[cid];

        const uint32_t total_pops = meta.cold_count + meta.hot_count;
        if (total_pops == 0u) {
            meta.anchor_mult_1e5 = mult_1e5;
            meta.base_unit_u = 0;
            meta.cold_sum_at_anchor = 0;
            meta.hot_sum_at_last_mult = 0;
            meta.hot_sum_valid = 1u;
            meta.r_min = 0;
            meta.r_max = 0;
            meta.eps_min = 0;
            meta.eps_max = 0;
            meta.witness_valid = 1u;
            meta.active = 0u;
            return 0;
        }

        const int64_t mean_u = meta.sum_u / static_cast<int64_t>(total_pops);
        meta.base_unit_u = mean_u;
        meta.anchor_mult_1e5 = mult_1e5;

        const int64_t ref_u = (mean_u > 0) ? mean_u : 1LL;
        const int64_t split_eps_lim = deqm_detail::MulScaleFloorNonNeg(ref_u, cfg_.split_eps_ratio_1e5);
        const int64_t merge_eps_lim = deqm_detail::MulScaleFloorNonNeg(ref_u, cfg_.merge_eps_ratio_1e5);

        // Evaluate hot list and merge back any Pop meeting the 2x stricter hysteresis band.
        int64_t hot_sum = 0;
        for (uint32_t p = cluster_hot_head_[cid]; p != kInvalidId;) {
            const uint32_t next_p = pop_next_[p];
            const int64_t u = pop_base_u_[p];
            const auto dm = deqm_detail::MulScaleDivModNonNeg(u, mult_1e5);
            const int64_t abs_eps = (u >= mean_u) ? (u - mean_u) : (mean_u - u);
            const bool rem_safe = (dm.r >= cfg_.merge_rem_margin) && (dm.r <= (DeqmFixed::kScale - 1LL - cfg_.merge_rem_margin));
            const bool eps_safe = (abs_eps <= merge_eps_lim);
            if (rem_safe && eps_safe) {
                DetachFromCurrentList(p);
                AttachToColdList(p, cid);
                ++telemetry_.hysteresis_merges;
            } else {
                hot_sum += dm.q;
                ++telemetry_.hot_outliers_evaluated;
            }
            p = next_p;
        }

        // Single pass over cold list: tighten witness bounds and strip boundary-cliff outliers.
        int64_t cold_sum = 0;
        int64_t r_min = DeqmFixed::kScale;
        int64_t r_max = -1;
        int64_t eps_min = (std::numeric_limits<int64_t>::max)();
        int64_t eps_max = (std::numeric_limits<int64_t>::min)();

        for (uint32_t p = meta.pop_head; p != kInvalidId;) {
            const uint32_t next_p = pop_next_[p];
            const int64_t u = pop_base_u_[p];
            const auto dm = deqm_detail::MulScaleDivModNonNeg(u, mult_1e5);
            const int64_t eps = u - mean_u;
            const int64_t abs_eps = (eps < 0) ? -eps : eps;

            const bool near_cliff = (dm.r < cfg_.split_rem_margin) || (dm.r > (DeqmFixed::kScale - 1LL - cfg_.split_rem_margin));
            const bool wide_eps = (abs_eps > split_eps_lim);

            // Never strip strictly uniform Pops (u == mean_u => eps == 0).
            if (eps != 0 && meta.cold_count > cfg_.min_cold_for_strip && (near_cliff || wide_eps)) {
                DetachFromCurrentList(p);
                AttachToHotList(p, cid);
                hot_sum += dm.q;
                ++telemetry_.hysteresis_splits;
                ++telemetry_.hot_outliers_evaluated;
            } else {
                cold_sum += dm.q;
                if (dm.r < r_min) r_min = dm.r;
                if (dm.r > r_max) r_max = dm.r;
                if (eps < eps_min) eps_min = eps;
                if (eps > eps_max) eps_max = eps;
            }
            p = next_p;
        }

        meta.cold_sum_at_anchor = cold_sum;
        meta.hot_sum_at_last_mult = hot_sum;
        meta.hot_sum_valid = 1u;
        if (meta.cold_count > 0u) {
            meta.r_min = r_min;
            meta.r_max = r_max;
            meta.eps_min = eps_min;
            meta.eps_max = eps_max;
        } else {
            meta.r_min = 0;
            meta.r_max = 0;
            meta.eps_min = 0;
            meta.eps_max = 0;
        }
        meta.witness_valid = 1u;
        return cold_sum + hot_sum;
    }

    void EvaluateAndEmitCluster(uint32_t cid) noexcept {
        auto& meta = clusters_[cid];
        const uint32_t cell = CellIndex(meta.market_id, meta.good_id);
        const auto& c = cells_[cell];
        const int64_t mult_1e5 = (meta.is_seller != 0u) ? c.sell_mult_1e5 : c.buy_mult_1e5;

        int64_t new_total = 0;
        if (meta.cold_count == 0u && meta.hot_count == 0u) {
            meta.active = 0u;
            meta.witness_valid = 0u;
            meta.hot_sum_at_last_mult = 0;
            meta.hot_sum_valid = 1u;
            new_total = 0;
        } else {
            int64_t cold_total = 0;
            const bool hot_bloated = (meta.hot_count > 16u) && (meta.hot_count * 2u > meta.cold_count);
            if (!hot_bloated && TryColdWitnessFastPath(meta, mult_1e5, cold_total)) {
                ++telemetry_.clusters_witness_fast;
                int64_t hot_total = 0;
                if (meta.hot_sum_valid != 0u && mult_1e5 == meta.last_evaluated_mult_1e5) {
                    // True O(1) path: neither cold witness nor hot list needs traversal!
                    hot_total = meta.hot_sum_at_last_mult;
                } else {
                    for (uint32_t p = cluster_hot_head_[cid]; p != kInvalidId; p = pop_next_[p]) {
                        hot_total += deqm_detail::MulScaleFloorNonNeg(pop_base_u_[p], mult_1e5);
                        ++telemetry_.hot_outliers_evaluated;
                    }
                    meta.hot_sum_at_last_mult = hot_total;
                    meta.hot_sum_valid = 1u;
                }
                new_total = cold_total + hot_total;
            } else {
                new_total = ReanchorClusterExact(cid, mult_1e5);
            }
        }

        meta.last_evaluated_mult_1e5 = mult_1e5;
        const int64_t delta = new_total - meta.last_emitted_total;
        if (delta != 0) {
            meta.last_emitted_total = new_total;
            if (meta.is_seller != 0u) {
                cells_[cell].sell_total += delta;
            } else {
                cells_[cell].buy_total += delta;
            }
            dirty_cells_.Set(cell);
        }
    }

    Config cfg_{};
    uint32_t num_markets_ = 0;
    uint32_t num_goods_ = 0;
    uint32_t num_strata_ = 0;
    uint32_t max_pops_ = 0;

    std::vector<DeqmMarketCell> cells_;
    std::vector<uint32_t> cell_cluster_head_;
    DeqmDirtyBitset dirty_cells_;

    std::vector<DeqmClusterMeta> clusters_;
    std::vector<uint32_t> cluster_hot_head_;
    std::vector<uint32_t> cluster_cell_next_;
    DeqmDirtyBitset dirty_clusters_;

    // SoA Pop arrays
    std::vector<uint8_t> pop_alive_;
    std::vector<uint8_t> pop_is_hot_;
    std::vector<uint32_t> pop_cluster_;
    std::vector<uint32_t> pop_prev_;
    std::vector<uint32_t> pop_next_;
    std::vector<int64_t> pop_workforce_;
    std::vector<int64_t> pop_coeff_1e5_;
    std::vector<int64_t> pop_base_u_;

    DeqmTelemetry telemetry_{};
};

} // namespace eng::algo
