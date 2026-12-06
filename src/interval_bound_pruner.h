#pragma once
// -----------------------------------------------------------------------------
// algo_core: Exact widened-integer interval bound pruner & bound accumulator.
// Part of the GPL-3.0 algo_core SDK.
// Strictly header-only C++20, Win7-safe, baseline x86-64 safe,
// 100% deterministic & multiplayer-safe, zero floating-point drift, zero UB.
// -----------------------------------------------------------------------------

#include <cstdint>
#include <limits>
#include <type_traits>

#ifndef ALGO_CORE_FORCEINLINE
#if defined(_MSC_VER)
#define ALGO_CORE_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define ALGO_CORE_FORCEINLINE inline __attribute__((always_inline))
#else
#define ALGO_CORE_FORCEINLINE inline
#endif
#endif

namespace algo {

// -----------------------------------------------------------------------------
// WideInt128
// Portable, UB-free, constexpr 128-bit signed integer value represented as
// `hi * 2^64 + lo` (with `lo` in [0, 2^64 - 1]). Eliminates all int64_t
// addition overflow/wraparound hazards when comparing `a + b` against `t`.
// -----------------------------------------------------------------------------
struct WideInt128 {
    int64_t  hi = 0;
    uint64_t lo = 0u;

    [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr WideInt128 FromInt64(int64_t v) noexcept {
        return WideInt128{(v < 0) ? -1LL : 0LL, static_cast<uint64_t>(v)};
    }

    [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr WideInt128 Add(int64_t a, int64_t b) noexcept {
        const uint64_t a_lo  = static_cast<uint64_t>(a);
        const uint64_t b_lo  = static_cast<uint64_t>(b);
        const uint64_t sum   = a_lo + b_lo;
        const int64_t  carry = (sum < a_lo) ? 1LL : 0LL;
        const int64_t  hi_v  = ((a < 0) ? -1LL : 0LL) + ((b < 0) ? -1LL : 0LL) + carry;
        return WideInt128{hi_v, sum};
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool AddInt64Checked(int64_t v) noexcept {
        const uint64_t v_lo     = static_cast<uint64_t>(v);
        const uint64_t new_lo   = lo + v_lo;
        const int64_t  carry    = (new_lo < lo) ? 1LL : 0LL;
        const int64_t  v_hi     = (v < 0) ? -1LL : 0LL;
        const int64_t  hi_delta = v_hi + carry; // Always in {-1, 0, +1}
        if ((hi_delta > 0 && hi == (std::numeric_limits<int64_t>::max)()) ||
            (hi_delta < 0 && hi == (std::numeric_limits<int64_t>::min)())) {
            return false;
        }
        hi += hi_delta;
        lo = new_lo;
        return true;
    }

    ALGO_CORE_FORCEINLINE constexpr void AddInt64(int64_t v) noexcept {
        (void)AddInt64Checked(v);
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool FitsInt64() const noexcept {
        if (hi == 0) {
            return lo <= static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
        }
        if (hi == -1) {
            return lo >= static_cast<uint64_t>((std::numeric_limits<int64_t>::min)());
        }
        return false;
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE constexpr int64_t ClampToInt64() const noexcept {
        if (hi > 0 || (hi == 0 && lo > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()))) {
            return (std::numeric_limits<int64_t>::max)();
        }
        if (hi < -1 || (hi == -1 && lo < static_cast<uint64_t>((std::numeric_limits<int64_t>::min)()))) {
            return (std::numeric_limits<int64_t>::min)();
        }
        return static_cast<int64_t>(lo);
    }
};

[[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool operator==(
    const WideInt128& a, const WideInt128& b) noexcept {
    return a.hi == b.hi && a.lo == b.lo;
}

[[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool operator!=(
    const WideInt128& a, const WideInt128& b) noexcept {
    return !(a == b);
}

[[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool operator<(
    const WideInt128& a, const WideInt128& b) noexcept {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}

[[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool operator<=(
    const WideInt128& a, const WideInt128& b) noexcept {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo <= b.lo);
}

[[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool operator>(
    const WideInt128& a, const WideInt128& b) noexcept {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}

[[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool operator>=(
    const WideInt128& a, const WideInt128& b) noexcept {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo >= b.lo);
}

// -----------------------------------------------------------------------------
// PruneDecision & BoundInterval
// -----------------------------------------------------------------------------
enum class PruneDecision : uint8_t {
    AcceptExact  = 0u,
    RejectExact  = 1u,
    NeedFullEval = 2u,
};

struct BoundInterval {
    int64_t min_delta = 0;
    int64_t max_delta = 0;

    [[nodiscard]] static constexpr BoundInterval Exact(int64_t delta) noexcept {
        return BoundInterval{delta, delta};
    }

    [[nodiscard]] static constexpr BoundInterval Unbounded() noexcept {
        return BoundInterval{
            (std::numeric_limits<int64_t>::min)(),
            (std::numeric_limits<int64_t>::max)()};
    }

    [[nodiscard]] static constexpr BoundInterval Invalid() noexcept {
        return BoundInterval{
            (std::numeric_limits<int64_t>::max)(),
            (std::numeric_limits<int64_t>::min)()};
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool is_valid() const noexcept {
        return min_delta <= max_delta;
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool contains(int64_t value) const noexcept {
        return is_valid() && value >= min_delta && value <= max_delta;
    }
};

// -----------------------------------------------------------------------------
// BoundAccumulator
// Safely composes multiple additive [min, max] interval terms in exact 128-bit
// signed arithmetic so intermediate excursions past INT64_MAX/INT64_MIN never
// wrap or lose precision.
// -----------------------------------------------------------------------------
class BoundAccumulator {
    WideInt128 min_sum_{0, 0u};
    WideInt128 max_sum_{0, 0u};
    bool       valid_{true};

public:
    constexpr BoundAccumulator() noexcept = default;

    explicit constexpr BoundAccumulator(BoundInterval initial) noexcept {
        add(initial);
    }

    ALGO_CORE_FORCEINLINE constexpr void reset() noexcept {
        min_sum_ = WideInt128{0, 0u};
        max_sum_ = WideInt128{0, 0u};
        valid_   = true;
    }

    ALGO_CORE_FORCEINLINE constexpr void add(BoundInterval term) noexcept {
        if (!valid_ || !term.is_valid()) {
            valid_ = false;
            return;
        }
        if (!min_sum_.AddInt64Checked(term.min_delta) ||
            !max_sum_.AddInt64Checked(term.max_delta)) {
            valid_ = false;
        }
    }

    ALGO_CORE_FORCEINLINE constexpr void add(int64_t min_delta, int64_t max_delta) noexcept {
        add(BoundInterval{min_delta, max_delta});
    }

    ALGO_CORE_FORCEINLINE constexpr void add_exact(int64_t exact_delta) noexcept {
        if (!valid_) {
            return;
        }
        if (!min_sum_.AddInt64Checked(exact_delta) ||
            !max_sum_.AddInt64Checked(exact_delta)) {
            valid_ = false;
        }
    }

    ALGO_CORE_FORCEINLINE constexpr void add_non_negative(int64_t max_delta) noexcept {
        add(BoundInterval{0, max_delta});
    }

    ALGO_CORE_FORCEINLINE constexpr void add_non_positive(int64_t min_delta) noexcept {
        add(BoundInterval{min_delta, 0});
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool is_valid() const noexcept {
        return valid_;
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool saturated() const noexcept {
        return !min_sum_.FitsInt64() || !max_sum_.FitsInt64();
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE constexpr WideInt128 min_wide() const noexcept {
        return min_sum_;
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE constexpr WideInt128 max_wide() const noexcept {
        return max_sum_;
    }

    // Returns the accumulated interval clamped safely to [INT64_MIN, INT64_MAX]
    // when it intersects [INT64_MIN, INT64_MAX], or BoundInterval::Invalid() if
    // an invalid term / 128-bit overflow occurred OR the accumulated range is
    // completely disjoint from int64_t (forcing NeedFullEval instead of
    // fabricating a clamped point interval).
    [[nodiscard]] ALGO_CORE_FORCEINLINE constexpr BoundInterval interval() const noexcept {
        if (!valid_ ||
            min_sum_ > WideInt128::FromInt64((std::numeric_limits<int64_t>::max)()) ||
            max_sum_ < WideInt128::FromInt64((std::numeric_limits<int64_t>::min)())) {
            return BoundInterval::Invalid();
        }
        return BoundInterval{min_sum_.ClampToInt64(), max_sum_.ClampToInt64()};
    }
};

// -----------------------------------------------------------------------------
// IntervalBoundPruner
//
// Exact integer/fixed-point bound pruner for additive scoring functions:
//   S = cheap_score + expensive_score
// where `expensive_score` is proven to lie in the closed interval
// `[exp_bounds.min_delta, exp_bounds.max_delta]`.
//
// All comparisons are evaluated in exact 128-bit mathematical integer
// arithmetic (zero overflow, zero floating-point drift). If `exp_bounds` is
// inverted (`min_delta > max_delta`), evaluation fails safe to `NeedFullEval`.
// -----------------------------------------------------------------------------
struct IntervalBoundPrunerStats {
    uint64_t pruned_accept     = 0u;
    uint64_t pruned_reject     = 0u;
    uint64_t full_evals        = 0u;
    uint64_t verify_mismatches = 0u;
};

class IntervalBoundPruner {
    IntervalBoundPrunerStats stats_{};

public:
    using Stats = IntervalBoundPrunerStats;

    IntervalBoundPruner() noexcept = default;

    [[nodiscard]] ALGO_CORE_FORCEINLINE const Stats& stats() const noexcept { return stats_; }

    void reset_stats() noexcept {
        stats_ = Stats{};
    }

    // S >= threshold
    [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr PruneDecision evaluate_ge(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold) noexcept {
        if (!exp_bounds.is_valid()) {
            return PruneDecision::NeedFullEval;
        }
        const WideInt128 thresh = WideInt128::FromInt64(threshold);
        if (WideInt128::Add(cheap_score, exp_bounds.min_delta) >= thresh) {
            return PruneDecision::AcceptExact;
        }
        if (WideInt128::Add(cheap_score, exp_bounds.max_delta) < thresh) {
            return PruneDecision::RejectExact;
        }
        return PruneDecision::NeedFullEval;
    }

    // S > threshold
    [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr PruneDecision evaluate_gt(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold) noexcept {
        if (!exp_bounds.is_valid()) {
            return PruneDecision::NeedFullEval;
        }
        const WideInt128 thresh = WideInt128::FromInt64(threshold);
        if (WideInt128::Add(cheap_score, exp_bounds.min_delta) > thresh) {
            return PruneDecision::AcceptExact;
        }
        if (WideInt128::Add(cheap_score, exp_bounds.max_delta) <= thresh) {
            return PruneDecision::RejectExact;
        }
        return PruneDecision::NeedFullEval;
    }

    // S <= threshold
    [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr PruneDecision evaluate_le(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold) noexcept {
        if (!exp_bounds.is_valid()) {
            return PruneDecision::NeedFullEval;
        }
        const WideInt128 thresh = WideInt128::FromInt64(threshold);
        if (WideInt128::Add(cheap_score, exp_bounds.max_delta) <= thresh) {
            return PruneDecision::AcceptExact;
        }
        if (WideInt128::Add(cheap_score, exp_bounds.min_delta) > thresh) {
            return PruneDecision::RejectExact;
        }
        return PruneDecision::NeedFullEval;
    }

    // S < threshold
    [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr PruneDecision evaluate_lt(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold) noexcept {
        if (!exp_bounds.is_valid()) {
            return PruneDecision::NeedFullEval;
        }
        const WideInt128 thresh = WideInt128::FromInt64(threshold);
        if (WideInt128::Add(cheap_score, exp_bounds.max_delta) < thresh) {
            return PruneDecision::AcceptExact;
        }
        if (WideInt128::Add(cheap_score, exp_bounds.min_delta) >= thresh) {
            return PruneDecision::RejectExact;
        }
        return PruneDecision::NeedFullEval;
    }

    // Fast pruned execution: calls `full_eval_fn()` ONLY when NeedFullEval.
    template <typename FullEvalFn>
    [[nodiscard]] ALGO_CORE_FORCEINLINE bool decide_ge(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold,
        FullEvalFn&& full_eval_fn) {
        static_assert(std::is_invocable_r_v<int64_t, FullEvalFn&>,
                      "full_eval_fn must be invocable as int64_t()");
        const PruneDecision d = evaluate_ge(cheap_score, exp_bounds, threshold);
        if (d == PruneDecision::AcceptExact) {
            ++stats_.pruned_accept;
            return true;
        }
        if (d == PruneDecision::RejectExact) {
            ++stats_.pruned_reject;
            return false;
        }
        ++stats_.full_evals;
        const int64_t exact_exp = static_cast<int64_t>(full_eval_fn());
        return WideInt128::Add(cheap_score, exact_exp) >= WideInt128::FromInt64(threshold);
    }

    template <typename FullEvalFn>
    [[nodiscard]] ALGO_CORE_FORCEINLINE bool decide_gt(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold,
        FullEvalFn&& full_eval_fn) {
        static_assert(std::is_invocable_r_v<int64_t, FullEvalFn&>,
                      "full_eval_fn must be invocable as int64_t()");
        const PruneDecision d = evaluate_gt(cheap_score, exp_bounds, threshold);
        if (d == PruneDecision::AcceptExact) {
            ++stats_.pruned_accept;
            return true;
        }
        if (d == PruneDecision::RejectExact) {
            ++stats_.pruned_reject;
            return false;
        }
        ++stats_.full_evals;
        const int64_t exact_exp = static_cast<int64_t>(full_eval_fn());
        return WideInt128::Add(cheap_score, exact_exp) > WideInt128::FromInt64(threshold);
    }

    template <typename FullEvalFn>
    [[nodiscard]] ALGO_CORE_FORCEINLINE bool decide_le(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold,
        FullEvalFn&& full_eval_fn) {
        static_assert(std::is_invocable_r_v<int64_t, FullEvalFn&>,
                      "full_eval_fn must be invocable as int64_t()");
        const PruneDecision d = evaluate_le(cheap_score, exp_bounds, threshold);
        if (d == PruneDecision::AcceptExact) {
            ++stats_.pruned_accept;
            return true;
        }
        if (d == PruneDecision::RejectExact) {
            ++stats_.pruned_reject;
            return false;
        }
        ++stats_.full_evals;
        const int64_t exact_exp = static_cast<int64_t>(full_eval_fn());
        return WideInt128::Add(cheap_score, exact_exp) <= WideInt128::FromInt64(threshold);
    }

    template <typename FullEvalFn>
    [[nodiscard]] ALGO_CORE_FORCEINLINE bool decide_lt(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold,
        FullEvalFn&& full_eval_fn) {
        static_assert(std::is_invocable_r_v<int64_t, FullEvalFn&>,
                      "full_eval_fn must be invocable as int64_t()");
        const PruneDecision d = evaluate_lt(cheap_score, exp_bounds, threshold);
        if (d == PruneDecision::AcceptExact) {
            ++stats_.pruned_accept;
            return true;
        }
        if (d == PruneDecision::RejectExact) {
            ++stats_.pruned_reject;
            return false;
        }
        ++stats_.full_evals;
        const int64_t exact_exp = static_cast<int64_t>(full_eval_fn());
        return WideInt128::Add(cheap_score, exact_exp) < WideInt128::FromInt64(threshold);
    }

    // Double-blind audit verifiers: ALWAYS execute `full_eval_fn()`, record
    // pruning telemetry, verify both interval containment and bit-for-bit
    // decision equivalence against the exact widened sum, increment
    // `stats_.verify_mismatches` on any violation, and return the exact result.
    template <typename FullEvalFn>
    [[nodiscard]] bool decide_ge_verified(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold,
        FullEvalFn&& full_eval_fn) {
        static_assert(std::is_invocable_r_v<int64_t, FullEvalFn&>,
                      "full_eval_fn must be invocable as int64_t()");
        const PruneDecision d = evaluate_ge(cheap_score, exp_bounds, threshold);
        record_decision(d);
        const int64_t exact_exp = static_cast<int64_t>(full_eval_fn());
        const bool exact_res =
            WideInt128::Add(cheap_score, exact_exp) >= WideInt128::FromInt64(threshold);
        audit_result(d, exp_bounds, exact_exp, exact_res);
        return exact_res;
    }

    template <typename FullEvalFn>
    [[nodiscard]] bool decide_gt_verified(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold,
        FullEvalFn&& full_eval_fn) {
        static_assert(std::is_invocable_r_v<int64_t, FullEvalFn&>,
                      "full_eval_fn must be invocable as int64_t()");
        const PruneDecision d = evaluate_gt(cheap_score, exp_bounds, threshold);
        record_decision(d);
        const int64_t exact_exp = static_cast<int64_t>(full_eval_fn());
        const bool exact_res =
            WideInt128::Add(cheap_score, exact_exp) > WideInt128::FromInt64(threshold);
        audit_result(d, exp_bounds, exact_exp, exact_res);
        return exact_res;
    }

    template <typename FullEvalFn>
    [[nodiscard]] bool decide_le_verified(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold,
        FullEvalFn&& full_eval_fn) {
        static_assert(std::is_invocable_r_v<int64_t, FullEvalFn&>,
                      "full_eval_fn must be invocable as int64_t()");
        const PruneDecision d = evaluate_le(cheap_score, exp_bounds, threshold);
        record_decision(d);
        const int64_t exact_exp = static_cast<int64_t>(full_eval_fn());
        const bool exact_res =
            WideInt128::Add(cheap_score, exact_exp) <= WideInt128::FromInt64(threshold);
        audit_result(d, exp_bounds, exact_exp, exact_res);
        return exact_res;
    }

    template <typename FullEvalFn>
    [[nodiscard]] bool decide_lt_verified(
        int64_t cheap_score, BoundInterval exp_bounds, int64_t threshold,
        FullEvalFn&& full_eval_fn) {
        static_assert(std::is_invocable_r_v<int64_t, FullEvalFn&>,
                      "full_eval_fn must be invocable as int64_t()");
        const PruneDecision d = evaluate_lt(cheap_score, exp_bounds, threshold);
        record_decision(d);
        const int64_t exact_exp = static_cast<int64_t>(full_eval_fn());
        const bool exact_res =
            WideInt128::Add(cheap_score, exact_exp) < WideInt128::FromInt64(threshold);
        audit_result(d, exp_bounds, exact_exp, exact_res);
        return exact_res;
    }

private:
    ALGO_CORE_FORCEINLINE void record_decision(PruneDecision d) noexcept {
        if (d == PruneDecision::AcceptExact) {
            ++stats_.pruned_accept;
        } else if (d == PruneDecision::RejectExact) {
            ++stats_.pruned_reject;
        } else {
            ++stats_.full_evals;
        }
    }

    ALGO_CORE_FORCEINLINE void audit_result(
        PruneDecision d, BoundInterval exp_bounds, int64_t exact_exp, bool exact_res) noexcept {
        const bool decision_mismatch =
            (d == PruneDecision::AcceptExact && !exact_res) ||
            (d == PruneDecision::RejectExact && exact_res);
        if (decision_mismatch || !exp_bounds.contains(exact_exp)) [[unlikely]] {
            ++stats_.verify_mismatches;
        }
    }
};

// Compile-time sanity checks on extreme int64_t boundaries.
static_assert(
    IntervalBoundPruner::evaluate_ge(
        (std::numeric_limits<int64_t>::max)(), BoundInterval{1, 10},
        (std::numeric_limits<int64_t>::max)()) == PruneDecision::AcceptExact);
static_assert(
    IntervalBoundPruner::evaluate_gt(
        (std::numeric_limits<int64_t>::max)(), BoundInterval{1, 10},
        (std::numeric_limits<int64_t>::max)()) == PruneDecision::AcceptExact);
static_assert(
    IntervalBoundPruner::evaluate_ge(
        (std::numeric_limits<int64_t>::min)(), BoundInterval{-10, -1},
        (std::numeric_limits<int64_t>::min)()) == PruneDecision::RejectExact);
static_assert(
    IntervalBoundPruner::evaluate_lt(
        (std::numeric_limits<int64_t>::min)(), BoundInterval{-10, -1},
        (std::numeric_limits<int64_t>::min)()) == PruneDecision::AcceptExact);
static_assert(
    IntervalBoundPruner::evaluate_ge(
        100, BoundInterval::Invalid(), 50) == PruneDecision::NeedFullEval);

} // namespace algo

namespace eng::algo {
using ::algo::WideInt128;
using ::algo::PruneDecision;
using ::algo::BoundInterval;
using ::algo::BoundAccumulator;
using ::algo::IntervalBoundPrunerStats;
using ::algo::IntervalBoundPruner;
} // namespace eng::algo
