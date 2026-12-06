#pragma once
// -----------------------------------------------------------------------------
// algo_core: Deterministic epoch-stamped path/distance memoization cache and
// exact integer / fixed-point Euclidean grid distance accelerator.
// Part of the GPL-3.0 algo_core SDK.
// Strictly header-only C++20, Win7-safe, baseline x86-64 safe,
// 100% deterministic & multiplayer-safe, zero heap allocation in hot paths.
// -----------------------------------------------------------------------------

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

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
// DefaultPathMemoHasher<KeyT>
// Deterministic, stdlib-independent 64-bit mixer for integral, enum, pointer,
// and padding-free trivially-copyable POD keys.
// -----------------------------------------------------------------------------
template <typename KeyT>
struct DefaultPathMemoHasher {
    [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr uint64_t Mix64(uint64_t x) noexcept {
        x ^= x >> 30u;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27u;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31u;
        return x;
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE uint64_t operator()(const KeyT& key) const noexcept {
        if constexpr (std::is_integral_v<KeyT>) {
            return Mix64(static_cast<uint64_t>(key));
        } else if constexpr (std::is_enum_v<KeyT>) {
            using UnderlyingT = std::underlying_type_t<KeyT>;
            return Mix64(static_cast<uint64_t>(static_cast<UnderlyingT>(key)));
        } else if constexpr (std::is_pointer_v<KeyT>) {
            return Mix64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(key)));
        } else {
            static_assert(
                std::has_unique_object_representations_v<KeyT>,
                "DefaultPathMemoHasher requires an integral, enum, pointer, or padding-free "
                "trivially-copyable KeyT; supply a custom deterministic Hasher for other types.");
            unsigned char bytes[sizeof(KeyT)]{};
            std::memcpy(bytes, &key, sizeof(KeyT));
            uint64_t h = 0xCBF29CE484222325ULL;
            for (size_t i = 0u; i < sizeof(KeyT); ++i) {
                h ^= static_cast<uint64_t>(bytes[i]);
                h *= 0x100000001B3ULL;
            }
            return Mix64(h);
        }
    }
};

template <typename ValT>
struct DefaultPathMemoEqual {
    [[nodiscard]] ALGO_CORE_FORCEINLINE bool operator()(
        const ValT& a, const ValT& b) const noexcept {
        if constexpr (requires(const ValT& x, const ValT& y) {
                          { x == y } -> std::convertible_to<bool>;
                      }) {
            return static_cast<bool>(a == b);
        } else {
            static_assert(
                std::has_unique_object_representations_v<ValT>,
                "DefaultPathMemoEqual requires operator==, a custom EqFn, or a ValT with "
                "unique object representations (no padding or floating-point members).");
            return std::memcmp(&a, &b, sizeof(ValT)) == 0;
        }
    }
};

struct PathMemoCacheStats {
    uint64_t hits              = 0u;
    uint64_t misses            = 0u;
    uint64_t evictions         = 0u;
    uint64_t invalidations     = 0u;
    uint64_t verify_checks     = 0u;
    uint64_t verify_mismatches = 0u;
};

// -----------------------------------------------------------------------------
// PathMemoCache<KeyT, ValT, Capacity, EpochT, Hasher>
//
// Zero-heap fixed power-of-2 direct-mapped memoization table with O(1) epoch
// invalidation (clearing the table cleanly on EpochT wraparound to 0) and a
// built-in double-blind equivalence verifier (`lookup_or_compute_verified`).
// -----------------------------------------------------------------------------
template <
    typename KeyT,
    typename ValT,
    size_t Capacity = 4096u,
    typename EpochT = uint32_t,
    typename Hasher = DefaultPathMemoHasher<KeyT>>
class PathMemoCache {
    static_assert(Capacity >= 1u && (Capacity & (Capacity - 1u)) == 0u,
                  "PathMemoCache Capacity must be a power of 2 >= 1");
    static_assert(std::is_unsigned_v<EpochT> && !std::is_same_v<EpochT, bool>,
                  "PathMemoCache EpochT must be an unsigned integer type (not bool)");
    static_assert(std::is_default_constructible_v<KeyT> && std::is_copy_assignable_v<KeyT>,
                  "PathMemoCache KeyT must be default-constructible and copy-assignable");
    static_assert(std::is_default_constructible_v<ValT> && std::is_copy_assignable_v<ValT>,
                  "PathMemoCache ValT must be default-constructible and copy-assignable");

    static constexpr size_t kMask = Capacity - 1u;

    struct Slot {
        KeyT    key{};
        ValT    value{};
        EpochT  epoch{0u};
        uint8_t occupied{0u};
    };

    static constexpr bool kNothrowHash =
        std::is_nothrow_invocable_v<const Hasher&, const KeyT&>;
    static constexpr bool kNothrowKeyEq =
        noexcept(std::declval<const KeyT&>() == std::declval<const KeyT&>());
    static constexpr bool kNothrowClear =
        std::is_trivially_copyable_v<Slot> ||
        (std::is_nothrow_default_constructible_v<Slot> &&
         std::is_nothrow_assignable_v<Slot&, Slot>);
    static constexpr bool kNothrowStore =
        std::is_nothrow_copy_assignable_v<KeyT> &&
        std::is_nothrow_copy_assignable_v<ValT>;

    Slot               slots_[Capacity]{};
    EpochT             epoch_{1u};
    PathMemoCacheStats stats_{};
    Hasher             hasher_{};

    [[nodiscard]] ALGO_CORE_FORCEINLINE size_t slot_index(
        const KeyT& key) const noexcept(kNothrowHash) {
        return static_cast<size_t>(hasher_(key)) & kMask;
    }

    ALGO_CORE_FORCEINLINE void clear_table_only() noexcept(kNothrowClear) {
        if constexpr (std::is_trivially_copyable_v<Slot>) {
            std::memset(slots_, 0, sizeof(slots_));
        } else {
            for (size_t i = 0u; i < Capacity; ++i) {
                slots_[i] = Slot{};
            }
        }
    }

    ALGO_CORE_FORCEINLINE void store_slot(
        Slot& slot, const KeyT& key, const ValT& value) noexcept(kNothrowStore) {
        slot.occupied = 0u;
        slot.key      = key;
        slot.value    = value;
        slot.epoch    = epoch_;
        slot.occupied = 1u;
    }

    template <typename ComputeFn>
    static ALGO_CORE_FORCEINLINE ValT invoke_compute(ComputeFn& compute_fn, const KeyT& key) {
        if constexpr (std::is_invocable_r_v<ValT, ComputeFn&, const KeyT&>) {
            return static_cast<ValT>(compute_fn(key));
        } else {
            static_assert(
                std::is_invocable_r_v<ValT, ComputeFn&>,
                "PathMemoCache compute_fn must be invocable as ValT() or ValT(const KeyT&)");
            return static_cast<ValT>(compute_fn());
        }
    }

public:
    using key_type    = KeyT;
    using value_type  = ValT;
    using epoch_type  = EpochT;
    using hasher_type = Hasher;
    using Stats       = PathMemoCacheStats;

    static constexpr size_t kCapacity = Capacity;

    PathMemoCache() noexcept(
        std::is_nothrow_default_constructible_v<Slot> &&
        std::is_nothrow_default_constructible_v<Hasher>) = default;

    explicit PathMemoCache(Hasher hasher) noexcept(
        std::is_nothrow_default_constructible_v<Slot> &&
        std::is_nothrow_move_constructible_v<Hasher>)
        : hasher_(std::move(hasher)) {}

    [[nodiscard]] static constexpr size_t capacity() noexcept { return Capacity; }
    [[nodiscard]] ALGO_CORE_FORCEINLINE EpochT current_epoch() const noexcept { return epoch_; }
    [[nodiscard]] ALGO_CORE_FORCEINLINE const Stats& stats() const noexcept { return stats_; }

    void reset_stats() noexcept {
        stats_ = Stats{};
    }

    // O(1) global invalidation. Clears the table on wraparound to 0 and restarts at epoch 1.
    ALGO_CORE_FORCEINLINE void bump_epoch() noexcept(kNothrowClear) {
        ++stats_.invalidations;
        epoch_ = static_cast<EpochT>(epoch_ + static_cast<EpochT>(1u));
        if (epoch_ == static_cast<EpochT>(0u)) [[unlikely]] {
            clear_table_only();
            epoch_ = static_cast<EpochT>(1u);
        }
    }

    // O(1) targeted invalidation for a single key.
    ALGO_CORE_FORCEINLINE bool invalidate_key(
        const KeyT& key) noexcept(kNothrowHash && kNothrowKeyEq) {
        Slot& slot = slots_[slot_index(key)];
        if (slot.occupied != 0u && slot.epoch == epoch_ && slot.key == key) {
            slot.occupied = 0u;
            slot.epoch    = static_cast<EpochT>(0u);
            ++stats_.invalidations;
            return true;
        }
        return false;
    }

    // Clears all table slots and resets epoch to 1. Preserves accumulated Stats.
    void clear() noexcept(kNothrowClear) {
        clear_table_only();
        epoch_ = static_cast<EpochT>(1u);
        ++stats_.invalidations;
    }

    // Non-mutating lookup; returns true and populates `out` on hit.
    [[nodiscard]] ALGO_CORE_FORCEINLINE bool try_get(
        const KeyT& key, ValT& out) noexcept(kNothrowHash && kNothrowKeyEq &&
                                             std::is_nothrow_copy_assignable_v<ValT>) {
        const Slot& slot = slots_[slot_index(key)];
        if (slot.occupied != 0u && slot.epoch == epoch_ && slot.key == key) {
            out = slot.value;
            ++stats_.hits;
            return true;
        }
        return false;
    }

    // Explicit insert/overwrite for the current epoch.
    ALGO_CORE_FORCEINLINE void put(
        const KeyT& key, const ValT& value) noexcept(kNothrowHash && kNothrowKeyEq &&
                                                     kNothrowStore) {
        Slot& slot = slots_[slot_index(key)];
        if (slot.occupied != 0u && slot.epoch == epoch_ && !(slot.key == key)) {
            ++stats_.evictions;
        }
        store_slot(slot, key, value);
    }

    // Fast memoized lookup: computes and caches `compute_fn` only on miss.
    template <typename ComputeFn>
    [[nodiscard]] ALGO_CORE_FORCEINLINE ValT lookup_or_compute(
        const KeyT& key, ComputeFn&& compute_fn) {
        Slot& slot = slots_[slot_index(key)];
        if (slot.occupied != 0u && slot.epoch == epoch_ && slot.key == key) {
            ++stats_.hits;
            return slot.value;
        }
        if (slot.occupied != 0u && slot.epoch == epoch_) {
            ++stats_.evictions;
        }
        ++stats_.misses;
        ValT computed = invoke_compute(compute_fn, key);
        store_slot(slot, key, computed);
        return computed;
    }

    // Double-blind equivalence verifier for CI / debug audits:
    // Computes the reference value on every call, checks any cached hit for
    // bit-exact equality, increments `stats_.verify_mismatches` and repairs the
    // slot on any stale/unequal entry, and always returns the reference value.
    template <typename ComputeFn, typename EqFn = DefaultPathMemoEqual<ValT>>
    [[nodiscard]] ValT lookup_or_compute_verified(
        const KeyT& key, ComputeFn&& compute_fn, EqFn&& eq = EqFn{}) {
        Slot& slot = slots_[slot_index(key)];
        const bool is_hit = (slot.occupied != 0u && slot.epoch == epoch_ && slot.key == key);
        ValT expected = invoke_compute(compute_fn, key);
        if (is_hit) {
            ++stats_.hits;
            ++stats_.verify_checks;
            if (!static_cast<bool>(eq(slot.value, expected))) [[unlikely]] {
                ++stats_.verify_mismatches;
                store_slot(slot, key, expected);
            }
            return expected;
        }
        if (slot.occupied != 0u && slot.epoch == epoch_) {
            ++stats_.evictions;
        }
        ++stats_.misses;
        store_slot(slot, key, expected);
        return expected;
    }
};

// -----------------------------------------------------------------------------
// ExactGridDistance
//
// 100% cross-CPU / cross-compiler deterministic integer distance primitives:
// - Zero floating-point arithmetic, zero `std::sqrt` rounding variance.
// - Overflow-safe 64-bit squared distance (`dist_sq_i64`).
// - Bit-exact 64-bit integer square root (`isqrt64`) across all `uint64_t`.
// - Exact fixed-point 1e3 Euclidean distance (`dist_fixed_1e3`) scaled by 1000
//   using a single `isqrt64(1000000 * dist_sq)` on the hot path and an exact
//   widened 128-bit integer square root fallback for extreme coordinates.
// -----------------------------------------------------------------------------
struct ExactGridDistance {
    struct WideUint128 {
        uint64_t hi = 0u;
        uint64_t lo = 0u;

        [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr WideUint128 Mul64(
            uint64_t a, uint64_t b) noexcept {
            const uint64_t a_lo = a & 0xFFFFFFFFULL;
            const uint64_t a_hi = a >> 32u;
            const uint64_t b_lo = b & 0xFFFFFFFFULL;
            const uint64_t b_hi = b >> 32u;

            const uint64_t p0 = a_lo * b_lo;
            const uint64_t p1 = a_lo * b_hi;
            const uint64_t p2 = a_hi * b_lo;
            const uint64_t p3 = a_hi * b_hi;

            const uint64_t mid = (p0 >> 32u) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
            const uint64_t lo_out = (p0 & 0xFFFFFFFFULL) | (mid << 32u);
            const uint64_t hi_out = p3 + (p1 >> 32u) + (p2 >> 32u) + (mid >> 32u);
            return WideUint128{hi_out, lo_out};
        }

        [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr bool AddChecked(
            WideUint128 a, WideUint128 b, WideUint128& out) noexcept {
            const uint64_t lo_sum = a.lo + b.lo;
            const uint64_t carry  = (lo_sum < a.lo) ? 1u : 0u;
            if (a.hi > (std::numeric_limits<uint64_t>::max)() - b.hi) {
                return false;
            }
            const uint64_t hi_partial = a.hi + b.hi;
            if (hi_partial > (std::numeric_limits<uint64_t>::max)() - carry) {
                return false;
            }
            out = WideUint128{hi_partial + carry, lo_sum};
            return true;
        }

        [[nodiscard]] ALGO_CORE_FORCEINLINE constexpr bool operator<=(
            const WideUint128& rhs) const noexcept {
            return (hi < rhs.hi) || (hi == rhs.hi && lo <= rhs.lo);
        }
    };

    // Unsigned magnitude |a - b| with zero signed-overflow UB across [INT64_MIN, INT64_MAX].
    [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr uint64_t abs_diff_i64(
        int64_t a, int64_t b) noexcept {
        return (a >= b)
            ? (static_cast<uint64_t>(a) - static_cast<uint64_t>(b))
            : (static_cast<uint64_t>(b) - static_cast<uint64_t>(a));
    }

    // Overflow-safe 64-bit squared Euclidean distance; saturates to UINT64_MAX if
    // (x1 - x2)^2 + (y1 - y2)^2 exceeds UINT64_MAX.
    [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr uint64_t dist_sq_i64(
        int64_t x1, int64_t y1, int64_t x2, int64_t y2) noexcept {
        const uint64_t dx = abs_diff_i64(x1, x2);
        const uint64_t dy = abs_diff_i64(y1, y2);
        if (dx > 0xFFFFFFFFULL || dy > 0xFFFFFFFFULL) {
            return (std::numeric_limits<uint64_t>::max)();
        }
        const uint64_t dx2 = dx * dx;
        const uint64_t dy2 = dy * dy;
        if (dx2 > (std::numeric_limits<uint64_t>::max)() - dy2) {
            return (std::numeric_limits<uint64_t>::max)();
        }
        return dx2 + dy2;
    }

    // Bit-exact integer floor(sqrt(n)) across the entire uint64_t range [0, UINT64_MAX].
    // Zero floating-point instructions; identical across x86, ARM, MSVC, GCC, and Clang.
    [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr uint64_t isqrt64(uint64_t n) noexcept {
        if (n < 2u) {
            return n;
        }
        const unsigned top_bit = (63u - static_cast<unsigned>(std::countl_zero(n))) & ~1u;
        uint64_t bit = uint64_t{1u} << top_bit;
        uint64_t res = 0u;
        while (bit != 0u) {
            const uint64_t trial = res + bit;
            if (n >= trial) {
                n -= trial;
                res = (res >> 1u) + bit;
            } else {
                res >>= 1u;
            }
            bit >>= 2u;
        }
        return res;
    }

    // Bit-exact integer floor(sqrt(n)) for any 128-bit unsigned integer.
    [[nodiscard]] static constexpr uint64_t isqrt128(WideUint128 n) noexcept {
        if (n.hi == 0u) {
            return isqrt64(n.lo);
        }
        uint64_t res = 0u;
        for (int bit = 63; bit >= 0; --bit) {
            const uint64_t cand = res | (uint64_t{1u} << static_cast<unsigned>(bit));
            if (WideUint128::Mul64(cand, cand) <= n) {
                res = cand;
            }
        }
        return res;
    }

    // Exact integer floor(sqrt((x1 - x2)^2 + (y1 - y2)^2)), saturating to UINT64_MAX
    // only if the true distance exceeds UINT64_MAX.
    [[nodiscard]] static constexpr uint64_t dist_i64(
        int64_t x1, int64_t y1, int64_t x2, int64_t y2) noexcept {
        const uint64_t dx = abs_diff_i64(x1, x2);
        const uint64_t dy = abs_diff_i64(y1, y2);
        if (dx <= 0xFFFFFFFFULL && dy <= 0xFFFFFFFFULL) {
            const uint64_t dx2 = dx * dx;
            const uint64_t dy2 = dy * dy;
            if (dx2 <= (std::numeric_limits<uint64_t>::max)() - dy2) {
                return isqrt64(dx2 + dy2);
            }
        }
        WideUint128 sum{};
        if (!WideUint128::AddChecked(WideUint128::Mul64(dx, dx), WideUint128::Mul64(dy, dy), sum)) {
            return (std::numeric_limits<uint64_t>::max)();
        }
        return isqrt128(sum);
    }

    // Deterministic fixed-point Euclidean distance scaled by 1000:
    // exact floor(1000 * sqrt((x1 - x2)^2 + (y1 - y2)^2)), clamped to INT64_MAX.
    // Hot path uses a single `isqrt64(1000000 * dist_sq)`; extreme coordinates fall
    // back seamlessly to exact widened 128-bit integer square root.
    [[nodiscard]] static constexpr int64_t dist_fixed_1e3(
        int64_t x1, int64_t y1, int64_t x2, int64_t y2) noexcept {
        constexpr uint64_t kScaleSq        = 1000000ULL;
        constexpr uint64_t kMaxFastDistSq  = (std::numeric_limits<uint64_t>::max)() / kScaleSq;
        constexpr uint64_t kMaxInt64AsU64  = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
        constexpr uint64_t kMaxScaledDelta = kMaxInt64AsU64 / 1000ULL;

        const uint64_t dx = abs_diff_i64(x1, x2);
        const uint64_t dy = abs_diff_i64(y1, y2);

        if (dx <= 0xFFFFFFFFULL && dy <= 0xFFFFFFFFULL) {
            const uint64_t dx2 = dx * dx;
            const uint64_t dy2 = dy * dy;
            if (dx2 <= (std::numeric_limits<uint64_t>::max)() - dy2) {
                const uint64_t d2 = dx2 + dy2;
                if (d2 <= kMaxFastDistSq) {
                    return static_cast<int64_t>(isqrt64(d2 * kScaleSq));
                }
            }
        }

        if (dx > kMaxScaledDelta || dy > kMaxScaledDelta) {
            return (std::numeric_limits<int64_t>::max)();
        }

        const uint64_t sx = dx * 1000ULL;
        const uint64_t sy = dy * 1000ULL;
        // Both sx and sy are < 2^63, so sx^2 + sy^2 < 2^127 and never overflows 128 bits.
        WideUint128 sum{};
        if (!WideUint128::AddChecked(WideUint128::Mul64(sx, sx), WideUint128::Mul64(sy, sy), sum)) {
            return (std::numeric_limits<int64_t>::max)();
        }
        const uint64_t root = isqrt128(sum);
        if (root >= kMaxInt64AsU64) {
            return (std::numeric_limits<int64_t>::max)();
        }
        return static_cast<int64_t>(root);
    }
};

// Compile-time bit-exactness proofs for integer sqrt and fixed-point distance.
static_assert(ExactGridDistance::isqrt64(0u) == 0u);
static_assert(ExactGridDistance::isqrt64(1u) == 1u);
static_assert(ExactGridDistance::isqrt64(2u) == 1u);
static_assert(ExactGridDistance::isqrt64(3u) == 1u);
static_assert(ExactGridDistance::isqrt64(4u) == 2u);
static_assert(ExactGridDistance::isqrt64(15u) == 3u);
static_assert(ExactGridDistance::isqrt64(16u) == 4u);
static_assert(ExactGridDistance::isqrt64((std::numeric_limits<uint64_t>::max)()) == 0xFFFFFFFFULL);
static_assert(ExactGridDistance::dist_sq_i64(0, 0, 3, 4) == 25u);
static_assert(ExactGridDistance::dist_fixed_1e3(0, 0, 3, 4) == 5000);
static_assert(ExactGridDistance::dist_fixed_1e3(0, 0, 1, 1) == 1414);

} // namespace algo

namespace eng::algo {
using ::algo::DefaultPathMemoHasher;
using ::algo::DefaultPathMemoEqual;
using ::algo::PathMemoCacheStats;
using ::algo::PathMemoCache;
using ::algo::ExactGridDistance;
} // namespace eng::algo
