#pragma once
// -----------------------------------------------------------------------------
// algo_core: O(1) existential-query witness cache (`exists x in S: P(x)`).
// Part of the GPL-3.0 algo_core SDK.
// Strictly header-only C++20, Win7-safe, baseline x86-64 safe,
// 100% deterministic & multiplayer-safe, zero heap allocation in hot paths.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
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
// DefaultWitnessHasher<KeyT>
// 100% deterministic, platform/stdlib-independent 64-bit mixer for integral,
// enum, pointer, and unique-representation POD keys.
// -----------------------------------------------------------------------------
template <typename KeyT>
struct DefaultWitnessHasher {
    [[nodiscard]] static ALGO_CORE_FORCEINLINE constexpr uint64_t Mix64(uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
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
                "DefaultWitnessHasher requires an integral, enum, pointer, or padding-free "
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

struct WitnessCacheStats {
    uint64_t hits              = 0u;
    uint64_t neg_hits          = 0u;
    uint64_t misses            = 0u;
    uint64_t revalidations     = 0u;
    uint64_t invalidations     = 0u;
    uint64_t verify_mismatches = 0u;
};

// -----------------------------------------------------------------------------
// WitnessCache<KeyT, WitnessT, Capacity, Hasher, CacheNegative, EpochT>
//
// Fixed power-of-2 direct-mapped witness cache for existential queries:
//   exists x in S : P(x)
//
// - Positive hits verify the cached witness in O(1) via `verify_witness_fn(w)`.
//   If the witness is still valid, returns `true` immediately without scanning S.
// - If the witness has become stale within the same epoch, increments
//   `revalidations` and executes `fallback_find_fn()` to locate a replacement
//   witness (or record a negative result when `CacheNegative == true`).
// - `fallback_find_fn` may either:
//     (a) take 0 args and return `std::optional<WitnessT>`, OR
//     (b) take `WitnessT& out_witness` and return `bool`.
// - `bump_epoch()` performs O(1) global invalidation and handles EpochT
//   wraparound cleanly by clearing the table whenever `epoch_` wraps to 0.
// - `query_verified()` provides a built-in double-blind equivalence verifier
//   that executes BOTH the cached path and the reference `fallback_find_fn()`,
//   increments `verify_mismatches` on any disagreement, and returns the exact
//   reference result.
// -----------------------------------------------------------------------------
template <
    typename KeyT,
    typename WitnessT,
    size_t Capacity = 4096u,
    typename Hasher = DefaultWitnessHasher<KeyT>,
    bool CacheNegative = true,
    typename EpochT = uint32_t>
class WitnessCache {
    static_assert(Capacity >= 1u && (Capacity & (Capacity - 1u)) == 0u,
                  "WitnessCache Capacity must be a power of 2 >= 1");
    static_assert(std::is_unsigned_v<EpochT> && !std::is_same_v<EpochT, bool>,
                  "WitnessCache EpochT must be an unsigned integer type (not bool)");
    static_assert(std::is_default_constructible_v<KeyT> && std::is_copy_assignable_v<KeyT>,
                  "WitnessCache KeyT must be default-constructible and copy-assignable");
    static_assert(std::is_default_constructible_v<WitnessT> && std::is_copy_assignable_v<WitnessT>,
                  "WitnessCache WitnessT must be default-constructible and copy-assignable");

    static constexpr size_t kMask = Capacity - 1u;

    struct Slot {
        KeyT     key{};
        WitnessT witness{};
        EpochT   epoch{0u};
        uint8_t  occupied{0u};
        uint8_t  positive{0u};
    };

    static constexpr bool kNothrowHash =
        std::is_nothrow_invocable_v<const Hasher&, const KeyT&>;
    static constexpr bool kNothrowKeyEq =
        noexcept(std::declval<const KeyT&>() == std::declval<const KeyT&>());
    static constexpr bool kNothrowClear =
        std::is_trivially_copyable_v<Slot> ||
        (std::is_nothrow_default_constructible_v<Slot> &&
         std::is_nothrow_assignable_v<Slot&, Slot>);
    static constexpr bool kNothrowStorePositive =
        std::is_nothrow_copy_assignable_v<KeyT> &&
        std::is_nothrow_copy_assignable_v<WitnessT>;
    static constexpr bool kNothrowStoreNegative =
        !CacheNegative ||
        (std::is_nothrow_copy_assignable_v<KeyT> &&
         std::is_nothrow_default_constructible_v<WitnessT> &&
         std::is_nothrow_assignable_v<WitnessT&, WitnessT>);

    Slot              slots_[Capacity]{};
    EpochT            epoch_{1u};
    WitnessCacheStats stats_{};
    Hasher            hasher_{};

    [[nodiscard]] ALGO_CORE_FORCEINLINE size_t slot_index(const KeyT& key) const noexcept(kNothrowHash) {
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

    template <typename FallbackFn>
    static ALGO_CORE_FORCEINLINE bool invoke_fallback(
        FallbackFn& fallback_find_fn, WitnessT& out_witness) {
        if constexpr (std::is_invocable_r_v<std::optional<WitnessT>, FallbackFn&>) {
            std::optional<WitnessT> res = fallback_find_fn();
            if (res.has_value()) {
                out_witness = std::move(*res);
                return true;
            }
            return false;
        } else {
            static_assert(
                std::is_invocable_r_v<bool, FallbackFn&, WitnessT&>,
                "fallback_find_fn must be invocable as std::optional<WitnessT>() or bool(WitnessT&)");
            return static_cast<bool>(fallback_find_fn(out_witness));
        }
    }

    ALGO_CORE_FORCEINLINE void store_positive(
        Slot& slot, const KeyT& key, const WitnessT& witness) noexcept(kNothrowStorePositive) {
        slot.occupied = 0u;
        slot.key      = key;
        slot.witness  = witness;
        slot.epoch    = epoch_;
        slot.positive = 1u;
        slot.occupied = 1u;
    }

    ALGO_CORE_FORCEINLINE void store_negative_on_miss(
        Slot& slot, const KeyT& key) noexcept(kNothrowStoreNegative) {
        if constexpr (CacheNegative) {
            slot.occupied = 0u;
            slot.key      = key;
            slot.witness  = WitnessT{};
            slot.epoch    = epoch_;
            slot.positive = 0u;
            slot.occupied = 1u;
        } else {
            (void)slot;
            (void)key;
        }
    }

    ALGO_CORE_FORCEINLINE void store_negative_on_revalidate(
        Slot& slot, const KeyT& key) noexcept(kNothrowStoreNegative) {
        if constexpr (CacheNegative) {
            slot.occupied = 0u;
            slot.key      = key;
            slot.witness  = WitnessT{};
            slot.epoch    = epoch_;
            slot.positive = 0u;
            slot.occupied = 1u;
        } else {
            slot.occupied = 0u;
            slot.positive = 0u;
            slot.epoch    = 0u;
            (void)key;
        }
    }

public:
    using key_type     = KeyT;
    using witness_type = WitnessT;
    using hasher_type  = Hasher;
    using epoch_type   = EpochT;
    using Stats        = WitnessCacheStats;

    static constexpr size_t kCapacity      = Capacity;
    static constexpr bool   kCacheNegative = CacheNegative;

    WitnessCache() noexcept(
        std::is_nothrow_default_constructible_v<Slot> &&
        std::is_nothrow_default_constructible_v<Hasher>) = default;
    explicit WitnessCache(Hasher hasher) noexcept(
        std::is_nothrow_default_constructible_v<Slot> &&
        std::is_nothrow_move_constructible_v<Hasher>)
        : hasher_(std::move(hasher)) {}

    [[nodiscard]] static constexpr size_t capacity() noexcept { return Capacity; }
    [[nodiscard]] static constexpr bool caches_negative() noexcept { return CacheNegative; }
    [[nodiscard]] ALGO_CORE_FORCEINLINE EpochT current_epoch() const noexcept { return epoch_; }
    [[nodiscard]] ALGO_CORE_FORCEINLINE const Stats& stats() const noexcept { return stats_; }

    void reset_stats() noexcept {
        stats_ = Stats{};
    }

    // O(1) global invalidation. Handles EpochT wraparound cleanly by clearing the
    // backing array and restarting at epoch 1 whenever `epoch_` wraps to 0.
    ALGO_CORE_FORCEINLINE void bump_epoch() noexcept(kNothrowClear) {
        ++stats_.invalidations;
        epoch_ = static_cast<EpochT>(epoch_ + static_cast<EpochT>(1u));
        if (epoch_ == static_cast<EpochT>(0u)) [[unlikely]] {
            clear_table_only();
            epoch_ = static_cast<EpochT>(1u);
        }
    }

    // O(1) targeted invalidation for a single key.
    // Returns true if an active entry matching `key` was invalidated.
    ALGO_CORE_FORCEINLINE bool invalidate_key(const KeyT& key) noexcept(kNothrowHash && kNothrowKeyEq) {
        Slot& slot = slots_[slot_index(key)];
        if (slot.occupied != 0u && slot.epoch == epoch_ && slot.key == key) {
            slot.occupied = 0u;
            slot.positive = 0u;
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

    // Fast existential query: returns true iff `exists x in S: P(x)`.
    template <typename VerifyFn, typename FallbackFn>
    [[nodiscard]] ALGO_CORE_FORCEINLINE bool query(
        const KeyT& key, VerifyFn&& verify_witness_fn, FallbackFn&& fallback_find_fn) {
        static_assert(
            std::is_invocable_r_v<bool, VerifyFn&, const WitnessT&>,
            "verify_witness_fn must be invocable as bool(const WitnessT&)");

        Slot& slot = slots_[slot_index(key)];
        if (slot.occupied != 0u && slot.epoch == epoch_ && slot.key == key) {
            if (slot.positive != 0u) {
                if (static_cast<bool>(verify_witness_fn(slot.witness))) {
                    ++stats_.hits;
                    return true;
                }
                ++stats_.revalidations;
                WitnessT fresh{};
                if (invoke_fallback(fallback_find_fn, fresh)) {
                    store_positive(slot, key, fresh);
                    return true;
                }
                store_negative_on_revalidate(slot, key);
                return false;
            }
            if constexpr (CacheNegative) {
                ++stats_.neg_hits;
                return false;
            }
        }

        ++stats_.misses;
        WitnessT found{};
        if (invoke_fallback(fallback_find_fn, found)) {
            store_positive(slot, key, found);
            return true;
        }
        store_negative_on_miss(slot, key);
        return false;
    }

    // Double-blind equivalence verifier for CI / debug audits:
    // Executes BOTH the cached fast path and the reference `fallback_find_fn()`,
    // increments `stats_.verify_mismatches` on any disagreement (e.g. missing
    // invalidation hook or unsound `verify_witness_fn`), repairs the slot to the
    // reference ground truth, and always returns the exact reference result.
    template <typename VerifyFn, typename FallbackFn>
    [[nodiscard]] bool query_verified(
        const KeyT& key, VerifyFn&& verify_witness_fn, FallbackFn&& fallback_find_fn) {
        static_assert(
            std::is_invocable_r_v<bool, VerifyFn&, const WitnessT&>,
            "verify_witness_fn must be invocable as bool(const WitnessT&)");

        Slot& slot = slots_[slot_index(key)];
        if (slot.occupied != 0u && slot.epoch == epoch_ && slot.key == key) {
            if (slot.positive != 0u) {
                if (static_cast<bool>(verify_witness_fn(slot.witness))) {
                    ++stats_.hits;
                    WitnessT ref_witness{};
                    const bool ref_found = invoke_fallback(fallback_find_fn, ref_witness);
                    if (!ref_found) [[unlikely]] {
                        ++stats_.verify_mismatches;
                        store_negative_on_revalidate(slot, key);
                    }
                    return ref_found;
                }
                ++stats_.revalidations;
                WitnessT ref_witness{};
                const bool ref_found = invoke_fallback(fallback_find_fn, ref_witness);
                if (ref_found) {
                    store_positive(slot, key, ref_witness);
                } else {
                    store_negative_on_revalidate(slot, key);
                }
                return ref_found;
            }
            if constexpr (CacheNegative) {
                ++stats_.neg_hits;
                WitnessT ref_witness{};
                const bool ref_found = invoke_fallback(fallback_find_fn, ref_witness);
                if (ref_found) [[unlikely]] {
                    ++stats_.verify_mismatches;
                    store_positive(slot, key, ref_witness);
                }
                return ref_found;
            }
        }

        ++stats_.misses;
        WitnessT ref_witness{};
        const bool ref_found = invoke_fallback(fallback_find_fn, ref_witness);
        if (ref_found) {
            store_positive(slot, key, ref_witness);
        } else {
            store_negative_on_miss(slot, key);
        }
        return ref_found;
    }
};

} // namespace algo

namespace eng::algo {
using ::algo::DefaultWitnessHasher;
using ::algo::WitnessCacheStats;
using ::algo::WitnessCache;
} // namespace eng::algo
