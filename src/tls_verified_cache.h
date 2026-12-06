#pragma once
// -----------------------------------------------------------------------------
// algo_core: Self-verifying TLS lookup caches & 2-way set-associative TLS memo.
// Strictly header-only C++20, Win7-safe, baseline x86-64 / SSE2 safe,
// trivially destructible (zero dynamic TLS destructor overhead), deterministic.
// -----------------------------------------------------------------------------

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(_M_X64) || defined(_M_IX86) || defined(__SSE__)
#include <xmmintrin.h>
#endif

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
// TlsArrayIdCache<Slots, DefaultIdOff>
// Self-verifying O(1) TLS cache for Paradox pointer-array ID lookups where:
//   - Array[0] is the null sentinel returned on miss / empty-like size <= 1.
//   - Array[1..size-1] hold object pointers with an int32_t ID at byte offset IdOff.
//
// Zero invalidation hooks needed: every hit verifies (data, p0, p_last, size)
// AND re-reads *(int32_t*)(data[idx] + IdOff) == target_id. Misses fall back to
// a 4-way software-prefetched linear scan and populate the TLS slot.
// -----------------------------------------------------------------------------
template <size_t Slots = 128u, size_t DefaultIdOff = 8u>
class TlsArrayIdCache {
    static_assert(Slots >= 2u && (Slots & (Slots - 1u)) == 0u,
                  "TlsArrayIdCache Slots must be a power of 2 >= 2");

    static constexpr uint32_t kMask = static_cast<uint32_t>(Slots - 1u);

    struct Entry {
        const uint8_t* const* data;
        const uint8_t*        p0;
        const uint8_t*        p_last;
        int32_t               size;
        int32_t               key;
        int32_t               idx;
        int32_t               pad;
    };
    static_assert(sizeof(Entry) == 40u);

    Entry slots_[Slots]{};

    static ALGO_CORE_FORCEINLINE uint32_t SlotIndex(
        const uint8_t* const* data, int32_t target_id) noexcept {
        return (static_cast<uint32_t>(target_id) * 2654435761u ^
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(data) >> 6)) & kMask;
    }

    static ALGO_CORE_FORCEINLINE int32_t ReadId(const uint8_t* obj, size_t id_off) noexcept {
        int32_t id = 0;
        std::memcpy(&id, obj + id_off, sizeof(int32_t));
        return id;
    }

    static ALGO_CORE_FORCEINLINE void PrefetchObj(const uint8_t* ptr) noexcept {
#if defined(_M_X64) || defined(_M_IX86) || defined(__SSE__)
        _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
#else
        (void)ptr;
#endif
    }

public:
    static constexpr size_t kSlots        = Slots;
    static constexpr size_t kDefaultIdOff = DefaultIdOff;

    template <size_t IdOff = DefaultIdOff>
    [[nodiscard]] ALGO_CORE_FORCEINLINE const uint8_t* Find(
        const uint8_t* const* data, int32_t size, int32_t target_id) noexcept {
        return Find(data, size, target_id, IdOff);
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE const uint8_t* Find(
        const uint8_t* const* data, int32_t size, int32_t target_id, size_t id_off) noexcept {
        if (!data || size <= 0) {
            return nullptr;
        }
        const uint8_t* const p0 = data[0];
        if (size <= 1) {
            return p0;
        }

        const uint8_t* const p_last = data[size - 1];
        Entry& c = slots_[SlotIndex(data, target_id)];
        if (c.data == data && c.size == size && c.key == target_id &&
            c.p0 == p0 && c.p_last == p_last && c.idx > 0 && c.idx < size) {
            const uint8_t* const cand = data[c.idx];
            if (cand && ReadId(cand, id_off) == target_id) {
                return cand;
            }
        }

        int32_t i = 1;
        for (; i + 4 < size; ++i) {
            PrefetchObj(data[i + 4]);
            const uint8_t* const obj = data[i];
            if (obj && ReadId(obj, id_off) == target_id) {
                c.data   = data;
                c.p0     = p0;
                c.p_last = p_last;
                c.size   = size;
                c.key    = target_id;
                c.idx    = i;
                return obj;
            }
        }
        for (; i < size; ++i) {
            const uint8_t* const obj = data[i];
            if (obj && ReadId(obj, id_off) == target_id) {
                c.data   = data;
                c.p0     = p0;
                c.p_last = p_last;
                c.size   = size;
                c.key    = target_id;
                c.idx    = i;
                return obj;
            }
        }
        return p0;
    }

    void Reset() noexcept {
        std::memset(slots_, 0, sizeof(slots_));
    }
};

// -----------------------------------------------------------------------------
// TlsTwoWayMemo<Sets, KeyT, ValT>
// Lock-free 2-way set-associative exact TLS memoization table (LRU per set).
// Default 2048 sets x 2 ways = 4096 entries (64 KB L2-resident for int64->int64,
// 32B/set = 2 sets per 64B cache line).
//
// Correctly handles ALL KeyT values including KeyT{} (zero) via a side slot
// without adding per-set valid-flag bloat or extra cache-line touches.
// -----------------------------------------------------------------------------
template <size_t Sets = 2048u, typename KeyT = int64_t, typename ValT = int64_t>
class TlsTwoWayMemo {
    static_assert(Sets >= 2u && (Sets & (Sets - 1u)) == 0u,
                  "TlsTwoWayMemo Sets must be a power of 2 >= 2");
    static_assert(std::is_trivially_copyable_v<KeyT> && std::is_trivially_destructible_v<KeyT>,
                  "TlsTwoWayMemo KeyT must be trivially copyable and destructible");
    static_assert(std::is_trivially_copyable_v<ValT> && std::is_trivially_destructible_v<ValT>,
                  "TlsTwoWayMemo ValT must be trivially copyable and destructible");
    static_assert(std::is_integral_v<KeyT> || std::is_pointer_v<KeyT> || sizeof(KeyT) <= sizeof(uint64_t),
                  "TlsTwoWayMemo KeyT must be integral, pointer, or <= 8 bytes");

    static constexpr size_t   kMask  = Sets - 1u;
    static constexpr unsigned kShift = 64u - static_cast<unsigned>(std::countr_zero(Sets));

    struct Slot {
        KeyT key;
        ValT val;
    };

    struct Set {
        Slot w0;
        Slot w1;
    };

    Set  sets_[Sets]{};
    ValT zero_val_{};
    bool has_zero_{false};

    static ALGO_CORE_FORCEINLINE size_t SetIndex(KeyT key) noexcept {
        uint64_t u = 0u;
        if constexpr (std::is_integral_v<KeyT>) {
            u = static_cast<uint64_t>(key);
        } else if constexpr (std::is_pointer_v<KeyT>) {
            u = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(key));
        } else {
            std::memcpy(&u, &key, sizeof(KeyT));
        }
        return static_cast<size_t>((u * 0x9E3779B97F4A7C15ULL) >> kShift) & kMask;
    }

public:
    static constexpr size_t kSets     = Sets;
    static constexpr size_t kCapacity = Sets * 2u;

    [[nodiscard]] ALGO_CORE_FORCEINLINE bool Lookup(KeyT key, ValT& out_val) noexcept {
        if (key == KeyT{}) [[unlikely]] {
            if (!has_zero_) {
                return false;
            }
            out_val = zero_val_;
            return true;
        }
        Set& s = sets_[SetIndex(key)];
        if (s.w0.key == key) {
            out_val = s.w0.val;
            return true;
        }
        if (s.w1.key == key) {
            const Slot hit = s.w1;
            s.w1 = s.w0;
            s.w0 = hit;
            out_val = hit.val;
            return true;
        }
        return false;
    }

    ALGO_CORE_FORCEINLINE void Insert(KeyT key, ValT val) noexcept {
        if (key == KeyT{}) [[unlikely]] {
            zero_val_ = val;
            has_zero_ = true;
            return;
        }
        Set& s = sets_[SetIndex(key)];
        if (s.w0.key == key) {
            s.w0.val = val;
            return;
        }
        s.w1 = s.w0;
        s.w0.key = key;
        s.w0.val = val;
    }

    template <typename ComputeFn>
    [[nodiscard]] ALGO_CORE_FORCEINLINE ValT GetOrCompute(
        KeyT key, ComputeFn&& compute) noexcept(noexcept(compute(key))) {
        if (key == KeyT{}) [[unlikely]] {
            if (!has_zero_) {
                zero_val_ = compute(key);
                has_zero_ = true;
            }
            return zero_val_;
        }
        Set& s = sets_[SetIndex(key)];
        if (s.w0.key == key) {
            return s.w0.val;
        }
        if (s.w1.key == key) {
            const Slot hit = s.w1;
            s.w1 = s.w0;
            s.w0 = hit;
            return hit.val;
        }
        const ValT val = compute(key);
        if (s.w0.key == key) {
            s.w0.val = val;
        } else {
            s.w1 = s.w0;
            s.w0.key = key;
            s.w0.val = val;
        }
        return val;
    }

    void Reset() noexcept {
        std::memset(sets_, 0, sizeof(sets_));
        zero_val_ = ValT{};
        has_zero_ = false;
    }
};

} // namespace algo

namespace eng::algo {
using ::algo::TlsArrayIdCache;
using ::algo::TlsTwoWayMemo;
} // namespace eng::algo
