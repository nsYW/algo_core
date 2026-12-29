#pragma once
#include "algo_bit_ops.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(_M_X64) || defined(_M_IX86) || defined(__SSE__)
#include <xmmintrin.h>
#endif

namespace algo {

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

}

namespace eng::algo {
template <uint32_t Slots>
class RecursivePairMemo {
    static_assert(Slots >= 2 && (Slots & (Slots - 1)) == 0);
    struct Entry {
        uint64_t a, b;
        uint32_t gen;
        uint8_t result;
    };
    uint32_t local_gen_ = 1u;
    uint32_t depth_ = 0u;
    Entry slots_[Slots]{};

public:
    template<class Compute>
    ALGO_CORE_FORCEINLINE uint8_t Lookup(uint64_t a, uint64_t b, bool stable,
                                        uint32_t epoch, Compute compute) {
        uint32_t tag;
        if (!stable) {
            if (!depth_) {
                local_gen_ = (local_gen_ + 1u) & 0x7FFFFFFFu;
                if (!local_gen_) {
                    std::memset(slots_, 0, sizeof(slots_));
                    local_gen_ = 1u;
                }
            }
            tag = 0x80000000u | local_gen_;
        } else {
            tag = epoch & 0x7FFFFFFFu;
            if (!tag) tag = 1u;
        }
        const auto h = static_cast<uint32_t>(((a >> 5u) * 0x9E3779B97F4A7C15ULL) ^
                                             ((b >> 4u) * 0xBF58476D1CE4E5B9ULL));
        Entry& first = slots_[h & (Slots - 1u)];
        if (first.gen == tag && first.a == a && first.b == b) return first.result;
        Entry& next = slots_[(h + 1u) & (Slots - 1u)];
        if (next.gen == tag && next.a == a && next.b == b) return next.result;
        if (!stable) ++depth_;
        const uint8_t r = compute();
        if (!stable) --depth_;
        Entry& dst = first.gen != tag ? first : next;
        dst.a = a; dst.b = b; dst.result = r; dst.gen = tag;
        return r;
    }
};

using ::algo::TlsArrayIdCache;
using ::algo::TlsTwoWayMemo;
}
