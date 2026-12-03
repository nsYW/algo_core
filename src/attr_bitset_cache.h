#pragma once
#include <atomic>
#include <cstdint>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

namespace eng::algo {

__forceinline uint64_t Fnv1aI32(int32_t v) noexcept {
    const uint32_t u = static_cast<uint32_t>(v);
    uint64_t h = 0xCBF29CE484222325ULL;
    h = (h ^ (u & 0xFFu)) * 0x100000001B3ULL;
    h = (h ^ ((u >> 8) & 0xFFu)) * 0x100000001B3ULL;
    h = (h ^ ((u >> 16) & 0xFFu)) * 0x100000001B3ULL;
    h = (h ^ ((u >> 24) & 0xFFu)) * 0x100000001B3ULL;
    return h;
}

__forceinline bool ProbeMsvcUnorderedSetI32(const uint8_t* obj, size_t base_off, int32_t needle, uint64_t hash) noexcept {
    const uint64_t sz = *reinterpret_cast<const uint64_t*>(obj + base_off + 0x10u);
    if (sz == 0ULL) return false;
    const uintptr_t head    = *reinterpret_cast<const uintptr_t*>(obj + base_off + 0x08u);
    const uintptr_t buckets = *reinterpret_cast<const uintptr_t*>(obj + base_off + 0x18u);
    const uint64_t  mask    = *reinterpret_cast<const uint64_t*>(obj + base_off + 0x30u);
    if (!head || !buckets) return false;
    const uintptr_t bslot = buckets + ((hash & mask) << 4);
    uintptr_t node = *reinterpret_cast<const uintptr_t*>(bslot + 8u);
    if (node == head) return false;
    const uintptr_t last = *reinterpret_cast<const uintptr_t*>(bslot);
    for (;;) {
        if (*reinterpret_cast<const int32_t*>(node + 0x10u) == needle) return true;
        if (node == last) return false;
        node = *reinterpret_cast<const uintptr_t*>(node + 8u);
    }
}

inline void PopulateBitsFromMsvcUnorderedSetI32(const uint8_t* obj, size_t base_off,
                                                uint64_t bits[4], uint8_t& incomplete) noexcept {
    const uint64_t  sz   = *reinterpret_cast<const uint64_t*>(obj + base_off + 0x10u);
    const uintptr_t head = *reinterpret_cast<const uintptr_t*>(obj + base_off + 0x08u);
    if (sz == 0ULL) return;
    if (!head || sz > 4096ULL) {
        incomplete = 1u;
        return;
    }
    uintptr_t node = *reinterpret_cast<const uintptr_t*>(head + 8u);
    uint64_t guard = 0;
    while (node && node != head && ++guard <= sz + 1ULL) {
        const int32_t k = *reinterpret_cast<const int32_t*>(node + 0x10u);
        if (static_cast<uint32_t>(k) < 256u) {
            bits[static_cast<uint32_t>(k) >> 6] |= (1ULL << (static_cast<uint32_t>(k) & 63u));
        }
        node = *reinterpret_cast<const uintptr_t*>(node + 8u);
    }
    if (node != head || guard != sz) incomplete = 1u;
}

struct AttrBitset256Entry {
    std::atomic<uintptr_t> obj_ptr{0};
    uint64_t               bits[4]{};
    uint64_t               s1_head    = 0;
    uint64_t               s1_sz      = 0;
    uint64_t               s2_head    = 0;
    uint64_t               s2_sz      = 0;
    int32_t                aux_tag    = 0;
    uint8_t                incomplete = 0;
    uint8_t                ready      = 0;

    __forceinline bool TestBit(uint32_t id) const noexcept {
        return (id < 256u) && ((bits[id >> 6] & (1ULL << (id & 63u))) != 0ULL);
    }
};

template <uint32_t Capacity = 4096u, uint32_t ProbeLen = 16u>
class AttrBitset256Cache {
    static_assert((Capacity & (Capacity - 1u)) == 0u, "Capacity must be a power of 2");
    static constexpr uint32_t kMask = Capacity - 1u;

    AttrBitset256Entry tbl_[Capacity]{};
    std::atomic_flag   lock_ = ATOMIC_FLAG_INIT;

    __forceinline static uint32_t SlotIndex(uintptr_t key) noexcept {
        return static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ULL) >> 52) & kMask;
    }

    __forceinline void Lock() noexcept {
        while (lock_.test_and_set(std::memory_order_acquire)) {
#if defined(_M_X64) || defined(__x86_64__)
            _mm_pause();
#endif
        }
    }

    __forceinline void Unlock() noexcept {
        lock_.clear(std::memory_order_release);
    }

public:
    __forceinline const AttrBitset256Entry* LookupOrBuildDualSet(
        const uint8_t* obj, size_t set1_off, size_t set2_off, int32_t aux_tag) noexcept {
        const uintptr_t key = reinterpret_cast<uintptr_t>(obj);
        const uint64_t s1_h = *reinterpret_cast<const uint64_t*>(obj + set1_off + 0x08u);
        const uint64_t s1_s = *reinterpret_cast<const uint64_t*>(obj + set1_off + 0x10u);
        const uint64_t s2_h = *reinterpret_cast<const uint64_t*>(obj + set2_off + 0x08u);
        const uint64_t s2_s = *reinterpret_cast<const uint64_t*>(obj + set2_off + 0x10u);

        const uint32_t s0 = SlotIndex(key);
        for (uint32_t p = 0; p < ProbeLen; ++p) {
            const AttrBitset256Entry& e = tbl_[(s0 + p) & kMask];
            const uintptr_t cur = e.obj_ptr.load(std::memory_order_acquire);
            if (cur == key) {
                if (e.ready && e.s1_head == s1_h && e.s1_sz == s1_s &&
                    e.s2_head == s2_h && e.s2_sz == s2_s && e.aux_tag == aux_tag) {
                    return &e;
                }
                break;
            }
            if (cur == 0u) break;
        }

        Lock();
        AttrBitset256Entry* target = nullptr;
        for (uint32_t p = 0; p < ProbeLen; ++p) {
            AttrBitset256Entry& e = tbl_[(s0 + p) & kMask];
            const uintptr_t cur = e.obj_ptr.load(std::memory_order_relaxed);
            if (cur == key) {
                if (e.ready && e.s1_head == s1_h && e.s1_sz == s1_s &&
                    e.s2_head == s2_h && e.s2_sz == s2_s && e.aux_tag == aux_tag) {
                    Unlock();
                    return &e;
                }
                Unlock();
                return nullptr;
            }
            if (cur == 0u) {
                target = &e;
                break;
            }
        }
        if (!target) {
            Unlock();
            return nullptr;
        }

        uint64_t bits[4]{};
        uint8_t incomplete = 0u;
        PopulateBitsFromMsvcUnorderedSetI32(obj, set1_off, bits, incomplete);
        PopulateBitsFromMsvcUnorderedSetI32(obj, set2_off, bits, incomplete);
        for (int i = 0; i < 4; ++i) target->bits[i] = bits[i];
        target->s1_head    = s1_h;
        target->s1_sz      = s1_s;
        target->s2_head    = s2_h;
        target->s2_sz      = s2_s;
        target->aux_tag    = aux_tag;
        target->incomplete = incomplete;
        target->ready      = 1u;
        target->obj_ptr.store(key, std::memory_order_release);
        Unlock();
        return target;
    }
};

}
