#pragma once
#include "seqlock_ring.h"

#include <atomic>
#include <bit>
#include <cstdint>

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
    if (!obj) return false;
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
    if (!obj) {
        incomplete = 1u;
        return;
    }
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
        if (k >= 0 && k < 256) {
            const uint32_t uk = static_cast<uint32_t>(k);
            bits[uk >> 6] |= (1ULL << (uk & 63u));
        } else {
            incomplete = 1u;
        }
        node = *reinterpret_cast<const uintptr_t*>(node + 8u);
    }
    if (node != head || guard != sz) incomplete = 1u;
}

struct alignas(64) AttrBitset256Entry {
    std::atomic<uintptr_t> obj_ptr{0};
    mutable uint64_t       bits[4]{};
    mutable uint64_t       s1_head    = 0;
    mutable uint64_t       s1_sz      = 0;
    mutable uint64_t       s2_head    = 0;
    mutable uint64_t       s2_sz      = 0;
    mutable int32_t        aux_tag    = 0;
    mutable uint8_t        incomplete = 0;
    mutable uint8_t        ready      = 0;
    std::atomic<uint32_t>  seq{0};

    __forceinline bool TestBit(uint32_t id) const noexcept {
        if (id >= 256u) return false;
        const uint64_t w = std::atomic_ref<uint64_t>(bits[id >> 6]).load(std::memory_order_relaxed);
        return (w & (1ULL << (id & 63u))) != 0ULL;
    }
};

struct AttrBitset256Snapshot {
    uint64_t bits[4]{};
    uint8_t  incomplete = 0;

    __forceinline bool TestBit(uint32_t id) const noexcept {
        return (id < 256u) && ((bits[id >> 6] & (1ULL << (id & 63u))) != 0ULL);
    }
};

template <uint32_t Capacity = 4096u, uint32_t ProbeLen = 16u>
class AttrBitset256Cache {
    static_assert(Capacity >= 2u && (Capacity & (Capacity - 1u)) == 0u, "Capacity must be a power of 2 >= 2");
    static constexpr uint32_t kMask = Capacity - 1u;

    AttrBitset256Entry        tbl_[Capacity]{};
    alignas(128) std::atomic_flag lock_ = ATOMIC_FLAG_INIT;

    __forceinline static uint32_t SlotIndex(uintptr_t key) noexcept {
        constexpr unsigned kShift = 64u - static_cast<unsigned>(std::countr_zero(Capacity));
        return static_cast<uint32_t>((static_cast<uint64_t>(key) * 0x9E3779B97F4A7C15ULL) >> kShift) & kMask;
    }

    __forceinline void Lock() noexcept {
        for (;;) {
            if (!lock_.test_and_set(std::memory_order_acquire)) {
                return;
            }
            while (lock_.test(std::memory_order_relaxed)) {
                CpuPause();
            }
        }
    }

    __forceinline void Unlock() noexcept {
        lock_.clear(std::memory_order_release);
    }

public:
    // NOTE: Returns a raw pointer into the internal table that may be invalidated by a concurrent
    // Reset(). Prefer value-copy QueryOrRefreshDualSet() for concurrency-safe snapshot reads and
    // non-poisoning in-place refreshes.
    __forceinline const AttrBitset256Entry* LookupOrBuildDualSet(
        const uint8_t* obj, size_t set1_off, size_t set2_off, int32_t aux_tag) noexcept {
        if (!obj) return nullptr;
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
                const uint32_t sq1 = e.seq.load(std::memory_order_acquire);
                if ((sq1 & 1u) != 0u) break;
                const uint8_t  c_ready = std::atomic_ref<uint8_t>(e.ready).load(std::memory_order_relaxed);
                const uint64_t c_s1_h  = std::atomic_ref<uint64_t>(e.s1_head).load(std::memory_order_relaxed);
                const uint64_t c_s1_s  = std::atomic_ref<uint64_t>(e.s1_sz).load(std::memory_order_relaxed);
                const uint64_t c_s2_h  = std::atomic_ref<uint64_t>(e.s2_head).load(std::memory_order_relaxed);
                const uint64_t c_s2_s  = std::atomic_ref<uint64_t>(e.s2_sz).load(std::memory_order_relaxed);
                const int32_t  c_aux   = std::atomic_ref<int32_t>(e.aux_tag).load(std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t sq2 = e.seq.load(std::memory_order_relaxed);
                if (sq1 == sq2 && c_ready && c_s1_h == s1_h && c_s1_s == s1_s &&
                    c_s2_h == s2_h && c_s2_s == s2_s && c_aux == aux_tag) {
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
                const uint8_t  c_ready = std::atomic_ref<uint8_t>(e.ready).load(std::memory_order_relaxed);
                const uint64_t c_s1_h  = std::atomic_ref<uint64_t>(e.s1_head).load(std::memory_order_relaxed);
                const uint64_t c_s1_s  = std::atomic_ref<uint64_t>(e.s1_sz).load(std::memory_order_relaxed);
                const uint64_t c_s2_h  = std::atomic_ref<uint64_t>(e.s2_head).load(std::memory_order_relaxed);
                const uint64_t c_s2_s  = std::atomic_ref<uint64_t>(e.s2_sz).load(std::memory_order_relaxed);
                const int32_t  c_aux   = std::atomic_ref<int32_t>(e.aux_tag).load(std::memory_order_relaxed);
                if (c_ready && c_s1_h == s1_h && c_s1_s == s1_s &&
                    c_s2_h == s2_h && c_s2_s == s2_s && c_aux == aux_tag) {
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

        const uint32_t sq = target->seq.load(std::memory_order_relaxed);
        target->seq.store(sq + 1u, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_acq_rel);
        for (int i = 0; i < 4; ++i) {
            std::atomic_ref<uint64_t>(target->bits[i]).store(bits[i], std::memory_order_relaxed);
        }
        std::atomic_ref<uint64_t>(target->s1_head).store(s1_h, std::memory_order_relaxed);
        std::atomic_ref<uint64_t>(target->s1_sz).store(s1_s, std::memory_order_relaxed);
        std::atomic_ref<uint64_t>(target->s2_head).store(s2_h, std::memory_order_relaxed);
        std::atomic_ref<uint64_t>(target->s2_sz).store(s2_s, std::memory_order_relaxed);
        std::atomic_ref<int32_t>(target->aux_tag).store(aux_tag, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(target->incomplete).store(incomplete, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(target->ready).store(1u, std::memory_order_relaxed);
        target->seq.store(sq + 2u, std::memory_order_release);
        target->obj_ptr.store(key, std::memory_order_release);
        Unlock();
        return target;
    }

    void Reset() noexcept {
        Lock();
        for (uint32_t i = 0; i < Capacity; ++i) {
            AttrBitset256Entry& e = tbl_[i];
            const uint32_t sq = e.seq.load(std::memory_order_relaxed);
            e.seq.store(sq + 1u, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_acq_rel);
            e.obj_ptr.store(0u, std::memory_order_relaxed);
            for (int j = 0; j < 4; ++j) {
                std::atomic_ref<uint64_t>(e.bits[j]).store(0ULL, std::memory_order_relaxed);
            }
            std::atomic_ref<uint64_t>(e.s1_head).store(0ULL, std::memory_order_relaxed);
            std::atomic_ref<uint64_t>(e.s1_sz).store(0ULL, std::memory_order_relaxed);
            std::atomic_ref<uint64_t>(e.s2_head).store(0ULL, std::memory_order_relaxed);
            std::atomic_ref<uint64_t>(e.s2_sz).store(0ULL, std::memory_order_relaxed);
            std::atomic_ref<int32_t>(e.aux_tag).store(0, std::memory_order_relaxed);
            std::atomic_ref<uint8_t>(e.incomplete).store(0u, std::memory_order_relaxed);
            std::atomic_ref<uint8_t>(e.ready).store(0u, std::memory_order_relaxed);
            e.seq.store(sq + 2u, std::memory_order_release);
        }
        Unlock();
    }

    // Non-poisoning value-copy query: safely refreshes stale slots in-place under seqlock.
    __forceinline bool QueryOrRefreshDualSet(
        const uint8_t* obj, size_t set1_off, size_t set2_off, int32_t aux_tag,
        AttrBitset256Snapshot& out_snap) noexcept {
        if (!obj) return false;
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
                const uint32_t sq1 = e.seq.load(std::memory_order_acquire);
                if ((sq1 & 1u) != 0u) break;
                const uint8_t  c_ready = std::atomic_ref<uint8_t>(e.ready).load(std::memory_order_relaxed);
                const uint64_t c_s1_h  = std::atomic_ref<uint64_t>(e.s1_head).load(std::memory_order_relaxed);
                const uint64_t c_s1_s  = std::atomic_ref<uint64_t>(e.s1_sz).load(std::memory_order_relaxed);
                const uint64_t c_s2_h  = std::atomic_ref<uint64_t>(e.s2_head).load(std::memory_order_relaxed);
                const uint64_t c_s2_s  = std::atomic_ref<uint64_t>(e.s2_sz).load(std::memory_order_relaxed);
                const int32_t  c_aux   = std::atomic_ref<int32_t>(e.aux_tag).load(std::memory_order_relaxed);
                AttrBitset256Snapshot snap{};
                for (int i = 0; i < 4; ++i) {
                    snap.bits[i] = std::atomic_ref<uint64_t>(e.bits[i]).load(std::memory_order_relaxed);
                }
                snap.incomplete = std::atomic_ref<uint8_t>(e.incomplete).load(std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t sq2 = e.seq.load(std::memory_order_relaxed);
                if (sq1 == sq2 && c_ready && c_s1_h == s1_h && c_s1_s == s1_s &&
                    c_s2_h == s2_h && c_s2_s == s2_s && c_aux == aux_tag) {
                    out_snap = snap;
                    return true;
                }
                break;
            }
            if (cur == 0u) break;
        }

        Lock();
        AttrBitset256Entry* target = nullptr;
        bool is_new = false;
        for (uint32_t p = 0; p < ProbeLen; ++p) {
            AttrBitset256Entry& e = tbl_[(s0 + p) & kMask];
            const uintptr_t cur = e.obj_ptr.load(std::memory_order_relaxed);
            if (cur == key) {
                const uint8_t  c_ready = std::atomic_ref<uint8_t>(e.ready).load(std::memory_order_relaxed);
                const uint64_t c_s1_h  = std::atomic_ref<uint64_t>(e.s1_head).load(std::memory_order_relaxed);
                const uint64_t c_s1_s  = std::atomic_ref<uint64_t>(e.s1_sz).load(std::memory_order_relaxed);
                const uint64_t c_s2_h  = std::atomic_ref<uint64_t>(e.s2_head).load(std::memory_order_relaxed);
                const uint64_t c_s2_s  = std::atomic_ref<uint64_t>(e.s2_sz).load(std::memory_order_relaxed);
                const int32_t  c_aux   = std::atomic_ref<int32_t>(e.aux_tag).load(std::memory_order_relaxed);
                if (c_ready && c_s1_h == s1_h && c_s1_s == s1_s &&
                    c_s2_h == s2_h && c_s2_s == s2_s && c_aux == aux_tag) {
                    for (int i = 0; i < 4; ++i) {
                        out_snap.bits[i] = std::atomic_ref<uint64_t>(e.bits[i]).load(std::memory_order_relaxed);
                    }
                    out_snap.incomplete = std::atomic_ref<uint8_t>(e.incomplete).load(std::memory_order_relaxed);
                    Unlock();
                    return true;
                }
                target = &e;
                is_new = false;
                break;
            }
            if (cur == 0u) {
                target = &e;
                is_new = true;
                break;
            }
        }
        if (!target) {
            Unlock();
            return false;
        }

        uint64_t bits[4]{};
        uint8_t incomplete = 0u;
        PopulateBitsFromMsvcUnorderedSetI32(obj, set1_off, bits, incomplete);
        PopulateBitsFromMsvcUnorderedSetI32(obj, set2_off, bits, incomplete);

        const uint32_t sq = target->seq.load(std::memory_order_relaxed);
        target->seq.store(sq + 1u, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_acq_rel);
        for (int i = 0; i < 4; ++i) {
            std::atomic_ref<uint64_t>(target->bits[i]).store(bits[i], std::memory_order_relaxed);
        }
        std::atomic_ref<uint64_t>(target->s1_head).store(s1_h, std::memory_order_relaxed);
        std::atomic_ref<uint64_t>(target->s1_sz).store(s1_s, std::memory_order_relaxed);
        std::atomic_ref<uint64_t>(target->s2_head).store(s2_h, std::memory_order_relaxed);
        std::atomic_ref<uint64_t>(target->s2_sz).store(s2_s, std::memory_order_relaxed);
        std::atomic_ref<int32_t>(target->aux_tag).store(aux_tag, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(target->incomplete).store(incomplete, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(target->ready).store(1u, std::memory_order_relaxed);
        target->seq.store(sq + 2u, std::memory_order_release);
        if (is_new) {
            target->obj_ptr.store(key, std::memory_order_release);
        }
        for (int i = 0; i < 4; ++i) out_snap.bits[i] = bits[i];
        out_snap.incomplete = incomplete;
        Unlock();
        return true;
    }
};

}
