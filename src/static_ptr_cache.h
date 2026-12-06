#pragma once
#include "seqlock_ring.h"

#include <atomic>
#include <bit>
#include <cstdint>

namespace eng::algo {

template <uint32_t Capacity = 16384u, uint32_t ProbeLen = 8u>
class StaticPtrCache {
    static_assert(Capacity >= 2u && (Capacity & (Capacity - 1u)) == 0u, "Capacity must be a power of 2 >= 2");
    static_assert(ProbeLen >= 1u && ProbeLen <= 32u, "ProbeLen must be in [1, 32]");

    static constexpr uint32_t kMask = Capacity - 1u;

    struct alignas(64) Slot {
        std::atomic<uintptr_t> key_ptr{0};
        std::atomic<uint32_t>  seq{0};
        mutable uintptr_t      owner_ptr  = 0;
        mutable uintptr_t      map_head   = 0;
        mutable uint64_t       map_size   = 0;
        mutable uint64_t       ses_ep     = 0;
        mutable const void*    val_ptr    = nullptr;
        mutable uint8_t        resolved   = 0;
    };

    Slot                      slots_[Capacity]{};
    alignas(128) std::atomic_flag write_lock_ = ATOMIC_FLAG_INIT;

    __forceinline static uint32_t SlotIndex(uintptr_t key) noexcept {
        constexpr unsigned kShift = 64u - static_cast<unsigned>(std::countr_zero(Capacity));
        return static_cast<uint32_t>((static_cast<uint64_t>(key) * 0x9E3779B97F4A7C15ULL) >> kShift) & kMask;
    }

    __forceinline void LockWrite() noexcept {
        for (;;) {
            if (!write_lock_.test_and_set(std::memory_order_acquire)) {
                return;
            }
            while (write_lock_.test(std::memory_order_relaxed)) {
                CpuPause();
            }
        }
    }

    __forceinline void UnlockWrite() noexcept {
        write_lock_.clear(std::memory_order_release);
    }

public:
    __forceinline bool Lookup(uintptr_t key, uintptr_t owner, uintptr_t head,
                              uint64_t size, uint64_t ses_ep,
                              const void*& out_val) const noexcept {
        if (key == 0u) return false;
        const uint32_t s0 = SlotIndex(key);
        for (uint32_t p = 0; p < ProbeLen; ++p) {
            const Slot& e = slots_[(s0 + p) & kMask];
            const uintptr_t cur = e.key_ptr.load(std::memory_order_acquire);
            if (cur == key) {
                const uint32_t sq1 = e.seq.load(std::memory_order_acquire);
                if ((sq1 & 1u) != 0u) return false;
                const uint8_t     c_res = std::atomic_ref<uint8_t>(e.resolved).load(std::memory_order_relaxed);
                const uintptr_t   c_own = std::atomic_ref<uintptr_t>(e.owner_ptr).load(std::memory_order_relaxed);
                const uintptr_t   c_hd  = std::atomic_ref<uintptr_t>(e.map_head).load(std::memory_order_relaxed);
                const uint64_t    c_sz  = std::atomic_ref<uint64_t>(e.map_size).load(std::memory_order_relaxed);
                const uint64_t    c_ep  = std::atomic_ref<uint64_t>(e.ses_ep).load(std::memory_order_relaxed);
                const void*       c_val = std::atomic_ref<const void*>(e.val_ptr).load(std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t sq2 = e.seq.load(std::memory_order_relaxed);
                if (sq1 == sq2 && c_res && c_own == owner && c_hd == head &&
                    c_sz == size && c_ep == ses_ep) {
                    out_val = c_val;
                    return true;
                }
                return false;
            }
            if (cur == 0u) return false;
        }
        return false;
    }

    void Insert(uintptr_t key, uintptr_t owner, uintptr_t head,
                uint64_t size, uint64_t ses_ep, const void* val) noexcept {
        if (key == 0u) return;
        const uint32_t s0 = SlotIndex(key);
        LockWrite();
        for (uint32_t p = 0; p < ProbeLen; ++p) {
            Slot& e = slots_[(s0 + p) & kMask];
            const uintptr_t cur = e.key_ptr.load(std::memory_order_relaxed);
            if (cur == 0u || cur == key) {
                const uint32_t sq = e.seq.load(std::memory_order_relaxed);
                e.seq.store(sq + 1u, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_acq_rel);
                std::atomic_ref<uintptr_t>(e.owner_ptr).store(owner, std::memory_order_relaxed);
                std::atomic_ref<uintptr_t>(e.map_head).store(head, std::memory_order_relaxed);
                std::atomic_ref<uint64_t>(e.map_size).store(size, std::memory_order_relaxed);
                std::atomic_ref<uint64_t>(e.ses_ep).store(ses_ep, std::memory_order_relaxed);
                std::atomic_ref<const void*>(e.val_ptr).store(val, std::memory_order_relaxed);
                std::atomic_ref<uint8_t>(e.resolved).store(1u, std::memory_order_relaxed);
                e.seq.store(sq + 2u, std::memory_order_release);
                if (cur == 0u) {
                    e.key_ptr.store(key, std::memory_order_release);
                }
                break;
            }
        }
        UnlockWrite();
    }

    void Reset() noexcept {
        LockWrite();
        for (uint32_t i = 0; i < Capacity; ++i) {
            Slot& e = slots_[i];
            const uint32_t sq = e.seq.load(std::memory_order_relaxed);
            e.seq.store(sq + 1u, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acq_rel);
            e.key_ptr.store(0u, std::memory_order_relaxed);
            std::atomic_ref<uintptr_t>(e.owner_ptr).store(0u, std::memory_order_relaxed);
            std::atomic_ref<uintptr_t>(e.map_head).store(0u, std::memory_order_relaxed);
            std::atomic_ref<uint64_t>(e.map_size).store(0u, std::memory_order_relaxed);
            std::atomic_ref<uint64_t>(e.ses_ep).store(0u, std::memory_order_relaxed);
            std::atomic_ref<const void*>(e.val_ptr).store(nullptr, std::memory_order_relaxed);
            std::atomic_ref<uint8_t>(e.resolved).store(0u, std::memory_order_relaxed);
            e.seq.store(sq + 2u, std::memory_order_release);
        }
        UnlockWrite();
    }

    template <typename ResolveFn>
    __forceinline const void* GetOrResolve(uintptr_t key, uintptr_t owner, uintptr_t head,
                                           uint64_t size, uint64_t ses_ep,
                                           ResolveFn&& resolver) {
        const void* val = nullptr;
        if (Lookup(key, owner, head, size, ses_ep, val)) {
            return val;
        }
        val = resolver();
        Insert(key, owner, head, size, ses_ep, val);
        return val;
    }
};

}
