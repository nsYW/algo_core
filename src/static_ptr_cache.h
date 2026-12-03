#pragma once
#include <atomic>
#include <cstdint>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

namespace eng::algo {

template <uint32_t Capacity = 16384u, uint32_t ProbeLen = 8u>
class StaticPtrCache {
    static_assert((Capacity & (Capacity - 1u)) == 0u, "Capacity must be a power of 2");
    static_assert(ProbeLen >= 1u && ProbeLen <= 32u, "ProbeLen must be in [1, 32]");

    static constexpr uint32_t kMask = Capacity - 1u;

    struct Slot {
        std::atomic<uintptr_t> key_ptr{0};
        std::atomic<uint32_t>  seq{0};
        uintptr_t              owner_ptr  = 0;
        uintptr_t              map_head   = 0;
        uint64_t               map_size   = 0;
        uint64_t               ses_ep     = 0;
        const void*            val_ptr    = nullptr;
        uint8_t                resolved   = 0;
    };

    Slot             slots_[Capacity]{};
    std::atomic_flag write_lock_ = ATOMIC_FLAG_INIT;

    __forceinline static uint32_t SlotIndex(uintptr_t key) noexcept {
        return static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ULL) >> 50) & kMask;
    }

    __forceinline void LockWrite() noexcept {
        while (write_lock_.test_and_set(std::memory_order_acquire)) {
#if defined(_M_X64) || defined(__x86_64__)
            _mm_pause();
#endif
        }
    }

    __forceinline void UnlockWrite() noexcept {
        write_lock_.clear(std::memory_order_release);
    }

public:
    __forceinline bool Lookup(uintptr_t key, uintptr_t owner, uintptr_t head,
                              uint64_t size, uint64_t ses_ep,
                              const void*& out_val) const noexcept {
        const uint32_t s0 = SlotIndex(key);
        for (uint32_t p = 0; p < ProbeLen; ++p) {
            const Slot& e = slots_[(s0 + p) & kMask];
            const uintptr_t cur = e.key_ptr.load(std::memory_order_acquire);
            if (cur == key) {
                const uint32_t sq1 = e.seq.load(std::memory_order_acquire);
                if ((sq1 & 1u) != 0u) return false;
                const uint8_t     c_res = e.resolved;
                const uintptr_t   c_own = e.owner_ptr;
                const uintptr_t   c_hd  = e.map_head;
                const uint64_t    c_sz  = e.map_size;
                const uint64_t    c_ep  = e.ses_ep;
                const void*       c_val = e.val_ptr;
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
        const uint32_t s0 = SlotIndex(key);
        LockWrite();
        for (uint32_t p = 0; p < ProbeLen; ++p) {
            Slot& e = slots_[(s0 + p) & kMask];
            const uintptr_t cur = e.key_ptr.load(std::memory_order_relaxed);
            if (cur == 0u || cur == key) {
                const uint32_t sq = e.seq.load(std::memory_order_relaxed);
                e.seq.store(sq + 1u, std::memory_order_release);
                e.owner_ptr = owner;
                e.map_head  = head;
                e.map_size  = size;
                e.ses_ep    = ses_ep;
                e.val_ptr   = val;
                e.resolved  = 1u;
                e.seq.store(sq + 2u, std::memory_order_release);
                if (cur == 0u) {
                    e.key_ptr.store(key, std::memory_order_release);
                }
                break;
            }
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
