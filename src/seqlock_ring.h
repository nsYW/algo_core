#pragma once
#include <atomic>
#include <cstdint>
#include <immintrin.h>
#include <type_traits>

namespace eng::algo {

struct SplitMix64Hasher {
    template <typename KeyT>
    static uint32_t Hash(const KeyT& k) noexcept {
        uint64_t x = static_cast<uint64_t>(k);
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        return static_cast<uint32_t>(x);
    }
};

template <typename ValueT, uint32_t kSize>
struct LockFreePtrCache {
    static_assert((kSize & (kSize - 1u)) == 0u, "kSize must be a power of two");
    struct Slot {
        std::atomic<uintptr_t> key{0};
        ValueT val{};
    };
    Slot slots[kSize]{};

    template <typename BuildFn>
    ValueT* GetOrBuild(uintptr_t key, BuildFn&& build_fn) {
        if (key <= 1u) return nullptr;
        const uint32_t base = static_cast<uint32_t>((key >> 4) * 0x9E3779B1u) & (kSize - 1u);
        for (uint32_t probe = 0; probe < 16u; ++probe) {
            Slot& sl = slots[(base + probe) & (kSize - 1u)];
            uintptr_t cur = sl.key.load(std::memory_order_acquire);
            if (cur == key) return &sl.val;
            if (cur == 0u) {
                uintptr_t exp = 0u;
                if (sl.key.compare_exchange_strong(exp, 1u, std::memory_order_acq_rel)) {
                    struct BuildResetGuard {
                        std::atomic<uintptr_t>& k;
                        bool committed = false;
                        ~BuildResetGuard() noexcept {
                            if (!committed) k.store(0u, std::memory_order_release);
                        }
                    } guard{sl.key};
                    build_fn(sl.val);
                    sl.key.store(key, std::memory_order_release);
                    guard.committed = true;
                    return &sl.val;
                }
                cur = sl.key.load(std::memory_order_acquire);
            }
            if (cur == 1u) {
                while (sl.key.load(std::memory_order_acquire) == 1u) { _mm_pause(); }
                if (sl.key.load(std::memory_order_acquire) == key) return &sl.val;
            }
        }
        return nullptr;
    }
};

template <typename KeyT,
          typename ValueT,
          uint32_t kSlots,
          size_t   kSlotAlign = 64,
          typename HashFn     = SplitMix64Hasher>
class SeqlockRing {
public:
    static_assert((kSlots & (kSlots - 1u)) == 0u, "kSlots must be a power of two");
    static_assert(std::is_trivially_copyable_v<KeyT>, "KeyT must be trivially copyable");
    static_assert(std::is_trivially_copyable_v<ValueT>, "ValueT must be trivially copyable");

    struct alignas(kSlotAlign) Slot {
        std::atomic<uint32_t> seq{0};
        uint32_t              epoch{0};
        KeyT                  key{};
        ValueT                val{};
    };

    // Single-shot wait-free lookup (never pauses; returns false immediately on concurrent writer).
    // Epoch 0 is reserved for uninitialized slots to prevent false hits on zero-initialized keys.
    __forceinline bool TryLookupOnce(uint32_t cur_epoch, const KeyT& key, ValueT& out_val) const noexcept {
        if (cur_epoch == 0u) return false;
        const Slot& sl = slots_[HashFn::Hash(key) & (kSlots - 1u)];
        uint32_t s0 = sl.seq.load(std::memory_order_acquire);
        if (s0 & 1u) return false;
        uint32_t ep = sl.epoch;
        KeyT     k  = sl.key;
        ValueT   v  = sl.val;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (sl.seq.load(std::memory_order_relaxed) == s0 && ep == cur_epoch && k == key) {
            out_val = v;
            return true;
        }
        return false;
    }

    bool Lookup(uint32_t cur_epoch, const KeyT& key, ValueT& out_val) const noexcept {
        if (cur_epoch == 0u) return false;
        const Slot& sl = slots_[HashFn::Hash(key) & (kSlots - 1u)];
        for (int attempt = 0; attempt < 3; ++attempt) {
            uint32_t s0 = sl.seq.load(std::memory_order_acquire);
            if (s0 & 1u) {
                _mm_pause();
                continue;
            }
            uint32_t ep = sl.epoch;
            KeyT     k  = sl.key;
            ValueT   v  = sl.val;
            std::atomic_thread_fence(std::memory_order_acquire);
            uint32_t s1 = sl.seq.load(std::memory_order_relaxed);
            if (s0 == s1) {
                if (ep == cur_epoch && k == key) {
                    out_val = v;
                    return true;
                }
                return false;
            }
        }
        return false;
    }

    void Store(uint32_t cur_epoch, const KeyT& key, const ValueT& val) noexcept {
        if (cur_epoch == 0u) return;
        Slot& sl = slots_[HashFn::Hash(key) & (kSlots - 1u)];
        uint32_t s0 = sl.seq.load(std::memory_order_relaxed);
        if (s0 & 1u) return;
        if (!sl.seq.compare_exchange_strong(s0, s0 + 1u, std::memory_order_acquire, std::memory_order_relaxed)) {
            return;
        }
        sl.epoch = cur_epoch;
        sl.key   = key;
        sl.val   = val;
        sl.seq.store(s0 + 2u, std::memory_order_release);
    }

    __forceinline bool TryLookupIndexed(uint32_t idx, uint32_t cur_epoch, const KeyT& key, ValueT& out_val) const noexcept {
        if (cur_epoch == 0u) return false;
        const Slot& sl = slots_[idx & (kSlots - 1u)];
        uint32_t s0 = sl.seq.load(std::memory_order_acquire);
        if (s0 & 1u) return false;
        uint32_t ep = sl.epoch;
        KeyT     k  = sl.key;
        ValueT   v  = sl.val;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (sl.seq.load(std::memory_order_relaxed) == s0 && ep == cur_epoch && k == key) {
            out_val = v;
            return true;
        }
        return false;
    }

    void StoreIndexed(uint32_t idx, uint32_t cur_epoch, const KeyT& key, const ValueT& val) noexcept {
        if (cur_epoch == 0u) return;
        Slot& sl = slots_[idx & (kSlots - 1u)];
        uint32_t s0 = sl.seq.load(std::memory_order_relaxed);
        if (s0 & 1u) return;
        if (!sl.seq.compare_exchange_strong(s0, s0 + 1u, std::memory_order_acquire, std::memory_order_relaxed)) {
            return;
        }
        sl.epoch = cur_epoch;
        sl.key   = key;
        sl.val   = val;
        sl.seq.store(s0 + 2u, std::memory_order_release);
    }

private:
    Slot slots_[kSlots]{};
};

}
