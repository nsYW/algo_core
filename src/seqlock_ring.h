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

// Wait-free single-word 64-bit atomic cache mapping (epoch, key_bits) -> 1-bit value.
// Bit layout of each 64-bit entry:
//   [63 .. 60]         : 4-bit reset generation salt (prevents stale stores across Reset())
//   [59 .. kKeyBits+1] : session-relative epoch_off (0 reserved for empty)
//   [kKeyBits .. 1]    : key (kKeyBits)
//   [0]                : cached boolean bit (0 or 1)
template <uint32_t kTableBits, uint32_t kKeyBits>
class AtomicEpochBitCache {
public:
    static_assert(kTableBits >= 4u && kTableBits <= 22u, "kTableBits out of range");
    static_assert(kKeyBits >= 1u && kKeyBits <= 51u, "kKeyBits must leave >= 8 epoch bits + 4 salt bits");

    static constexpr uint32_t kTableSize   = 1u << kTableBits;
    static constexpr uint32_t kTableMask   = kTableSize - 1u;
    static constexpr uint32_t kSaltBits    = 4u;
    static constexpr uint32_t kEpochBits   = 63u - kKeyBits - kSaltBits;
    static constexpr uint64_t kKeyMask     = (1ULL << kKeyBits) - 1ULL;
    static constexpr uint64_t kMaxEpochOff = (1ULL << kEpochBits) - 16ULL;

    struct Snapshot {
        uint32_t reset_gen;
        uint64_t base_ep;
        uint64_t tag63;
        uint32_t idx;
        bool     valid;
    };

    __forceinline Snapshot Prepare(uint64_t raw_ep, uint64_t key) const noexcept {
        Snapshot s{};
        if ((key & ~kKeyMask) != 0ULL) return s;
        const uint32_t rg = reset_gen_.load(std::memory_order_acquire);
        if ((rg & 1u) != 0u) return s;
        const uint64_t base = base_ep_.load(std::memory_order_acquire);
        if (raw_ep < base) return s;
        const uint64_t ep_off = (raw_ep - base) + 1ULL;
        if (ep_off == 0ULL || ep_off >= kMaxEpochOff) return s;
        const uint64_t salt = static_cast<uint64_t>((rg >> 1) & 0x0Fu);
        s.reset_gen = rg;
        s.base_ep   = base;
        s.tag63     = (salt << (kKeyBits + kEpochBits)) | (ep_off << kKeyBits) | key;
        s.idx       = static_cast<uint32_t>(((key ^ (key >> 19)) * 0x9E3779B97F4A7C15ULL) >> (64u - kTableBits)) & kTableMask;
        s.valid     = true;
        return s;
    }

    __forceinline bool TryLookup(const Snapshot& s, uint8_t& out_bit) const noexcept {
        if (!s.valid) return false;
        const uint64_t entry = slots_[s.idx].load(std::memory_order_relaxed);
        if ((entry >> 1) != s.tag63) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (reset_gen_.load(std::memory_order_relaxed) != s.reset_gen ||
            base_ep_.load(std::memory_order_relaxed) != s.base_ep) {
            return false;
        }
        out_bit = static_cast<uint8_t>(entry & 1ULL);
        return true;
    }

    __forceinline void Store(const Snapshot& s, uint8_t bit) noexcept {
        if (!s.valid) return;
        if (reset_gen_.load(std::memory_order_acquire) != s.reset_gen ||
            base_ep_.load(std::memory_order_acquire) != s.base_ep) {
            return;
        }
        slots_[s.idx].store((s.tag63 << 1) | (bit != 0u ? 1ULL : 0ULL), std::memory_order_relaxed);
    }

    void Reset(uint64_t new_base_ep) noexcept {
        uint32_t rg = reset_gen_.load(std::memory_order_relaxed);
        while ((rg & 1u) != 0u ||
               !reset_gen_.compare_exchange_weak(rg, rg + 1u, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            _mm_pause();
        }
        for (uint32_t i = 0; i < kTableSize; ++i) {
            slots_[i].store(0ULL, std::memory_order_relaxed);
        }
        base_ep_.store(new_base_ep, std::memory_order_release);
        reset_gen_.store(rg + 2u, std::memory_order_release);
    }

private:
    alignas(64) std::atomic<uint32_t> reset_gen_{0};
    alignas(64) std::atomic<uint64_t> base_ep_{1};
    alignas(64) std::atomic<uint64_t> slots_[kTableSize]{};
};

}
