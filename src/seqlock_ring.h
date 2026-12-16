#pragma once
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <type_traits>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace eng::algo {

inline void CpuPause() noexcept {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(_M_ARM64) || defined(__aarch64__)
#if defined(_MSC_VER)
    __yield();
#else
    __asm__ __volatile__("yield" ::: "memory");
#endif
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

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
    static_assert(kSize >= 1u && (kSize & (kSize - 1u)) == 0u, "kSize must be a power of two");
    struct alignas(64) Slot {
        std::atomic<uintptr_t> key{0};
        ValueT val{};
    };
    Slot slots[kSize]{};

    static uint32_t SlotIndex(uintptr_t key) noexcept {
        if constexpr (kSize == 1u) {
            return 0u;
        } else {
            constexpr unsigned kShift = 64u - static_cast<unsigned>(std::countr_zero(kSize));
            return static_cast<uint32_t>((static_cast<uint64_t>(key) * 0x9E3779B97F4A7C15ULL) >> kShift) & (kSize - 1u);
        }
    }

    template <typename BuildFn>
    ValueT* GetOrBuild(uintptr_t key, BuildFn&& build_fn) {
        if (key <= 1u) return nullptr;
        const uint32_t base = SlotIndex(key);
        constexpr uint32_t kMaxProbes  = (kSize < 16u) ? kSize : 16u;
        constexpr uint32_t kMaxRetries = 4u;
        constexpr uint32_t kPauseSpins = 64u;
        constexpr uint32_t kMaxSpins   = 4096u;

        for (uint32_t probe = 0u; probe < kMaxProbes; ++probe) {
            Slot& sl = slots[(base + probe) & (kSize - 1u)];
            bool saw_other_key = false;
            for (uint32_t retry = 0u; retry < kMaxRetries; ++retry) {
                uintptr_t cur = sl.key.load(std::memory_order_acquire);
                if (cur == key) return &sl.val;
                if (cur == 0u) {
                    uintptr_t exp = 0u;
                    if (sl.key.compare_exchange_strong(exp, 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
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
                    cur = exp;
                    if (cur == key) return &sl.val;
                    if (cur == 0u) continue;
                }
                if (cur == 1u) {
                    uint32_t spin = 0u;
                    while (cur == 1u && spin < kMaxSpins) {
                        if (spin < kPauseSpins) {
                            CpuPause();
                        } else {
                            std::this_thread::yield();
                        }
                        ++spin;
                        cur = sl.key.load(std::memory_order_acquire);
                    }
                    if (cur == key) return &sl.val;
                    if (cur == 1u) {
                        // Bounded backoff exhausted while slot is still building;
                        // do not advance probe to avoid duplicate key insertion.
                        return nullptr;
                    }
                    if (cur == 0u) continue;
                }
                // cur > 1u && cur != key: committed different key, safe to advance probe.
                saw_other_key = true;
                break;
            }
            if (!saw_other_key) {
                // Retries exhausted on an unresolved slot (0 or 1);
                // abort rather than advancing and risking duplicate key insertion.
                const uintptr_t final_cur = sl.key.load(std::memory_order_acquire);
                if (final_cur == key) return &sl.val;
                return nullptr;
            }
        }
        return nullptr;
    }
};

namespace detail {

template <typename T>
struct AtomicWordBox {
    static_assert(std::is_trivially_copyable_v<T>, "T must be trivially copyable");
    static constexpr size_t kWordBytes =
        (sizeof(T) >= 8u && (sizeof(T) % 8u) == 0u && alignof(T) >= 8u) ? 8u :
        (sizeof(T) >= 4u && (sizeof(T) % 4u) == 0u && alignof(T) >= 4u) ? 4u :
        (sizeof(T) >= 2u && (sizeof(T) % 2u) == 0u && alignof(T) >= 2u) ? 2u : 1u;
    using WordT = std::conditional_t<kWordBytes == 8u, uint64_t,
                  std::conditional_t<kWordBytes == 4u, uint32_t,
                  std::conditional_t<kWordBytes == 2u, uint16_t, uint8_t>>>;
    static_assert(std::atomic_ref<WordT>::is_always_lock_free, "Seqlock word type must be lock-free");
    static constexpr size_t kNumWords = sizeof(T) / sizeof(WordT);

    alignas(alignof(T) > alignof(WordT) ? alignof(T) : alignof(WordT))
    mutable WordT words[kNumWords]{};

    __forceinline T LoadRelaxed() const noexcept {
        alignas(T) WordT tmp[kNumWords];
        for (size_t i = 0; i < kNumWords; ++i) {
            tmp[i] = std::atomic_ref<WordT>(words[i]).load(std::memory_order_relaxed);
        }
        T out{};
        std::memcpy(&out, tmp, sizeof(T));
        return out;
    }

    __forceinline void StoreRelaxed(const T& val) noexcept {
        alignas(T) WordT tmp[kNumWords];
        std::memcpy(tmp, &val, sizeof(T));
        for (size_t i = 0; i < kNumWords; ++i) {
            std::atomic_ref<WordT>(words[i]).store(tmp[i], std::memory_order_relaxed);
        }
    }
};

} // namespace detail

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
        std::atomic<uint32_t>        seq{0};
        mutable uint32_t             epoch{0};
        detail::AtomicWordBox<KeyT>  key{};
        detail::AtomicWordBox<ValueT> val{};
    };

    // Single-shot wait-free lookup (never pauses; returns false immediately on concurrent writer).
    // Epoch 0 is reserved for uninitialized slots to prevent false hits on zero-initialized keys.
    __forceinline bool TryLookupOnce(uint32_t cur_epoch, const KeyT& key, ValueT& out_val) const noexcept {
        if (cur_epoch == 0u) return false;
        const Slot& sl = slots_[HashFn::Hash(key) & (kSlots - 1u)];
        uint32_t s0 = sl.seq.load(std::memory_order_acquire);
        if (s0 & 1u) return false;
        const uint32_t ep = std::atomic_ref<uint32_t>(sl.epoch).load(std::memory_order_relaxed);
        const KeyT     k  = sl.key.LoadRelaxed();
        const ValueT   v  = sl.val.LoadRelaxed();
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
                CpuPause();
                continue;
            }
            const uint32_t ep = std::atomic_ref<uint32_t>(sl.epoch).load(std::memory_order_relaxed);
            const KeyT     k  = sl.key.LoadRelaxed();
            const ValueT   v  = sl.val.LoadRelaxed();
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
        if (!sl.seq.compare_exchange_strong(s0, s0 + 1u, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
        std::atomic_thread_fence(std::memory_order_release);
        std::atomic_ref<uint32_t>(sl.epoch).store(cur_epoch, std::memory_order_relaxed);
        sl.key.StoreRelaxed(key);
        sl.val.StoreRelaxed(val);
        sl.seq.store(s0 + 2u, std::memory_order_release);
    }

    __forceinline bool TryLookupIndexed(uint32_t idx, uint32_t cur_epoch, const KeyT& key, ValueT& out_val) const noexcept {
        if (cur_epoch == 0u) return false;
        const Slot& sl = slots_[idx & (kSlots - 1u)];
        uint32_t s0 = sl.seq.load(std::memory_order_acquire);
        if (s0 & 1u) return false;
        const uint32_t ep = std::atomic_ref<uint32_t>(sl.epoch).load(std::memory_order_relaxed);
        const KeyT     k  = sl.key.LoadRelaxed();
        const ValueT   v  = sl.val.LoadRelaxed();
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
        if (!sl.seq.compare_exchange_strong(s0, s0 + 1u, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
        std::atomic_thread_fence(std::memory_order_release);
        std::atomic_ref<uint32_t>(sl.epoch).store(cur_epoch, std::memory_order_relaxed);
        sl.key.StoreRelaxed(key);
        sl.val.StoreRelaxed(val);
        sl.seq.store(s0 + 2u, std::memory_order_release);
    }

private:
    Slot slots_[kSlots]{};
};

// 2-way set-associative seqlock cache with 1-bit clock/LRU victim toggle.
// Enforces full writer atomic_thread_fence(acq_rel) after odd-seq publish and
// dual reader acquire fences (after s0 load and before s1 validation).
// Zero alignas(16+) on value structs so it is safe on stack, TLS, static, or heap.
template <typename KeyT,
          typename ValueT,
          uint32_t kSets,
          typename HashFn = SplitMix64Hasher>
class SeqlockSet2Way {
public:
    static_assert(kSets >= 1u && (kSets & (kSets - 1u)) == 0u, "kSets must be a power of two");
    static_assert(std::is_trivially_copyable_v<KeyT>, "KeyT must be trivially copyable");
    static_assert(std::is_trivially_copyable_v<ValueT>, "ValueT must be trivially copyable");

    static constexpr uint32_t kSetMask = kSets - 1u;

    struct Way {
        std::atomic<uint32_t>         seq{0};
        mutable uint32_t              epoch{0};
        detail::AtomicWordBox<KeyT>   key{};
        detail::AtomicWordBox<ValueT> val{};
    };

    struct Set {
        Way                   ways[2]{};
        std::atomic<uint32_t> victim_bit{0};
    };

    // Wait-free single-shot lookup across both ways (read-only; zero MESI dirtying).
    // Epoch 0 is reserved for uninitialized entries.
    __forceinline bool TryLookupOnce(uint32_t cur_epoch, const KeyT& key, ValueT& out_val) const noexcept {
        if (cur_epoch == 0u) return false;
        const Set& st = sets_[HashFn::Hash(key) & kSetMask];
        return TryReadWayOnce(st.ways[0], cur_epoch, key, out_val) ||
               TryReadWayOnce(st.ways[1], cur_epoch, key, out_val);
    }

    __forceinline bool TryLookupIndexed(uint32_t set_idx, uint32_t cur_epoch, const KeyT& key, ValueT& out_val) const noexcept {
        if (cur_epoch == 0u) return false;
        const Set& st = sets_[set_idx & kSetMask];
        return TryReadWayOnce(st.ways[0], cur_epoch, key, out_val) ||
               TryReadWayOnce(st.ways[1], cur_epoch, key, out_val);
    }

    bool Lookup(uint32_t cur_epoch, const KeyT& key, ValueT& out_val) const noexcept {
        if (cur_epoch == 0u) return false;
        const Set& st = sets_[HashFn::Hash(key) & kSetMask];
        for (int attempt = 0; attempt < 3; ++attempt) {
            bool saw_busy = false;
            for (uint32_t w = 0u; w < 2u; ++w) {
                const Way& way = st.ways[w];
                const uint32_t s0 = way.seq.load(std::memory_order_acquire);
                if ((s0 & 1u) != 0u) {
                    saw_busy = true;
                    continue;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t ep = std::atomic_ref<uint32_t>(way.epoch).load(std::memory_order_relaxed);
                const KeyT     k  = way.key.LoadRelaxed();
                const ValueT   v  = way.val.LoadRelaxed();
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t s1 = way.seq.load(std::memory_order_relaxed);
                if (s0 != s1) {
                    saw_busy = true;
                    continue;
                }
                if (ep == cur_epoch && k == key) {
                    out_val = v;
                    return true;
                }
            }
            if (!saw_busy) return false;
            CpuPause();
        }
        return false;
    }

    void Store(uint32_t cur_epoch, const KeyT& key, const ValueT& val) noexcept {
        if (cur_epoch == 0u) return;
        StoreIndexed(HashFn::Hash(key), cur_epoch, key, val);
    }

    void StoreIndexed(uint32_t set_idx, uint32_t cur_epoch, const KeyT& key, const ValueT& val) noexcept {
        if (cur_epoch == 0u) return;
        Set& st = sets_[set_idx & kSetMask];

        // 1) Prefer updating an existing live way for the same key or claiming a stale/empty way.
        uint32_t target = 2u;
        uint32_t stale_way = 2u;
        for (uint32_t w = 0u; w < 2u; ++w) {
            const Way& way = st.ways[w];
            const uint32_t s0 = way.seq.load(std::memory_order_acquire);
            if ((s0 & 1u) != 0u) continue;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t ep = std::atomic_ref<uint32_t>(way.epoch).load(std::memory_order_relaxed);
            const KeyT     k  = way.key.LoadRelaxed();
            std::atomic_thread_fence(std::memory_order_acquire);
            if (way.seq.load(std::memory_order_relaxed) != s0) continue;
            if (ep == cur_epoch && k == key) {
                target = w;
                break;
            }
            if (ep != cur_epoch && stale_way == 2u) {
                stale_way = w;
            }
        }

        if (target < 2u) {
            if (TryWriteWay(st.ways[target], cur_epoch, key, val)) {
                st.victim_bit.store(target ^ 1u, std::memory_order_relaxed);
            }
            return;
        }
        if (stale_way < 2u) {
            if (TryWriteWay(st.ways[stale_way], cur_epoch, key, val)) {
                st.victim_bit.store(stale_way ^ 1u, std::memory_order_relaxed);
                return;
            }
        }

        // 2) Both ways live: toggle 1-bit clock/LRU victim selector and evict victim way.
        const uint32_t vic = st.victim_bit.fetch_xor(1u, std::memory_order_relaxed) & 1u;
        if (!TryWriteWay(st.ways[vic], cur_epoch, key, val)) {
            (void)TryWriteWay(st.ways[vic ^ 1u], cur_epoch, key, val);
        }
    }

    void Clear() noexcept {
        for (uint32_t i = 0u; i < kSets; ++i) {
            Set& st = sets_[i];
            for (uint32_t w = 0u; w < 2u; ++w) {
                Way& way = st.ways[w];
                uint32_t s0 = way.seq.load(std::memory_order_relaxed);
                for (uint32_t spin = 0u;;) {
                    if ((s0 & 1u) != 0u) {
                        if ((++spin & 63u) == 0u) {
                            std::this_thread::yield();
                        } else {
                            CpuPause();
                        }
                        s0 = way.seq.load(std::memory_order_relaxed);
                        continue;
                    }
                    if (way.seq.compare_exchange_weak(
                            s0, s0 + 1u, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        break;
                    }
                    if ((++spin & 63u) == 0u) {
                        std::this_thread::yield();
                    } else {
                        CpuPause();
                    }
                }
                std::atomic_thread_fence(std::memory_order_acq_rel);
                std::atomic_ref<uint32_t>(way.epoch).store(0u, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_release);
                way.seq.store(s0 + 2u, std::memory_order_release);
            }
            st.victim_bit.store(0u, std::memory_order_relaxed);
        }
    }

private:
    __forceinline static bool TryReadWayOnce(const Way& way,
                                             uint32_t cur_epoch,
                                             const KeyT& key,
                                             ValueT& out_val) noexcept {
        const uint32_t s0 = way.seq.load(std::memory_order_acquire);
        if ((s0 & 1u) != 0u) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t ep = std::atomic_ref<uint32_t>(way.epoch).load(std::memory_order_relaxed);
        const KeyT     k  = way.key.LoadRelaxed();
        const ValueT   v  = way.val.LoadRelaxed();
        std::atomic_thread_fence(std::memory_order_acquire);
        if (way.seq.load(std::memory_order_relaxed) == s0 && ep == cur_epoch && k == key) {
            out_val = v;
            return true;
        }
        return false;
    }

    __forceinline static bool TryWriteWay(Way& way,
                                          uint32_t cur_epoch,
                                          const KeyT& key,
                                          const ValueT& val) noexcept {
        uint32_t s0 = way.seq.load(std::memory_order_relaxed);
        if ((s0 & 1u) != 0u) return false;
        if (!way.seq.compare_exchange_strong(s0, s0 + 1u, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return false;
        }
        std::atomic_thread_fence(std::memory_order_acq_rel);
        std::atomic_ref<uint32_t>(way.epoch).store(cur_epoch, std::memory_order_relaxed);
        way.key.StoreRelaxed(key);
        way.val.StoreRelaxed(val);
        std::atomic_thread_fence(std::memory_order_release);
        way.seq.store(s0 + 2u, std::memory_order_release);
        return true;
    }

    Set sets_[kSets]{};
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
        for (uint32_t spin = 0u;;) {
            if ((rg & 1u) != 0u) {
                if ((++spin & 63u) == 0u) {
                    std::this_thread::yield();
                } else {
                    CpuPause();
                }
                rg = reset_gen_.load(std::memory_order_relaxed);
                continue;
            }
            if (reset_gen_.compare_exchange_weak(
                    rg, rg + 1u, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                break;
            }
            if ((++spin & 63u) == 0u) {
                std::this_thread::yield();
            } else {
                CpuPause();
            }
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
