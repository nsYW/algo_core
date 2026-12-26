#pragma once

#include "seqlock_ring.h"

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <type_traits>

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

// Keep both predicate outcomes for one pass. Keys above the bounded prefix
// fall back to the predicate without touching the local array.
template<uint32_t Capacity>
class ScanPredicateMemo {
    static_assert(Capacity > 0);
    enum Answer : uint8_t { Unknown, Rejected, Accepted };
    const uint32_t limit_;
    Answer entries_[Capacity];

public:
    explicit ALGO_CORE_FORCEINLINE ScanPredicateMemo(uint32_t count) noexcept
        : limit_(count < Capacity ? count : Capacity) {
        std::memset(entries_, Unknown, limit_);
    }

    template<typename Predicate>
    [[nodiscard]] ALGO_CORE_FORCEINLINE bool Test(uint32_t key, Predicate&& eval)
        noexcept(noexcept(static_cast<bool>(eval()))) {
        Answer answer = key < limit_ ? entries_[key] : Unknown;
        if (answer == Unknown) {
            answer = eval() ? Accepted : Rejected;
            if (key < limit_) entries_[key] = answer;
        }
        return answer == Accepted;
    }
};

namespace detail {

ALGO_CORE_FORCEINLINE void MemoCpuPause() noexcept {
    ::eng::algo::CpuPause();
}

template <typename KeyT>
ALGO_CORE_FORCEINLINE uint64_t HashMemoKey64(const KeyT& key) noexcept {
    static_assert(std::is_trivially_copyable_v<KeyT>, "KeyT must be trivially copyable");
    uint64_t x = 0ULL;
    if constexpr (std::is_integral_v<KeyT> || std::is_enum_v<KeyT>) {
        x = static_cast<uint64_t>(key);
    } else if constexpr (std::is_pointer_v<KeyT>) {
        x = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(key));
    } else {
        static_assert(std::has_unique_object_representations_v<KeyT>,
                      "HashMemoKey64 non-scalar KeyT must have unique object representations");
        if constexpr (sizeof(KeyT) <= sizeof(uint64_t)) {
            std::memcpy(&x, &key, sizeof(KeyT));
        } else {
            alignas(KeyT) uint8_t bytes[sizeof(KeyT)];
            std::memcpy(bytes, &key, sizeof(KeyT));
            uint64_t h = 0xCBF29CE484222325ULL;
            size_t i = 0u;
            for (; i + 8u <= sizeof(KeyT); i += 8u) {
                uint64_t w = 0ULL;
                std::memcpy(&w, bytes + i, 8u);
                h ^= w;
                h *= 0x100000001B3ULL;
            }
            for (; i < sizeof(KeyT); ++i) {
                h ^= static_cast<uint64_t>(bytes[i]);
                h *= 0x100000001B3ULL;
            }
            x = h;
        }
    }
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

template <typename T>
using MemoAtomicWordBox = ::eng::algo::detail::AtomicWordBox<T>;

}

// Bit-31 partitions tags: main uses 0x80000000|local_gen, workers use global_epoch & 0x7FFFFFFF.
template <typename KeyT, typename ValT, size_t N = 256u>
class Bit31PartitionedTlsMemo {
    static_assert(N >= 2u && (N & (N - 1u)) == 0u,
                  "Bit31PartitionedTlsMemo N must be a power of 2 >= 2");
    static_assert(std::is_trivially_copyable_v<KeyT> && std::is_trivially_destructible_v<KeyT>,
                  "Bit31PartitionedTlsMemo KeyT must be trivially copyable and destructible");
    static_assert(std::is_trivially_copyable_v<ValT> && std::is_trivially_destructible_v<ValT>,
                  "Bit31PartitionedTlsMemo ValT must be trivially copyable and destructible");

    static constexpr size_t   kMask    = N - 1u;
    static constexpr uint32_t kMainBit = 0x80000000u;
    static constexpr uint32_t kTagMask = 0x7FFFFFFFu;

    struct Slot {
        uint32_t tag;
        KeyT     key;
        ValT     val;
    };

    Slot     slots_[N]{};
    uint32_t local_gen_         = 0u;
    uint32_t depth_             = 0u;
    uint64_t last_worker_epoch_ = 0ULL;
    uint32_t last_worker_tag_   = 0u;
    bool     has_worker_epoch_  = false;
    bool     worker_zero_alias_ = false;

    static ALGO_CORE_FORCEINLINE size_t SlotIndex(const KeyT& key) noexcept {
        return static_cast<size_t>(detail::HashMemoKey64(key)) & kMask;
    }

    void ClearWorkerSlots() noexcept {
        for (size_t i = 0u; i < N; ++i) {
            if ((slots_[i].tag & kMainBit) == 0u) {
                slots_[i].tag = 0u;
            }
        }
    }

    void ClearMainSlots() noexcept {
        for (size_t i = 0u; i < N; ++i) {
            if ((slots_[i].tag & kMainBit) != 0u) {
                slots_[i].tag = 0u;
            }
        }
    }

    ALGO_CORE_FORCEINLINE uint32_t AdvanceMainGen() noexcept {
        uint32_t next_gen = (local_gen_ + 1u) & kTagMask;
        if (next_gen == 0u) [[unlikely]] {
            ClearMainSlots();
            next_gen = 1u;
        }
        local_gen_ = next_gen;
        return kMainBit | local_gen_;
    }

public:
    static constexpr size_t   kSize          = N;
    static constexpr uint32_t kMainTagBit    = kMainBit;
    static constexpr uint32_t kTagPayloadMask = kTagMask;

    class MainScopeGuard {
    public:
        explicit MainScopeGuard(Bit31PartitionedTlsMemo& memo) noexcept
            : memo_(memo), tag_(memo.BeginMainScope()) {}
        ~MainScopeGuard() noexcept {
            memo_.EndMainScope();
        }
        MainScopeGuard(const MainScopeGuard&) = delete;
        MainScopeGuard& operator=(const MainScopeGuard&) = delete;

        [[nodiscard]] uint32_t Tag() const noexcept { return tag_; }

    private:
        Bit31PartitionedTlsMemo& memo_;
        uint32_t                 tag_;
    };

    [[nodiscard]] ALGO_CORE_FORCEINLINE uint32_t AcquireTag(bool is_main, uint64_t global_epoch) noexcept {
        if (is_main) {
            if (depth_ == 0u) {
                return AdvanceMainGen();
            }
            return kMainBit | (local_gen_ & kTagMask);
        }
        if (has_worker_epoch_ && global_epoch == last_worker_epoch_) [[likely]] {
            return last_worker_tag_;
        }
        uint32_t ep31 = static_cast<uint32_t>(global_epoch) & kTagMask;
        if (ep31 == 0u) {
            ClearWorkerSlots();
            ep31 = 1u;
            worker_zero_alias_ = true;
        } else {
            const bool hi_changed = has_worker_epoch_ &&
                                    ((global_epoch >> 31u) != (last_worker_epoch_ >> 31u));
            if (hi_changed || (worker_zero_alias_ && ep31 == 1u)) {
                ClearWorkerSlots();
                worker_zero_alias_ = false;
            }
        }
        last_worker_epoch_ = global_epoch;
        last_worker_tag_   = ep31;
        has_worker_epoch_  = true;
        return ep31;
    }

    ALGO_CORE_FORCEINLINE uint32_t BeginMainScope() noexcept {
        const uint32_t tag = (depth_ == 0u)
            ? AdvanceMainGen()
            : (kMainBit | (local_gen_ & kTagMask));
        ++depth_;
        return tag;
    }

    ALGO_CORE_FORCEINLINE void EndMainScope() noexcept {
        if (depth_ > 0u) {
            --depth_;
        }
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE bool Lookup(uint32_t tag, const KeyT& key, ValT& out_val) const noexcept {
        if (tag == 0u) return false;
        const Slot& sl = slots_[SlotIndex(key)];
        if (sl.tag == tag && sl.key == key) {
            out_val = sl.val;
            return true;
        }
        return false;
    }

    ALGO_CORE_FORCEINLINE void Store(uint32_t tag, const KeyT& key, const ValT& val) noexcept {
        if (tag == 0u) return;
        Slot& sl = slots_[SlotIndex(key)];
        sl.key = key;
        sl.val = val;
        sl.tag = tag;
    }

    template <typename ComputeFn>
    [[nodiscard]] ALGO_CORE_FORCEINLINE ValT GetOrCompute(
        bool is_main,
        uint64_t global_epoch,
        const KeyT& key,
        ComputeFn&& compute) noexcept(noexcept(compute(key))) {
        const uint32_t tag = AcquireTag(is_main, global_epoch);
        Slot& sl = slots_[SlotIndex(key)];
        if (sl.tag == tag && sl.key == key) {
            return sl.val;
        }
        struct DepthGuard {
            uint32_t* d;
            ~DepthGuard() noexcept {
                if (d) --(*d);
            }
        };
        if (is_main) ++depth_;
        DepthGuard guard{is_main ? &depth_ : nullptr};
        const ValT val = compute(key);
        sl.key = key;
        sl.val = val;
        sl.tag = tag;
        return val;
    }

    void Reset() noexcept {
        std::memset(slots_, 0, sizeof(slots_));
        local_gen_         = 0u;
        depth_             = 0u;
        last_worker_epoch_ = 0ULL;
        last_worker_tag_   = 0u;
        has_worker_epoch_  = false;
        worker_zero_alias_ = false;
    }

    [[nodiscard]] uint32_t MainDepth() const noexcept { return depth_; }
    [[nodiscard]] uint32_t MainLocalGen() const noexcept { return local_gen_; }
};

template <typename KeyT, typename ValT, size_t N = 1024u>
class EpochSeqlockCache {
    static_assert(N >= 1u && (N & (N - 1u)) == 0u,
                  "EpochSeqlockCache N must be a power of 2 >= 1");
    static_assert(std::is_trivially_copyable_v<KeyT> && std::is_trivially_destructible_v<KeyT>,
                  "EpochSeqlockCache KeyT must be trivially copyable and destructible");
    static_assert(std::is_trivially_copyable_v<ValT> && std::is_trivially_destructible_v<ValT>,
                  "EpochSeqlockCache ValT must be trivially copyable and destructible");

    static constexpr size_t kMask = N - 1u;

    struct alignas(64) Slot {
        std::atomic<uint64_t>          seq{0ULL};
        mutable uint64_t               epoch{0ULL};
        detail::MemoAtomicWordBox<KeyT> key{};
        detail::MemoAtomicWordBox<ValT> val{};
    };

    static ALGO_CORE_FORCEINLINE size_t SlotIndex(const KeyT& key) noexcept {
        return static_cast<size_t>(detail::HashMemoKey64(key)) & kMask;
    }

    alignas(64) std::atomic<uint64_t> epoch_{1ULL};
    Slot                              slots_[N]{};

public:
    static constexpr size_t kSize = N;

    [[nodiscard]] uint64_t CurrentEpoch() const noexcept {
        return epoch_.load(std::memory_order_acquire);
    }

    uint64_t Invalidate() noexcept {
        uint64_t next = epoch_.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
        if (next == 0ULL) [[unlikely]] {
            next = epoch_.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
        }
        return next;
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE bool TryLookupOnce(
        uint64_t cur_epoch, const KeyT& key, ValT& out_val) const noexcept {
        if (cur_epoch == 0ULL) return false;
        const Slot& sl = slots_[SlotIndex(key)];
        const uint64_t s0 = sl.seq.load(std::memory_order_acquire);
        if ((s0 & 1ULL) != 0ULL) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t ep = std::atomic_ref<uint64_t>(sl.epoch).load(std::memory_order_relaxed);
        const KeyT     k  = sl.key.LoadRelaxed();
        const ValT     v  = sl.val.LoadRelaxed();
        std::atomic_thread_fence(std::memory_order_acquire);
        if (sl.seq.load(std::memory_order_relaxed) == s0 && ep == cur_epoch && k == key) {
            out_val = v;
            return true;
        }
        return false;
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE bool TryLookupOnce(
        const KeyT& key, ValT& out_val) const noexcept {
        return TryLookupOnce(CurrentEpoch(), key, out_val);
    }

    [[nodiscard]] bool Lookup(
        uint64_t cur_epoch, const KeyT& key, ValT& out_val) const noexcept {
        if (cur_epoch == 0ULL) return false;
        const Slot& sl = slots_[SlotIndex(key)];
        for (int attempt = 0; attempt < 3; ++attempt) {
            const uint64_t s0 = sl.seq.load(std::memory_order_acquire);
            if ((s0 & 1ULL) != 0ULL) {
                detail::MemoCpuPause();
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t ep = std::atomic_ref<uint64_t>(sl.epoch).load(std::memory_order_relaxed);
            const KeyT     k  = sl.key.LoadRelaxed();
            const ValT     v  = sl.val.LoadRelaxed();
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s1 = sl.seq.load(std::memory_order_relaxed);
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

    [[nodiscard]] bool Lookup(const KeyT& key, ValT& out_val) const noexcept {
        return Lookup(CurrentEpoch(), key, out_val);
    }

    void Store(uint64_t cur_epoch, const KeyT& key, const ValT& val) noexcept {
        if (cur_epoch == 0ULL) return;
        Slot& sl = slots_[SlotIndex(key)];
        uint64_t s0 = sl.seq.load(std::memory_order_relaxed);
        if ((s0 & 1ULL) != 0ULL) return;
        if (!sl.seq.compare_exchange_strong(
                s0, s0 + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
        std::atomic_thread_fence(std::memory_order_acq_rel);
        std::atomic_ref<uint64_t>(sl.epoch).store(cur_epoch, std::memory_order_relaxed);
        sl.key.StoreRelaxed(key);
        sl.val.StoreRelaxed(val);
        std::atomic_thread_fence(std::memory_order_release);
        sl.seq.store(s0 + 2ULL, std::memory_order_release);
    }

    void Store(const KeyT& key, const ValT& val) noexcept {
        Store(CurrentEpoch(), key, val);
    }

    void Clear() noexcept {
        (void)Invalidate();
        for (size_t i = 0u; i < N; ++i) {
            Slot& sl = slots_[i];
            uint64_t s0 = sl.seq.load(std::memory_order_relaxed);
            for (uint32_t spin = 0u;;) {
                if ((s0 & 1ULL) != 0ULL) {
                    if ((++spin & 63u) == 0u) {
                        std::this_thread::yield();
                    } else {
                        detail::MemoCpuPause();
                    }
                    s0 = sl.seq.load(std::memory_order_relaxed);
                    continue;
                }
                if (sl.seq.compare_exchange_weak(
                        s0, s0 + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    break;
                }
                if ((++spin & 63u) == 0u) {
                    std::this_thread::yield();
                } else {
                    detail::MemoCpuPause();
                }
            }
            std::atomic_thread_fence(std::memory_order_acq_rel);
            std::atomic_ref<uint64_t>(sl.epoch).store(0ULL, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            sl.seq.store(s0 + 2ULL, std::memory_order_release);
        }
    }
};

}

namespace eng::algo {
using ::algo::Bit31PartitionedTlsMemo;
using ::algo::EpochSeqlockCache;
using ::algo::ScanPredicateMemo;
}
