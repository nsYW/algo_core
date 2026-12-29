#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace eng::algo {

template<int32_t MaxNodes, class Version>
class ReachabilityMatrix {
    static_assert(MaxNodes > 0 && MaxNodes <= INT32_MAX - 63);
    static constexpr int32_t kWords = (MaxNodes + 63) / 64;
    Version version;
    std::atomic<uint64_t> ready_epoch{0};
    std::atomic<const void*> owner_key{nullptr};
    std::atomic<uintptr_t> storage_key{0};
    std::atomic<int32_t> node_count{0};
    std::atomic<bool> valid{false};
    std::atomic<uint64_t> reach[MaxNodes][kWords]{};
    SRWLOCK writer = SRWLOCK_INIT;
    uint64_t scratch[MaxNodes][kWords]{};

public:
    void Invalidate() noexcept {
        AcquireSRWLockExclusive(&writer);
        storage_key.store(0, std::memory_order_release);
        ReleaseSRWLockExclusive(&writer);
    }

    template<class Epoch, class Visit>
    __forceinline bool TryQuery(const void* owner, uintptr_t storage, int32_t node_cnt, size_t src, size_t target,
                  Epoch current_epoch, Visit visit, bool& result) noexcept {
        if (!storage || node_cnt <= 0 || node_cnt > MaxNodes ||
            src >= static_cast<size_t>(node_cnt) || target >= static_cast<size_t>(node_cnt)) return false;
        const uint64_t ses = current_epoch();
        constexpr auto relaxed = std::memory_order_relaxed;
        uint64_t start;
        if (version.TryReadBegin(start) && Matches(owner, storage, node_cnt, ses)) {
            const bool readable = valid.load(relaxed);
            const bool value = readable && Lookup(src, target);
            if (!version.ReadRetry(start)) {
                if (!readable || ses != current_epoch()) return false;
                result = value;
                return true;
            }
        }

        return QuerySlow(owner, storage, node_cnt, src, target, ses, current_epoch, visit, result);
    }

private:
    __forceinline bool Matches(const void* owner, uintptr_t storage, int32_t node_cnt, uint64_t ses) const noexcept {
        constexpr auto relaxed = std::memory_order_relaxed;
        return ready_epoch.load(relaxed) == ses && owner_key.load(relaxed) == owner &&
               storage_key.load(relaxed) == storage && node_count.load(relaxed) == node_cnt;
    }

    __forceinline bool Lookup(size_t src, size_t target) const noexcept {
        return (reach[src][target >> 6].load(std::memory_order_relaxed) & (1ULL << (target & 63u))) != 0;
    }

    template<class Epoch, class Visit>
    __declspec(noinline) bool QuerySlow(const void* owner, uintptr_t storage, int32_t node_cnt,
                                       size_t src, size_t target, uint64_t ses,
                                       Epoch& current_epoch, Visit& visit, bool& result) noexcept {
        constexpr auto relaxed = std::memory_order_relaxed;
        AcquireSRWLockExclusive(&writer);
        if (!Matches(owner, storage, node_cnt, ses) && ses == current_epoch()) {
            std::memset(scratch, 0, sizeof(scratch));
            bool ok = true;
            const int32_t words = (node_cnt + 63) >> 6;
            for (int32_t i = 0; i < node_cnt && ok; ++i) {
                scratch[i][i >> 6] |= (1ULL << (i & 63));
                ok = visit(i, [&](int32_t to) noexcept {
                    if (static_cast<uint32_t>(to) >= static_cast<uint32_t>(node_cnt)) return false;
                    scratch[i][to >> 6] |= 1ULL << (to & 63);
                    return true;
                });
            }
            if (ok) {
                for (int32_t k = 0; k < node_cnt; ++k) {
                    const uint32_t kw = static_cast<uint32_t>(k) >> 6;
                    const uint64_t km = 1ULL << (static_cast<uint32_t>(k) & 63u);
                    for (int32_t i = 0; i < node_cnt; ++i) {
                        if (scratch[i][kw] & km) {
                            for (int32_t w = 0; w < words; ++w) {
                                scratch[i][w] |= scratch[k][w];
                            }
                        }
                    }
                }
            }
            typename Version::WriteGuard publish(version);
            std::atomic_thread_fence(std::memory_order_release);
            ready_epoch.store(ses, relaxed);
            owner_key.store(owner, relaxed);
            storage_key.store(storage, relaxed);
            node_count.store(node_cnt, relaxed);
            valid.store(ok, relaxed);
            if (ok) {
                for (int32_t i = 0; i < node_cnt; ++i)
                    for (int32_t w = 0; w < words; ++w)
                        reach[i][w].store(scratch[i][w], relaxed);
            }
        }
        const bool res = valid.load(relaxed) && ses == current_epoch();
        if (res) result = Lookup(src, target);
        ReleaseSRWLockExclusive(&writer);
        return res;
    }
};

}
