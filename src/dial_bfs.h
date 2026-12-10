#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace algo_core {

template <typename NodeT, uint32_t MaxCostBuckets>
struct DialBucketQueue {
    static_assert(MaxCostBuckets >= 2u, "DialBucketQueue MaxCostBuckets must be >= 2");

    static constexpr bool     kIsPow2       = (MaxCostBuckets & (MaxCostBuckets - 1u)) == 0u;
    static constexpr uint32_t kMask         = MaxCostBuckets - 1u;
    static constexpr uint32_t kMaskWords    = (MaxCostBuckets + 63u) / 64u;
    static constexpr uint32_t kSummaryWords = (kMaskWords + 63u) / 64u;

    std::vector<NodeT> buckets[MaxCostBuckets];
    uint64_t           nonempty_mask_[kMaskWords]{};
    uint64_t           summary_mask_[kSummaryWords]{};
    uint32_t           cur_cost    = 0u;
    size_t             total_count = 0u;

    [[nodiscard]] static __forceinline uint32_t Ctz64(uint64_t x) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
        unsigned long idx = 0ul;
        _BitScanForward64(&idx, x);
        return static_cast<uint32_t>(idx);
#else
        return static_cast<uint32_t>(std::countr_zero(x));
#endif
    }

    [[nodiscard]] static __forceinline uint32_t BucketIndex(uint32_t cost) noexcept {
        if constexpr (kIsPow2) {
            return cost & kMask;
        } else {
            return cost % MaxCostBuckets;
        }
    }

    __forceinline void SetBucketBit(uint32_t idx) noexcept {
        const uint32_t w = idx >> 6;
        nonempty_mask_[w] |= (1ULL << (idx & 63u));
        if constexpr (kMaskWords > 1u) {
            summary_mask_[w >> 6] |= (1ULL << (w & 63u));
        }
    }

    __forceinline void ClearBucketBit(uint32_t idx) noexcept {
        const uint32_t w = idx >> 6;
        nonempty_mask_[w] &= ~(1ULL << (idx & 63u));
        if constexpr (kMaskWords > 1u) {
            if (nonempty_mask_[w] == 0ULL) {
                summary_mask_[w >> 6] &= ~(1ULL << (w & 63u));
            }
        }
    }

    [[nodiscard]] __forceinline uint32_t FindNextNonEmpty(uint32_t start_idx) const noexcept {
        if constexpr (kMaskWords == 1u) {
            const uint64_t word = nonempty_mask_[0];
            if (word == 0ULL) return MaxCostBuckets;
            const uint64_t tail = word & (~0ULL << start_idx);
            if (tail != 0ULL) return Ctz64(tail);
            return Ctz64(word);
        } else {
            const uint32_t w0 = start_idx >> 6;
            const uint32_t b0 = start_idx & 63u;
            const uint64_t tail = nonempty_mask_[w0] & (~0ULL << b0);
            if (tail != 0ULL) {
                return (w0 << 6) | Ctz64(tail);
            }
            const uint32_t next_w = w0 + 1u;
            if (next_w < kMaskWords) {
                const uint32_t sw0 = next_w >> 6;
                const uint32_t sb0 = next_w & 63u;
                const uint64_t stail = summary_mask_[sw0] & (~0ULL << sb0);
                if (stail != 0ULL) {
                    const uint32_t w = (sw0 << 6) | Ctz64(stail);
                    return (w << 6) | Ctz64(nonempty_mask_[w]);
                }
                for (uint32_t sw = sw0 + 1u; sw < kSummaryWords; ++sw) {
                    const uint64_t sm = summary_mask_[sw];
                    if (sm != 0ULL) {
                        const uint32_t w = (sw << 6) | Ctz64(sm);
                        return (w << 6) | Ctz64(nonempty_mask_[w]);
                    }
                }
            }
            const uint32_t max_sw = w0 >> 6;
            for (uint32_t sw = 0u; sw <= max_sw; ++sw) {
                const uint64_t sm = summary_mask_[sw];
                if (sm != 0ULL) {
                    const uint32_t w = (sw << 6) | Ctz64(sm);
                    return (w << 6) | Ctz64(nonempty_mask_[w]);
                }
            }
            return MaxCostBuckets;
        }
    }

    void Reset(uint32_t initial_cost = 0u) noexcept {
        if (total_count > 0u) {
            for (uint32_t w = 0u; w < kMaskWords; ++w) {
                uint64_t m = nonempty_mask_[w];
                while (m != 0ULL) {
                    const uint32_t bit = Ctz64(m);
                    buckets[(w << 6) | bit].clear();
                    m &= (m - 1ULL);
                }
                nonempty_mask_[w] = 0ULL;
            }
            if constexpr (kMaskWords > 1u) {
                for (uint32_t sw = 0u; sw < kSummaryWords; ++sw) {
                    summary_mask_[sw] = 0ULL;
                }
            }
            total_count = 0u;
        }
        cur_cost = initial_cost;
    }

    void ReservePerBucket(size_t cap) {
        for (uint32_t i = 0u; i < MaxCostBuckets; ++i) {
            buckets[i].reserve(cap);
        }
    }

    // Pushes node at non-negative integer cost.
    // Requires (cost - cur_cost) < MaxCostBuckets while non-empty; returns false on overflow.
    bool Push(uint32_t cost, NodeT node) {
        if (total_count == 0u) {
            cur_cost = cost;
        } else {
            if (cost < cur_cost || (cost - cur_cost) >= MaxCostBuckets) {
                return false;
            }
        }
        const uint32_t idx = BucketIndex(cost);
        auto& b = buckets[idx];
        if (b.empty()) {
            SetBucketBit(idx);
        }
        b.push_back(std::move(node));
        ++total_count;
        return true;
    }

    bool PopMin(uint32_t& out_cost, NodeT& out_node) noexcept {
        if (total_count == 0u) return false;
        const uint32_t start_idx = BucketIndex(cur_cost);
        const uint32_t found_idx = FindNextNonEmpty(start_idx);
        if (found_idx >= MaxCostBuckets) {
            total_count = 0u;
            return false;
        }
        const uint32_t delta = (found_idx >= start_idx)
            ? (found_idx - start_idx)
            : (MaxCostBuckets - start_idx + found_idx);
        cur_cost += delta;
        auto& b = buckets[found_idx];
        out_cost = cur_cost;
        out_node = std::move(b.back());
        b.pop_back();
        if (b.empty()) {
            ClearBucketBit(found_idx);
        }
        --total_count;
        return true;
    }

    [[nodiscard]] __forceinline bool Empty() const noexcept { return total_count == 0u; }
    [[nodiscard]] __forceinline size_t Size() const noexcept { return total_count; }
    [[nodiscard]] __forceinline uint32_t CurrentCost() const noexcept { return cur_cost; }
};

} // namespace algo_core

namespace eng::algo {
using ::algo_core::DialBucketQueue;
} // namespace eng::algo
