#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace eng::algo {

namespace sampler_detail {

inline uint32_t Ctz64(uint64_t x) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t n = 0u;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

inline uint32_t FloorLog2U64(uint64_t x) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long msb = 0;
    _BitScanReverse64(&msb, x);
    return static_cast<uint32_t>(msb);
#elif defined(__GNUC__) || defined(__clang__)
    return 63u - static_cast<uint32_t>(__builtin_clzll(x));
#else
    uint32_t r = 0u;
    while (x > 1ULL) {
        x >>= 1;
        ++r;
    }
    return r;
#endif
}

inline size_t BitFloorSize(size_t n) noexcept {
    if (n == 0u) return 0u;
    return static_cast<size_t>(1ULL << FloorLog2U64(static_cast<uint64_t>(n)));
}

constexpr uint64_t SplitMix64Step(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

} // namespace sampler_detail

[[nodiscard]] inline uint64_t LemireBoundedU64(uint64_t rng_val, uint64_t range) noexcept {
    if (range == 0ULL) return 0ULL;
#if defined(__SIZEOF_INT128__)
    return static_cast<uint64_t>((static_cast<unsigned __int128>(rng_val) * range) >> 64);
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0ULL;
    (void)_umul128(rng_val, range, &hi);
    return hi;
#else
    // Portable 64x64 -> high 64-bit fallback
    const uint64_t a0 = rng_val & 0xFFFFFFFFULL;
    const uint64_t a1 = rng_val >> 32;
    const uint64_t b0 = range & 0xFFFFFFFFULL;
    const uint64_t b1 = range >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

// Pure-integer Vose Alias Table (scaled[i] = w[i] * N against threshold S = sum(w[i])).
class alignas(8) DeterministicAliasTable {
public:
    DeterministicAliasTable() = default;

    void Build(std::span<const uint32_t> weights) {
        Build(weights.data(), weights.size());
    }

    void Build(const uint32_t* weights, size_t n) {
        n_   = static_cast<uint32_t>(n);
        sum_ = 0ULL;
        prob_.assign(n, 0ULL);
        alias_.assign(n, 0u);
        if (n == 0u || weights == nullptr) {
            n_ = 0u;
            return;
        }
        for (size_t i = 0u; i < n; ++i) {
            sum_ += static_cast<uint64_t>(weights[i]);
        }
        if (sum_ == 0ULL) return;

        std::vector<uint64_t> scaled(n);
        std::vector<uint32_t> small_stk;
        std::vector<uint32_t> large_stk;
        small_stk.reserve(n);
        large_stk.reserve(n);

        for (uint32_t i = 0u; i < n_; ++i) {
            scaled[i] = static_cast<uint64_t>(weights[i]) * static_cast<uint64_t>(n_);
            if (scaled[i] < sum_) {
                small_stk.push_back(i);
            } else {
                large_stk.push_back(i);
            }
        }

        while (!small_stk.empty() && !large_stk.empty()) {
            const uint32_t l = small_stk.back();
            small_stk.pop_back();
            const uint32_t g = large_stk.back();
            large_stk.pop_back();

            prob_[l]  = scaled[l];
            alias_[l] = g;
            // Overflow-safe exact integer update: scaled[g] >= sum_ and scaled[l] < sum_,
            // so (scaled[g] - sum_) + scaled[l] < scaled[g] never overflows uint64_t.
            scaled[g] = (scaled[g] - sum_) + scaled[l];
            if (scaled[g] < sum_) {
                small_stk.push_back(g);
            } else {
                large_stk.push_back(g);
            }
        }

        while (!large_stk.empty()) {
            const uint32_t g = large_stk.back();
            large_stk.pop_back();
            prob_[g]  = sum_;
            alias_[g] = g;
        }
        while (!small_stk.empty()) {
            const uint32_t l = small_stk.back();
            small_stk.pop_back();
            prob_[l]  = sum_;
            alias_[l] = l;
        }
    }

    [[nodiscard]] uint32_t Sample(uint64_t u64_rng) const noexcept {
        if (n_ == 0u || sum_ == 0ULL) return 0u;
        uint64_t s       = u64_rng;
        const uint64_t r2 = sampler_detail::SplitMix64Step(s);
        return Sample(u64_rng, r2);
    }

    [[nodiscard]] uint32_t Sample(uint64_t r1, uint64_t r2) const noexcept {
        if (n_ == 0u || sum_ == 0ULL) return 0u;
        const uint32_t idx = static_cast<uint32_t>(LemireBoundedU64(r1, static_cast<uint64_t>(n_)));
        const uint64_t u   = LemireBoundedU64(r2, sum_);
        return (u < prob_[idx]) ? idx : alias_[idx];
    }

    [[nodiscard]] bool Empty() const noexcept { return n_ == 0u || sum_ == 0ULL; }
    [[nodiscard]] uint32_t Size() const noexcept { return n_; }
    [[nodiscard]] uint64_t TotalWeight() const noexcept { return sum_; }
    [[nodiscard]] const std::vector<uint64_t>& ProbTable() const noexcept { return prob_; }
    [[nodiscard]] const std::vector<uint32_t>& AliasTable() const noexcept { return alias_; }

private:
    uint32_t              n_   = 0u;
    uint64_t              sum_ = 0ULL;
    std::vector<uint64_t> prob_;
    std::vector<uint32_t> alias_;
};

class alignas(8) WeightedFenwickSampler {
public:
    WeightedFenwickSampler() = default;
    explicit WeightedFenwickSampler(size_t n) { Init(n); }

    void Init(size_t n) {
        n_        = n;
        max_step_ = sampler_detail::BitFloorSize(n_);
        total_    = 0ULL;
        weights_.assign(n_, 0ULL);
        const size_t bit_cap = (max_step_ == 0u) ? 1u : (max_step_ << 1);
        bit_.assign(bit_cap, (std::numeric_limits<uint64_t>::max)());
        bit_[0] = 0ULL;
        for (size_t i = 1u; i <= n_; ++i) {
            bit_[i] = 0ULL;
        }
    }

    void Build(std::span<const uint64_t> weights) {
        Build(weights.data(), weights.size());
    }

    void Build(const uint64_t* weights, size_t n) {
        Init(n);
        if (n_ == 0u || weights == nullptr) return;

        for (size_t i = 1u; i <= n_; ++i) {
            const uint64_t w = weights[i - 1u];
            weights_[i - 1u] = w;
            bit_[i] += w;
            total_  += w;
            const size_t parent = i + (i & (~i + 1u));
            if (parent <= n_) {
                bit_[parent] += bit_[i];
            }
        }
    }

    // O(log N) incremental weight delta (clamps cleanly at 0 if delta < -weights_[index]).
    void AddWeight(size_t index, int64_t delta) noexcept {
        if (index >= n_ || delta == 0) return;
        const uint64_t old_w = weights_[index];
        uint64_t new_w       = old_w;
        if (delta > 0) {
            new_w = old_w + static_cast<uint64_t>(delta);
        } else {
            const uint64_t sub = 0ULL - static_cast<uint64_t>(delta);
            new_w = (sub >= old_w) ? 0ULL : (old_w - sub);
        }
        SetWeight(index, new_w);
    }

    void SetWeight(size_t index, uint64_t new_w) noexcept {
        if (index >= n_) return;
        const uint64_t old_w = weights_[index];
        if (new_w == old_w) return;
        weights_[index] = new_w;

        if (new_w > old_w) {
            const uint64_t add = new_w - old_w;
            total_ += add;
            for (size_t i = index + 1u; i <= n_; i += (i & (~i + 1u))) {
                bit_[i] += add;
            }
        } else {
            const uint64_t sub = old_w - new_w;
            total_ -= sub;
            for (size_t i = index + 1u; i <= n_; i += (i & (~i + 1u))) {
                bit_[i] -= sub;
            }
        }
    }

    // O(log N) branchless power-of-2 descent: u64_target in [0, TotalWeight()).
    // Unused tail entries in bit_ hold UINT64_MAX so every read is in-bounds and branchless.
    [[nodiscard]] size_t SampleByPrefix(uint64_t u64_target) const noexcept {
        if (n_ == 0u || total_ == 0ULL) return 0u;
        if (u64_target >= total_) {
            u64_target = total_ - 1ULL;
        }
        size_t idx = 0u;
        for (size_t step = max_step_; step > 0u; step >>= 1) {
            const size_t next = idx + step;
            const uint64_t v  = bit_[next];
            const bool take   = (v <= u64_target);
            u64_target       -= take ? v : 0ULL;
            idx               = take ? next : idx;
        }
        return idx;
    }

    [[nodiscard]] size_t Sample(uint64_t u64_rng) const noexcept {
        if (n_ == 0u || total_ == 0ULL) return 0u;
        return SampleByPrefix(LemireBoundedU64(u64_rng, total_));
    }

    [[nodiscard]] uint64_t Weight(size_t index) const noexcept {
        return (index < n_) ? weights_[index] : 0ULL;
    }
    [[nodiscard]] uint64_t TotalWeight() const noexcept { return total_; }
    [[nodiscard]] size_t Size() const noexcept { return n_; }

private:
    size_t                n_        = 0u;
    size_t                max_step_ = 0u;
    uint64_t              total_    = 0ULL;
    std::vector<uint64_t> weights_;
    std::vector<uint64_t> bit_; // 1-indexed, padded to 2 * max_step_ with UINT64_MAX sentinels
};

// O(1) update / O(1) expected rejection sampler across 64 log2-weight buckets (accept prob >= 1/2).
class alignas(8) PowerOfTwoDynamicSampler {
public:
    static constexpr uint32_t kNumBuckets    = 64u;
    static constexpr int8_t   kNoBucket      = -1;

    PowerOfTwoDynamicSampler() = default;
    explicit PowerOfTwoDynamicSampler(size_t n) { Init(n); }

    void Init(size_t n) {
        w_.assign(n, 0ULL);
        bucket_id_.assign(n, kNoBucket);
        slot_in_bucket_.assign(n, 0u);
        for (uint32_t b = 0u; b < kNumBuckets; ++b) {
            buckets_[b].clear();
            bucket_sum_[b] = 0ULL;
        }
        active_mask_  = 0ULL;
        total_weight_ = 0ULL;
    }

    void Build(std::span<const uint64_t> weights) {
        Build(weights.data(), weights.size());
    }

    void Build(const uint64_t* weights, size_t n) {
        Init(n);
        if (weights == nullptr) return;
        for (size_t i = 0u; i < n; ++i) {
            if (weights[i] > 0ULL) {
                SetWeight(static_cast<uint32_t>(i), weights[i]);
            }
        }
    }

    void SetWeight(uint32_t item, uint64_t new_w) {
        if (item >= w_.size()) return;
        const uint64_t old_w = w_[item];
        if (new_w == old_w) return;

        const int8_t old_b = bucket_id_[item];
        const int8_t new_b = (new_w > 0ULL)
                                 ? static_cast<int8_t>(sampler_detail::FloorLog2U64(new_w))
                                 : kNoBucket;

        if (old_b == new_b) {
            if (old_b >= 0) {
                const uint32_t ub = static_cast<uint32_t>(old_b);
                if (new_w > old_w) {
                    const uint64_t diff = new_w - old_w;
                    bucket_sum_[ub] += diff;
                    total_weight_   += diff;
                } else {
                    const uint64_t diff = old_w - new_w;
                    bucket_sum_[ub] -= diff;
                    total_weight_   -= diff;
                }
            }
            w_[item] = new_w;
            return;
        }

        if (old_b >= 0) {
            const uint32_t ub        = static_cast<uint32_t>(old_b);
            auto& vec                = buckets_[ub];
            const uint32_t pos       = slot_in_bucket_[item];
            const uint32_t last_item = vec.back();
            vec[pos]                 = last_item;
            slot_in_bucket_[last_item] = pos;
            vec.pop_back();

            bucket_sum_[ub] -= old_w;
            total_weight_   -= old_w;
            if (vec.empty()) {
                bucket_sum_[ub] = 0ULL;
                active_mask_ &= ~(1ULL << ub);
            }
        }

        w_[item]         = new_w;
        bucket_id_[item] = new_b;
        if (new_b >= 0) {
            const uint32_t ub      = static_cast<uint32_t>(new_b);
            auto& vec              = buckets_[ub];
            slot_in_bucket_[item]  = static_cast<uint32_t>(vec.size());
            vec.push_back(item);
            bucket_sum_[ub] += new_w;
            total_weight_   += new_w;
            active_mask_    |= (1ULL << ub);
        }
    }

    void AddWeight(uint32_t item, int64_t delta) {
        if (item >= w_.size() || delta == 0) return;
        const uint64_t old_w = w_[item];
        uint64_t new_w       = old_w;
        if (delta > 0) {
            new_w = old_w + static_cast<uint64_t>(delta);
        } else {
            const uint64_t sub = 0ULL - static_cast<uint64_t>(delta);
            new_w = (sub >= old_w) ? 0ULL : (old_w - sub);
        }
        SetWeight(item, new_w);
    }

    template <typename RngFn>
    [[nodiscard]] uint32_t SampleWithRng(RngFn&& next_u64) const noexcept {
        if (total_weight_ == 0ULL || active_mask_ == 0ULL) return 0u;

        uint64_t r        = LemireBoundedU64(next_u64(), total_weight_);
        uint64_t mask     = active_mask_;
        uint32_t chosen_b = sampler_detail::Ctz64(mask);
        while (mask != 0ULL) {
            const uint32_t b = sampler_detail::Ctz64(mask);
            chosen_b         = b;
            if (r < bucket_sum_[b]) break;
            r -= bucket_sum_[b];
            mask &= (mask - 1ULL);
        }

        const auto& vec   = buckets_[chosen_b];
        const size_t sz   = vec.size();
        const uint64_t um = (chosen_b < 63u) ? ((1ULL << (chosen_b + 1u)) - 1ULL) : ~0ULL;

        for (;;) {
            const size_t slot   = static_cast<size_t>(LemireBoundedU64(next_u64(), static_cast<uint64_t>(sz)));
            const uint32_t cand = vec[slot];
            const uint64_t u    = next_u64() & um;
            if (u < w_[cand]) {
                return cand;
            }
        }
    }

    [[nodiscard]] uint32_t Sample(uint64_t u64_rng) const noexcept {
        uint64_t state = u64_rng;
        return SampleWithRng([&]() noexcept {
            return sampler_detail::SplitMix64Step(state);
        });
    }

    [[nodiscard]] uint64_t Weight(uint32_t item) const noexcept {
        return (item < w_.size()) ? w_[item] : 0ULL;
    }
    [[nodiscard]] uint64_t TotalWeight() const noexcept { return total_weight_; }
    [[nodiscard]] size_t Size() const noexcept { return w_.size(); }
    [[nodiscard]] uint64_t ActiveBucketMask() const noexcept { return active_mask_; }

private:
    std::vector<uint64_t>                       w_;
    std::vector<int8_t>                         bucket_id_;
    std::vector<uint32_t>                       slot_in_bucket_;
    std::array<std::vector<uint32_t>, 64u>      buckets_{};
    std::array<uint64_t, 64u>                   bucket_sum_{};
    uint64_t                                    active_mask_  = 0ULL;
    uint64_t                                    total_weight_ = 0ULL;
};

} // namespace eng::algo
