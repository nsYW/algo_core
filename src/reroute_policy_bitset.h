#pragma once

#include "fast_primitives.h"
#include "q16_transcendental.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace eng::algo {

// ============================================================================
// 1. Compact Stack-Allocated Policy Bitset (default 640 bits = 80 bytes).
//    Stores disabled flags in contiguous 64-bit words with FNV-1a 64 hash.
// ============================================================================
template <size_t MaxBits = 640u>
struct PolicyBitset {
    static_assert(MaxBits >= 64u && (MaxBits % 64u) == 0u, "MaxBits must be a positive multiple of 64");
    static constexpr size_t kWords = MaxBits / 64u;

    std::array<uint64_t, kWords> disabled_words{};

    constexpr void ClearAll() noexcept {
        disabled_words.fill(0ULL);
    }

    constexpr void SetDisabled(size_t bit, bool disabled = true) noexcept {
        if (bit >= MaxBits) return;
        const uint64_t mask = 1ULL << (bit & 63u);
        if (disabled) {
            disabled_words[bit >> 6] |= mask;
        } else {
            disabled_words[bit >> 6] &= ~mask;
        }
    }

    [[nodiscard]] constexpr bool IsDisabled(size_t bit) const noexcept {
        if (bit >= MaxBits) return false;
        return (disabled_words[bit >> 6] & (1ULL << (bit & 63u))) != 0ULL;
    }

    [[nodiscard]] constexpr bool IsEnabled(size_t bit) const noexcept {
        return !IsDisabled(bit);
    }

    [[nodiscard]] constexpr size_t CountDisabled(size_t active_bits = MaxBits) const noexcept {
        const size_t limit = (std::min)(active_bits, MaxBits);
        size_t cnt = 0u;
        const size_t full_words = limit >> 6;
        for (size_t w = 0u; w < full_words; ++w) {
            cnt += static_cast<size_t>(std::popcount(disabled_words[w]));
        }
        const size_t rem = limit & 63u;
        if (rem > 0u) {
            const uint64_t tail_mask = (1ULL << rem) - 1ULL;
            cnt += static_cast<size_t>(std::popcount(disabled_words[full_words] & tail_mask));
        }
        return cnt;
    }

    [[nodiscard]] constexpr uint64_t ComputeFnv64() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (uint64_t w : disabled_words) {
            h ^= w;
            h *= 1099511628211ULL;
        }
        return h;
    }
};

// ============================================================================
// 2. Pure Q16.16 Theorem-2 Conserved Flux Rerouting Compensator.
//
// Given per-channel total vs. surviving flux under a PolicyBitset and a
// row-stochastic semantic substitution matrix T[src][dst] in Q16.16:
//   - Computes smooth harmonic intra-channel gain g_c in [1.0, max_intra_gain]
//   - Reroutes residual deficit (1 - rho_c * g_c) * E0_c across legal channels
//   - Bounds final gain strictly inside [1.0, max_total_gain] (zero NaN/div0
//     even under 100% lockdown).
// ============================================================================
template <size_t NumChannels>
class ConservedRerouteCompensatorQ16 {
    static_assert(NumChannels >= 1u && NumChannels <= 32u, "NumChannels must be in [1, 32]");

public:
    struct Result {
        std::array<int32_t, NumChannels> survival_q16{};
        std::array<int32_t, NumChannels> gain_q16{};
        int32_t conserved_flux_ratio_q16 = q16::kOne;
        bool all_blocked = false;
    };

    [[nodiscard]] static Result Compute(
        const std::array<int64_t, NumChannels>& total_flux_q16,
        const std::array<int64_t, NumChannels>& active_flux_q16,
        const std::array<std::array<int32_t, NumChannels>, NumChannels>& subst_q16,
        int32_t max_intra_gain_q16 = 163840,   // 2.50x
        int32_t max_total_gain_q16 = 196608) noexcept {  // 3.00x
        Result res{};
        std::array<int32_t, NumChannels> intra_gain_q16{};
        std::array<int64_t, NumChannels> deficit_q16{};

        // inv_g2_q16 = 65536 / (max_intra_gain)^2
        const int64_t g_sq_q16 = (static_cast<int64_t>(max_intra_gain_q16) * max_intra_gain_q16) >> 16;
        const int64_t inv_g2_q16 = (g_sq_q16 > 0) ? ((static_cast<int64_t>(q16::kOne) << 16) / g_sq_q16) : 10486LL;

        int64_t total_before = 0;
        int64_t total_active = 0;
        for (size_t c = 0u; c < NumChannels; ++c) {
            const int64_t e0 = (std::max)(0LL, total_flux_q16[c]);
            const int64_t ea = std::clamp(active_flux_q16[c], 0LL, e0);
            total_before += e0;
            total_active += ea;

            if (e0 <= 0) {
                res.survival_q16[c] = q16::kOne;
                intra_gain_q16[c] = q16::kOne;
                deficit_q16[c] = 0;
                continue;
            }

            const int64_t rho = (ea << 16) / e0;
            res.survival_q16[c] = static_cast<int32_t>(std::clamp(rho, 0LL, static_cast<int64_t>(q16::kOne)));

            // denom = sqrt(rho^2 + inv_g2 * (1 - rho^2)) in Q16 via ExactISqrt64
            const int64_t rho2_q16 = (rho * rho) >> 16;
            const int64_t inside_q16 = rho2_q16 + ((inv_g2_q16 * (q16::kOne - rho2_q16)) >> 16);
            const uint64_t scaled_q32 = static_cast<uint64_t>((std::max)(1LL, inside_q16)) << 16;
            const uint64_t denom_q16 = (std::max)(1ULL, ExactISqrt64(scaled_q32));

            int64_t g = (static_cast<int64_t>(q16::kOne) << 16) / static_cast<int64_t>(denom_q16);
            g = std::clamp(g, static_cast<int64_t>(q16::kOne), static_cast<int64_t>(max_intra_gain_q16));
            intra_gain_q16[c] = static_cast<int32_t>(g);

            const int64_t achieved = (ea * g) >> 16;
            deficit_q16[c] = (e0 > achieved) ? (e0 - achieved) : 0LL;
        }

        res.all_blocked = (total_before > 0 && total_active == 0);
        int64_t total_after = 0;

        for (size_t j = 0u; j < NumChannels; ++j) {
            const int64_t ea_j = std::clamp(active_flux_q16[j], 0LL, (std::max)(0LL, total_flux_q16[j]));
            if (ea_j <= 0) {
                res.gain_q16[j] = q16::kOne;
                continue;
            }

            int64_t redirected = 0;
            for (size_t c = 0u; c < NumChannels; ++c) {
                if (deficit_q16[c] <= 0) continue;
                const int64_t t_cj = (std::max)(0, subst_q16[c][j]);
                if (t_cj <= 0) continue;

                int64_t norm_sum = 0;
                for (size_t k = 0u; k < NumChannels; ++k) {
                    if (active_flux_q16[k] > 0 && subst_q16[c][k] > 0) {
                        norm_sum += static_cast<int64_t>(subst_q16[c][k]);
                    }
                }
                if (norm_sum > 0) {
                    redirected += (deficit_q16[c] * t_cj) / norm_sum;
                }
            }

            const int64_t extra_gain = (redirected << 16) / ea_j;
            const int64_t g_hat = std::clamp(
                static_cast<int64_t>(intra_gain_q16[j]) + extra_gain,
                static_cast<int64_t>(q16::kOne),
                static_cast<int64_t>(max_total_gain_q16));
            res.gain_q16[j] = static_cast<int32_t>(g_hat);
            total_after += (ea_j * g_hat) >> 16;
        }

        res.conserved_flux_ratio_q16 = (total_before > 0)
            ? static_cast<int32_t>((std::min)(static_cast<int64_t>(q16::kOne), (total_after << 16) / total_before))
            : q16::kOne;
        return res;
    }
};

// ============================================================================
// 3. Wait-Free Per-Entity Fixed-Width Bitmask Fast-Path Index
//    (Default: 6 x uint64_t = 384 feature/effect bits per entity).
//
// Designed for lock-free O(1) negative-lookup short-circuiting on hot queries
// (e.g., querying whether entity E possesses any active modifier in group G).
// ============================================================================
template <size_t WordsPerEntity = 6u>
class FlatWaitFreeMaskIndex {
    static_assert(WordsPerEntity >= 1u && WordsPerEntity <= 16u, "WordsPerEntity must be in [1, 16]");

public:
    static constexpr size_t kBitsPerEntity = WordsPerEntity * 64u;

    FlatWaitFreeMaskIndex() = default;

    explicit FlatWaitFreeMaskIndex(size_t entity_capacity) {
        ReserveEntities(entity_capacity);
    }

    void ReserveEntities(size_t entity_capacity) {
        words_.assign(entity_capacity * WordsPerEntity, 0ULL);
        entity_cap_ = entity_capacity;
    }

    void ClearAll() noexcept {
        std::fill(words_.begin(), words_.end(), 0ULL);
        epoch_.fetch_add(1u, std::memory_order_release);
    }

    void ClearEntity(size_t entity_id) noexcept {
        if (entity_id >= entity_cap_) return;
        const size_t base = entity_id * WordsPerEntity;
        for (size_t w = 0u; w < WordsPerEntity; ++w) {
            words_[base + w] = 0ULL;
        }
    }

    void SetBit(size_t entity_id, size_t bit_idx) noexcept {
        if (entity_id >= entity_cap_ || bit_idx >= kBitsPerEntity) return;
        words_[entity_id * WordsPerEntity + (bit_idx >> 6)] |= (1ULL << (bit_idx & 63u));
    }

    void ClearBit(size_t entity_id, size_t bit_idx) noexcept {
        if (entity_id >= entity_cap_ || bit_idx >= kBitsPerEntity) return;
        words_[entity_id * WordsPerEntity + (bit_idx >> 6)] &= ~(1ULL << (bit_idx & 63u));
    }

    [[nodiscard]] bool TestBit(size_t entity_id, size_t bit_idx) const noexcept {
        if (entity_id >= entity_cap_ || bit_idx >= kBitsPerEntity) return false;
        return (words_[entity_id * WordsPerEntity + (bit_idx >> 6)] & (1ULL << (bit_idx & 63u))) != 0ULL;
    }

    [[nodiscard]] bool HasAnyBit(size_t entity_id) const noexcept {
        if (entity_id >= entity_cap_) return false;
        const size_t base = entity_id * WordsPerEntity;
        uint64_t acc = 0ULL;
        for (size_t w = 0u; w < WordsPerEntity; ++w) acc |= words_[base + w];
        return acc != 0ULL;
    }

    [[nodiscard]] bool IntersectsMask(
        size_t entity_id,
        const std::array<uint64_t, WordsPerEntity>& query_mask) const noexcept {
        if (entity_id >= entity_cap_) return false;
        const size_t base = entity_id * WordsPerEntity;
        uint64_t acc = 0ULL;
        for (size_t w = 0u; w < WordsPerEntity; ++w) {
            acc |= (words_[base + w] & query_mask[w]);
        }
        return acc != 0ULL;
    }

    [[nodiscard]] uint32_t Epoch() const noexcept {
        return epoch_.load(std::memory_order_acquire);
    }

private:
    size_t entity_cap_ = 0u;
    std::vector<uint64_t> words_;
    std::atomic<uint32_t> epoch_{1u};
};

}  // namespace eng::algo
