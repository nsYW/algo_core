#pragma once

#include "algo_bit_ops.h"
#include "fast_primitives.h"
#include "q16_transcendental.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace eng::algo {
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

    [[nodiscard]] constexpr uint64_t ComputeHash64() const noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(MaxBits);
        for (uint64_t w : disabled_words) {
            h = bits::Mix64(h ^ (w + 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u)));
        }
        return h;
    }

    [[nodiscard]] constexpr uint64_t ComputeFnv64() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (uint64_t w : disabled_words) {
            h ^= w;
            h *= 1099511628211ULL;
            h = bits::Mix64(h);
        }
        return h;
    }
};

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
        int32_t max_intra_gain_q16 = 163840,
        int32_t max_total_gain_q16 = 196608,
        int32_t max_waterfill_passes = 4) noexcept {
        Result res{};
        const int32_t safe_intra = (std::max)(q16::kOne, max_intra_gain_q16);
        const int32_t safe_total = (std::max)(safe_intra, max_total_gain_q16);
        const int32_t passes = std::clamp(max_waterfill_passes, 1, 8);

        std::array<uint64_t, NumChannels> ea{};
        std::array<int32_t, NumChannels> intra_gain_q16{};
        std::array<uint64_t, NumChannels> deficit{};
        std::array<uint64_t, NumChannels> headroom{};
        std::array<uint64_t, NumChannels> allocated{};

        const uint64_t g_sq_q16 = bits::MulDivU64Sat(
            static_cast<uint64_t>(safe_intra), static_cast<uint64_t>(safe_intra), static_cast<uint64_t>(q16::kOne));
        const int64_t inv_g2_q16 = (g_sq_q16 > 0ULL)
            ? static_cast<int64_t>(((static_cast<uint64_t>(q16::kOne) << 16u) + (g_sq_q16 >> 1u)) / g_sq_q16)
            : 10486LL;

        uint64_t total_before = 0ULL;
        uint64_t total_active = 0ULL;

        for (size_t c = 0u; c < NumChannels; ++c) {
            const uint64_t e0 = (total_flux_q16[c] > 0) ? static_cast<uint64_t>(total_flux_q16[c]) : 0ULL;
            const uint64_t raw_ea = (active_flux_q16[c] > 0) ? static_cast<uint64_t>(active_flux_q16[c]) : 0ULL;
            ea[c] = (std::min)(raw_ea, e0);
            total_before += e0;
            total_active += ea[c];

            if (e0 == 0ULL) {
                res.survival_q16[c] = q16::kOne;
                intra_gain_q16[c] = q16::kOne;
                deficit[c] = 0ULL;
                headroom[c] = 0ULL;
                continue;
            }

            const uint64_t rho_u64 = bits::MulDivU64Sat(ea[c], static_cast<uint64_t>(q16::kOne), e0);
            const int64_t rho = static_cast<int64_t>((std::min)(rho_u64, static_cast<uint64_t>(q16::kOne)));
            res.survival_q16[c] = static_cast<int32_t>(rho);

            const int64_t rho2_q16 = (rho * rho) >> 16;
            const int64_t inside_q16 = rho2_q16 + ((inv_g2_q16 * (static_cast<int64_t>(q16::kOne) - rho2_q16)) >> 16);
            const uint64_t scaled_q32 = static_cast<uint64_t>((std::max)(1LL, inside_q16)) << 16u;
            const uint64_t denom_q16 = (std::max)(1ULL, ExactISqrt64(scaled_q32));

            int64_t g = static_cast<int64_t>((static_cast<uint64_t>(q16::kOne) << 16u) / denom_q16);
            g = std::clamp(g, static_cast<int64_t>(q16::kOne), static_cast<int64_t>(safe_intra));
            intra_gain_q16[c] = static_cast<int32_t>(g);

            const uint64_t achieved = bits::MulDivU64Sat(ea[c], static_cast<uint64_t>(g), static_cast<uint64_t>(q16::kOne));
            deficit[c] = (e0 > achieved) ? (e0 - achieved) : 0ULL;
            headroom[c] = (ea[c] > 0ULL && safe_total > intra_gain_q16[c])
                ? bits::MulDivU64Sat(
                      ea[c],
                      static_cast<uint64_t>(safe_total - intra_gain_q16[c]),
                      static_cast<uint64_t>(q16::kOne))
                : 0ULL;
        }

        res.all_blocked = (total_before > 0ULL && total_active == 0ULL);

        if (!res.all_blocked && NumChannels > 1u) {
            for (int32_t pass = 0; pass < passes; ++pass) {
                std::array<uint64_t, NumChannels> row_norm{};
                bool any_deficit = false;
                for (size_t c = 0u; c < NumChannels; ++c) {
                    if (deficit[c] == 0ULL) continue;
                    uint64_t norm = 0ULL;
                    for (size_t k = 0u; k < NumChannels; ++k) {
                        if (k == c || headroom[k] == 0ULL) continue;
                        if (subst_q16[c][k] > 0) norm += static_cast<uint64_t>(subst_q16[c][k]);
                    }
                    row_norm[c] = norm;
                    if (norm > 0ULL) any_deficit = true;
                }
                if (!any_deficit) break;

                std::array<uint64_t, NumChannels> inflow{};
                for (size_t c = 0u; c < NumChannels; ++c) {
                    if (deficit[c] == 0ULL || row_norm[c] == 0ULL) continue;
                    for (size_t j = 0u; j < NumChannels; ++j) {
                        if (j == c || headroom[j] == 0ULL || subst_q16[c][j] <= 0) continue;
                        inflow[j] += bits::MulDivU64Sat(
                            deficit[c], static_cast<uint64_t>(subst_q16[c][j]), row_norm[c]);
                    }
                }

                std::array<uint64_t, NumChannels> rejected_inflow{};
                bool any_saturated = false;
                for (size_t j = 0u; j < NumChannels; ++j) {
                    if (inflow[j] == 0ULL) continue;
                    if (inflow[j] <= headroom[j]) {
                        allocated[j] += inflow[j];
                        headroom[j] -= inflow[j];
                    } else {
                        allocated[j] += headroom[j];
                        rejected_inflow[j] = inflow[j] - headroom[j];
                        headroom[j] = 0ULL;
                        any_saturated = true;
                    }
                }
                if (!any_saturated) break;

                std::array<uint64_t, NumChannels> next_deficit{};
                for (size_t c = 0u; c < NumChannels; ++c) {
                    if (deficit[c] == 0ULL || row_norm[c] == 0ULL) continue;
                    uint64_t returned = 0ULL;
                    for (size_t j = 0u; j < NumChannels; ++j) {
                        if (j == c || rejected_inflow[j] == 0ULL || inflow[j] == 0ULL || subst_q16[c][j] <= 0) continue;
                        const uint64_t sent_cj = bits::MulDivU64Sat(
                            deficit[c], static_cast<uint64_t>(subst_q16[c][j]), row_norm[c]);
                        returned += bits::MulDivU64Sat(sent_cj, rejected_inflow[j], inflow[j]);
                    }
                    next_deficit[c] = (std::min)(returned, deficit[c]);
                }
                deficit = next_deficit;
            }
        }

        uint64_t total_after = 0ULL;
        for (size_t j = 0u; j < NumChannels; ++j) {
            if (ea[j] == 0ULL) {
                res.gain_q16[j] = q16::kOne;
                continue;
            }
            const uint64_t extra_gain = bits::MulDivU64Sat(allocated[j], static_cast<uint64_t>(q16::kOne), ea[j]);
            const uint64_t raw_g = static_cast<uint64_t>(intra_gain_q16[j]) + extra_gain;
            const int32_t g_hat = static_cast<int32_t>(
                (std::min)(raw_g, static_cast<uint64_t>(safe_total)));
            res.gain_q16[j] = (std::max)(q16::kOne, g_hat);
            total_after += bits::MulDivU64Sat(
                ea[j], static_cast<uint64_t>(res.gain_q16[j]), static_cast<uint64_t>(q16::kOne));
        }

        if (total_before > 0ULL) {
            const uint64_t ratio = bits::MulDivU64Sat(total_after, static_cast<uint64_t>(q16::kOne), total_before);
            res.conserved_flux_ratio_q16 = static_cast<int32_t>(
                (std::min)(static_cast<uint64_t>(q16::kOne), ratio));
        } else {
            res.conserved_flux_ratio_q16 = q16::kOne;
        }
        return res;
    }
};

template <size_t WordsPerEntity = 6u>
class FlatWaitFreeMaskIndex {
    static_assert(WordsPerEntity >= 1u && WordsPerEntity <= 16u, "WordsPerEntity must be in [1, 16]");
    static_assert(std::atomic<uint64_t>::is_always_lock_free, "64-bit atomics must be lock-free");

public:
    static constexpr size_t kBitsPerEntity = WordsPerEntity * 64u;

    FlatWaitFreeMaskIndex() = default;

    explicit FlatWaitFreeMaskIndex(size_t entity_capacity) {
        ReserveEntities(entity_capacity);
    }

    void ReserveEntities(size_t entity_capacity) {
        const size_t total_words = entity_capacity * WordsPerEntity;
        words_ = (total_words > 0u) ? std::make_unique<std::atomic<uint64_t>[]>(total_words) : nullptr;
        for (size_t i = 0u; i < total_words; ++i) {
            words_[i].store(0ULL, std::memory_order_relaxed);
        }
        entity_cap_ = entity_capacity;
        epoch_.fetch_add(1u, std::memory_order_release);
    }

    void ClearAll() noexcept {
        const size_t total_words = entity_cap_ * WordsPerEntity;
        for (size_t i = 0u; i < total_words; ++i) {
            words_[i].store(0ULL, std::memory_order_release);
        }
        epoch_.fetch_add(1u, std::memory_order_release);
    }

    void ClearEntity(size_t entity_id) noexcept {
        if (entity_id >= entity_cap_) return;
        const size_t base = entity_id * WordsPerEntity;
        for (size_t w = 0u; w < WordsPerEntity; ++w) {
            words_[base + w].store(0ULL, std::memory_order_release);
        }
    }

    void SetBit(size_t entity_id, size_t bit_idx) noexcept {
        if (entity_id >= entity_cap_ || bit_idx >= kBitsPerEntity) return;
        words_[entity_id * WordsPerEntity + (bit_idx >> 6)].fetch_or(
            1ULL << (bit_idx & 63u), std::memory_order_release);
    }

    void ClearBit(size_t entity_id, size_t bit_idx) noexcept {
        if (entity_id >= entity_cap_ || bit_idx >= kBitsPerEntity) return;
        words_[entity_id * WordsPerEntity + (bit_idx >> 6)].fetch_and(
            ~(1ULL << (bit_idx & 63u)), std::memory_order_release);
    }

    void SetBitRelaxed(size_t entity_id, size_t bit_idx) noexcept {
        if (entity_id >= entity_cap_ || bit_idx >= kBitsPerEntity) return;
        auto& slot = words_[entity_id * WordsPerEntity + (bit_idx >> 6)];
        slot.store(slot.load(std::memory_order_relaxed) | (1ULL << (bit_idx & 63u)), std::memory_order_relaxed);
    }

    void ClearBitRelaxed(size_t entity_id, size_t bit_idx) noexcept {
        if (entity_id >= entity_cap_ || bit_idx >= kBitsPerEntity) return;
        auto& slot = words_[entity_id * WordsPerEntity + (bit_idx >> 6)];
        slot.store(slot.load(std::memory_order_relaxed) & ~(1ULL << (bit_idx & 63u)), std::memory_order_relaxed);
    }

    void Publish() noexcept {
        epoch_.fetch_add(1u, std::memory_order_release);
    }

    [[nodiscard]] bool TestBit(size_t entity_id, size_t bit_idx) const noexcept {
        if (entity_id >= entity_cap_ || bit_idx >= kBitsPerEntity) return false;
        return (words_[entity_id * WordsPerEntity + (bit_idx >> 6)].load(std::memory_order_acquire)
                & (1ULL << (bit_idx & 63u))) != 0ULL;
    }

    [[nodiscard]] bool HasAnyBit(size_t entity_id) const noexcept {
        if (entity_id >= entity_cap_) return false;
        const size_t base = entity_id * WordsPerEntity;
        uint64_t acc = 0ULL;
        for (size_t w = 0u; w < WordsPerEntity; ++w) {
            acc |= words_[base + w].load(std::memory_order_acquire);
        }
        return acc != 0ULL;
    }

    [[nodiscard]] bool IntersectsMask(
        size_t entity_id,
        const std::array<uint64_t, WordsPerEntity>& query_mask) const noexcept {
        if (entity_id >= entity_cap_) return false;
        const size_t base = entity_id * WordsPerEntity;
        uint64_t acc = 0ULL;
        for (size_t w = 0u; w < WordsPerEntity; ++w) {
            acc |= (words_[base + w].load(std::memory_order_acquire) & query_mask[w]);
        }
        return acc != 0ULL;
    }

    [[nodiscard]] size_t EntityCapacity() const noexcept {
        return entity_cap_;
    }

    [[nodiscard]] uint32_t Epoch() const noexcept {
        return epoch_.load(std::memory_order_acquire);
    }

private:
    size_t entity_cap_ = 0u;
    std::unique_ptr<std::atomic<uint64_t>[]> words_;
    std::atomic<uint32_t> epoch_{1u};
};

}
