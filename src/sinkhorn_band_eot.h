#pragma once

#include "algo_bit_ops.h"
#include "q16_transcendental.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace eng::algo {
class BandConstrainedSinkhornQ16 {
public:
    struct Config {
        int32_t iterations          = 4;
        int32_t eta_step_q16        = 65536;
        int32_t eps_floor_q16       = 66;
        int32_t relax_threshold_q16 = 65536;
        int32_t psi_max_q16         = 229376;
        int32_t warm_blend_old_q16  = 16384;
        int32_t warm_blend_new_q16  = 49152;
        int32_t idle_decay_q16      = 52429;
    };

    BandConstrainedSinkhornQ16() = default;

    explicit BandConstrainedSinkhornQ16(size_t total_slots) {
        ResizeSlots(total_slots);
    }

    void ResizeSlots(size_t total_slots) {
        shadow_price_q16_.assign(total_slots, 0);
        col_mass_q16_.assign(total_slots, 0);
        eff_min_q16_.assign(total_slots, 0);
        eff_max_q16_.assign(total_slots, 0);
        gauge_order_.assign(total_slots, 0u);
    }

    void Reset() noexcept {
        std::fill(shadow_price_q16_.begin(), shadow_price_q16_.end(), 0);
    }

    [[nodiscard]] size_t SlotCount() const noexcept {
        return shadow_price_q16_.size();
    }

    [[nodiscard]] int32_t DualPriceQ16(size_t slot) const noexcept {
        return (slot < shadow_price_q16_.size()) ? shadow_price_q16_[slot] : 0;
    }

    void SetDualPriceQ16(size_t slot, int32_t psi_q16) noexcept {
        if (slot < shadow_price_q16_.size()) {
            shadow_price_q16_[slot] = psi_q16;
        }
    }

    void SolveSparseQ16(
        size_t row_count,
        std::span<const uint32_t> row_off,
        std::span<const uint32_t> csr_col_idx,
        std::span<const int32_t> csr_base_logit_q16,
        std::span<int32_t> csr_weight_scratch_q16,
        size_t slot_base,
        size_t action_count,
        std::span<const uint32_t> elig_count,
        std::span<const int32_t> q_min_q16,
        std::span<const int32_t> q_max_q16,
        std::span<int32_t> out_work_psi_q16,
        const Config& cfg = {}) noexcept {
        if (row_count == 0u || action_count == 0u) return;
        if (slot_base > shadow_price_q16_.size() || action_count > shadow_price_q16_.size() - slot_base) return;
        if (row_count >= row_off.size()) return;
        if (elig_count.size() < action_count || q_min_q16.size() < action_count ||
            q_max_q16.size() < action_count || out_work_psi_q16.size() < action_count) {
            return;
        }

        const uint32_t csr_cap = static_cast<uint32_t>(
            (std::min)({csr_col_idx.size(), csr_base_logit_q16.size(), csr_weight_scratch_q16.size()}));
        const int32_t psi_cap = (std::max)(1, cfg.psi_max_q16);
        const int32_t eta_q16 = std::clamp(cfg.eta_step_q16, 1, 131072);
        const int32_t eps_q16 = (std::max)(1, cfg.eps_floor_q16);
        const int32_t iters   = (std::max)(1, cfg.iterations);

        for (size_t k = 0u; k < action_count; ++k) {
            out_work_psi_q16[k] = std::clamp(shadow_price_q16_[slot_base + k], -psi_cap, psi_cap);
        }

        size_t active_rows = 0u;
        for (size_t i = 0u; i < row_count; ++i) {
            const uint32_t end = (std::min)(row_off[i + 1u], csr_cap);
            const uint32_t start = (std::min)(row_off[i], end);
            if (end > start) ++active_rows;
        }
        if (active_rows == 0u) return;

        int64_t sum_min = 0;
        int64_t sum_max = 0;
        size_t elig_len = 0u;
        for (size_t k = 0u; k < action_count; ++k) {
            if (elig_count[k] == 0u) {
                eff_min_q16_[k] = 0;
                eff_max_q16_[k] = q16::kOne;
                continue;
            }
            const int32_t lo = std::clamp(q_min_q16[k], 0, q16::kOne);
            const int32_t hi = std::clamp(q_max_q16[k], lo, q16::kOne);
            eff_min_q16_[k] = lo;
            eff_max_q16_[k] = hi;
            sum_min += static_cast<int64_t>(lo);
            sum_max += static_cast<int64_t>(hi);
            gauge_order_[elig_len++] = static_cast<uint32_t>(k);
        }
        if (elig_len == 0u) return;

        if (sum_min > static_cast<int64_t>(q16::kOne)) {
            const uint64_t target_min = static_cast<uint64_t>(q16::kOne - 2048);
            const uint64_t orig_sum_min = static_cast<uint64_t>(sum_min);
            sum_min = 0;
            sum_max = 0;
            for (size_t idx = 0u; idx < elig_len; ++idx) {
                const size_t k = gauge_order_[idx];
                const int32_t scaled_lo = static_cast<int32_t>(
                    bits::MulDivU64Sat(static_cast<uint64_t>(eff_min_q16_[k]), target_min, orig_sum_min));
                eff_min_q16_[k] = scaled_lo;
                if (eff_max_q16_[k] < scaled_lo) eff_max_q16_[k] = scaled_lo;
                sum_min += eff_min_q16_[k];
                sum_max += eff_max_q16_[k];
            }
        }

        const int64_t relax_thresh = std::clamp(
            static_cast<int64_t>(cfg.relax_threshold_q16), 1LL, static_cast<int64_t>(q16::kOne));
        if (sum_max < relax_thresh) {
            const int64_t target_max = (std::min)(
                static_cast<int64_t>(elig_len) * static_cast<int64_t>(q16::kOne),
                static_cast<int64_t>(q16::kOne + 2048));
            if (sum_max > 0) {
                int64_t new_sum = 0;
                for (size_t idx = 0u; idx < elig_len; ++idx) {
                    const size_t k = gauge_order_[idx];
                    const uint64_t scaled = bits::MulDivU64Sat(
                        static_cast<uint64_t>(eff_max_q16_[k]),
                        static_cast<uint64_t>(target_max),
                        static_cast<uint64_t>(sum_max));
                    eff_max_q16_[k] = static_cast<int32_t>((std::min)(scaled, static_cast<uint64_t>(q16::kOne)));
                    if (eff_max_q16_[k] < eff_min_q16_[k]) eff_max_q16_[k] = eff_min_q16_[k];
                    new_sum += eff_max_q16_[k];
                }
                sum_max = new_sum;
            }
            for (int pass = 0; pass < 3 && sum_max < static_cast<int64_t>(q16::kOne); ++pass) {
                size_t unsat = 0u;
                for (size_t idx = 0u; idx < elig_len; ++idx) {
                    if (eff_max_q16_[gauge_order_[idx]] < q16::kOne) ++unsat;
                }
                if (unsat == 0u) break;
                const int64_t deficit = static_cast<int64_t>(q16::kOne) - sum_max;
                const int64_t add = (deficit + static_cast<int64_t>(unsat) - 1LL) / static_cast<int64_t>(unsat);
                int64_t new_sum = 0;
                for (size_t idx = 0u; idx < elig_len; ++idx) {
                    const size_t k = gauge_order_[idx];
                    if (eff_max_q16_[k] < q16::kOne) {
                        eff_max_q16_[k] = static_cast<int32_t>(
                            (std::min)(static_cast<int64_t>(q16::kOne), static_cast<int64_t>(eff_max_q16_[k]) + add));
                    }
                    new_sum += eff_max_q16_[k];
                }
                sum_max = new_sum;
            }
        }

        for (int32_t it = 0; it < iters; ++it) {
            for (size_t k = 0u; k < action_count; ++k) col_mass_q16_[k] = 0;

            for (size_t i = 0u; i < row_count; ++i) {
                const uint32_t end = (std::min)(row_off[i + 1u], csr_cap);
                const uint32_t start = (std::min)(row_off[i], end);
                if (start >= end) continue;

                int64_t max_l = (std::numeric_limits<int64_t>::min)();
                for (uint32_t e = start; e < end; ++e) {
                    const uint32_t col = csr_col_idx[e];
                    if (col >= action_count) continue;
                    const int64_t l = static_cast<int64_t>(csr_base_logit_q16[e])
                                    - static_cast<int64_t>(out_work_psi_q16[col]);
                    if (l > max_l) max_l = l;
                }
                if (max_l == (std::numeric_limits<int64_t>::min)()) continue;

                int64_t sum_w = 0;
                for (uint32_t e = start; e < end; ++e) {
                    const uint32_t col = csr_col_idx[e];
                    if (col >= action_count) {
                        csr_weight_scratch_q16[e] = 0;
                        continue;
                    }
                    const int64_t l = static_cast<int64_t>(csr_base_logit_q16[e])
                                    - static_cast<int64_t>(out_work_psi_q16[col]);
                    const int64_t d64 = std::clamp(max_l - l, 0LL, 1114112LL);
                    const int32_t w = q16::ExpNeg(static_cast<int32_t>(d64));
                    csr_weight_scratch_q16[e] = w;
                    sum_w += static_cast<int64_t>(w);
                }
                if (sum_w <= 0) continue;

                const int64_t half_sum = sum_w >> 1;
                for (uint32_t e = start; e < end; ++e) {
                    const uint32_t col = csr_col_idx[e];
                    if (col >= action_count) continue;
                    const int64_t w = static_cast<int64_t>(csr_weight_scratch_q16[e]);
                    if (w <= 0) continue;
                    const int64_t p_q16 = ((w << 16) + half_sum) / sum_w;
                    col_mass_q16_[col] += p_q16;
                }
            }

            for (size_t idx = 0u; idx < elig_len; ++idx) {
                const size_t k = gauge_order_[idx];
                const int64_t q_hat = col_mass_q16_[k] / static_cast<int64_t>(active_rows);
                const int64_t ln_q  = q16::LnU64Q30(static_cast<uint64_t>((std::max)(1LL, q_hat + eps_q16)));
                const int64_t ln_hi = q16::LnU64Q30(static_cast<uint64_t>((std::max)(1LL, static_cast<int64_t>(eff_max_q16_[k]) + eps_q16)));
                const int64_t ln_lo = q16::LnU64Q30(static_cast<uint64_t>((std::max)(1LL, static_cast<int64_t>(eff_min_q16_[k]) + eps_q16)));

                const int32_t d_hi = q16::detail::RoundQ30ToQ16(ln_q - ln_hi);
                const int32_t d_lo = q16::detail::RoundQ30ToQ16(ln_q - ln_lo);

                const int64_t psi_cur = static_cast<int64_t>(out_work_psi_q16[k]);
                const int64_t cand_hi = psi_cur + static_cast<int64_t>(q16::Mul(eta_q16, d_hi));
                const int64_t cand_lo = psi_cur + static_cast<int64_t>(q16::Mul(eta_q16, d_lo));

                int64_t next_psi = 0;
                if (cand_hi > 0) {
                    next_psi = cand_hi;
                } else if (cand_lo < 0) {
                    next_psi = cand_lo;
                }
                out_work_psi_q16[k] = static_cast<int32_t>(
                    std::clamp(next_psi, static_cast<int64_t>(-psi_cap), static_cast<int64_t>(psi_cap)));
            }

            std::sort(
                gauge_order_.begin(),
                gauge_order_.begin() + static_cast<std::ptrdiff_t>(elig_len),
                [&](uint32_t a, uint32_t b) noexcept {
                    return out_work_psi_q16[a] > out_work_psi_q16[b];
                });
            int64_t slope = sum_min - static_cast<int64_t>(q16::kOne);
            int32_t c_star = 0;
            for (size_t idx = 0u; idx < elig_len; ++idx) {
                const size_t k = gauge_order_[idx];
                slope += static_cast<int64_t>(eff_max_q16_[k] - eff_min_q16_[k]);
                if (slope >= 0) {
                    c_star = -out_work_psi_q16[k];
                    break;
                }
            }
            const int64_t shift_min = -static_cast<int64_t>(psi_cap) - out_work_psi_q16[gauge_order_[elig_len - 1u]];
            const int64_t shift_max =  static_cast<int64_t>(psi_cap) - out_work_psi_q16[gauge_order_[0]];
            c_star = static_cast<int32_t>(std::clamp<int64_t>(c_star, shift_min, shift_max));
            if (c_star != 0) {
                for (size_t idx = 0u; idx < elig_len; ++idx) {
                    const size_t k = gauge_order_[idx];
                    out_work_psi_q16[k] += c_star;
                }
            }
        }

        for (size_t k = 0u; k < action_count; ++k) {
            const size_t slot = slot_base + k;
            if (elig_count[k] > 0u) {
                const int64_t sum = static_cast<int64_t>(shadow_price_q16_[slot]) * static_cast<int64_t>(cfg.warm_blend_old_q16)
                                  + static_cast<int64_t>(out_work_psi_q16[k]) * static_cast<int64_t>(cfg.warm_blend_new_q16);
                const int64_t blended = (sum + ((sum >> 63) & 65535LL)) >> 16;
                shadow_price_q16_[slot] = static_cast<int32_t>(
                    std::clamp(blended, static_cast<int64_t>(-psi_cap), static_cast<int64_t>(psi_cap)));
            } else {
                shadow_price_q16_[slot] = static_cast<int32_t>(
                    bits::ScaleTowardZeroQ16(shadow_price_q16_[slot], cfg.idle_decay_q16));
            }
        }
    }

    void UpdateDualPricesFromTelemetry(
        size_t slot_base,
        std::span<const uint64_t> counts,
        uint64_t total_exec,
        int32_t q_min_q16 = 131,
        int32_t q_max_q16 = 2097,
        int32_t eps_q16 = 66,
        int32_t eta_q16 = 29491,
        int32_t psi_cap_q16 = 98304) noexcept {
        if (total_exec == 0u || counts.empty()) return;
        if (slot_base > shadow_price_q16_.size() || counts.size() > shadow_price_q16_.size() - slot_base) return;

        const int64_t cap = static_cast<int64_t>((std::max)(1, psi_cap_q16));
        const int64_t idle_floor = -(std::min)(39322LL, cap);
        const int32_t lo = std::clamp(q_min_q16, 0, q16::kOne);
        const int32_t hi = std::clamp(q_max_q16, lo, q16::kOne);

        int64_t sum_psi = 0;
        int32_t active = 0;
        for (size_t i = 0u; i < counts.size(); ++i) {
            const size_t slot = slot_base + i;
            const int64_t decayed = bits::ScaleTowardZeroQ16(shadow_price_q16_[slot], 58982LL);
            if (counts[i] == 0u) {
                shadow_price_q16_[slot] = static_cast<int32_t>(std::clamp(decayed - 6554LL, idle_floor, cap));
                continue;
            }
            const uint64_t q_hat_u64 = bits::MulDivU64Sat(counts[i], static_cast<uint64_t>(q16::kOne), total_exec);
            const int32_t q_hat = static_cast<int32_t>((std::min)(q_hat_u64, static_cast<uint64_t>(q16::kOne)));
            const int32_t delta = q16::BandLogRatio(q_hat, lo, hi, (std::max)(1, eps_q16));
            const int32_t next = static_cast<int32_t>(
                std::clamp(decayed + static_cast<int64_t>(q16::Mul(eta_q16, delta)), -cap, cap));
            shadow_price_q16_[slot] = next;
            sum_psi += static_cast<int64_t>(next);
            ++active;
        }
        if (active > 0) {
            const int32_t mean_psi = static_cast<int32_t>(sum_psi / static_cast<int64_t>(active));
            for (size_t i = 0u; i < counts.size(); ++i) {
                if (counts[i] > 0u) {
                    const size_t slot = slot_base + i;
                    shadow_price_q16_[slot] = static_cast<int32_t>(
                        std::clamp(static_cast<int64_t>(shadow_price_q16_[slot]) - static_cast<int64_t>(mean_psi), -cap, cap));
                }
            }
        }
    }

    template <size_t Dim>
    static void ComputeZeroMeanComparativeAdvantageQ16(
        const std::array<int32_t, Dim>& raw_skills,
        std::array<int32_t, Dim>& out_comp_q16,
        int32_t scale_denom = 200,
        int32_t cap_q16 = 98304) noexcept {
        static_assert(Dim >= 1u, "Dim must be >= 1");
        int64_t sum = 0;
        for (size_t d = 0u; d < Dim; ++d) {
            sum += static_cast<int64_t>((std::max)(0, raw_skills[d]));
        }
        const int64_t denom = static_cast<int64_t>((std::max)(1, scale_denom)) * static_cast<int64_t>(Dim);
        const int64_t cap = static_cast<int64_t>((std::max)(0, cap_q16));
        for (size_t d = 0u; d < Dim; ++d) {
            const int64_t dev_x_dim = static_cast<int64_t>((std::max)(0, raw_skills[d])) * static_cast<int64_t>(Dim) - sum;
            const int64_t scaled = (dev_x_dim * 65536LL) / denom;
            out_comp_q16[d] = static_cast<int32_t>(std::clamp(scaled, -cap, cap));
        }
    }

private:
    std::vector<int32_t> shadow_price_q16_;
    std::vector<int64_t> col_mass_q16_;
    std::vector<int32_t> eff_min_q16_;
    std::vector<int32_t> eff_max_q16_;
    std::vector<uint32_t> gauge_order_;
};

}
