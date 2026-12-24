#pragma once

#include "q16_transcendental.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace eng::algo {

// ============================================================================
// Warm-started Sparse CSR Band-Constrained Sinkhorn Entropic Optimal Transport
// Dual Shadow-Pricing Solver (100% Pure Q16.16 Integer, Zero Float).
//
// Solves discrete-choice market clearing across M agents and K actions subject
// to share bands [q_min[k], q_max[k]] with automatic feasible-polytope
// relaxation when constraints collapse under restrictive masks.
// ============================================================================
class BandConstrainedSinkhornQ16 {
public:
    struct Config {
        int32_t psi_max_q16           = 163840;  // +-2.50 nats
        int32_t eta_step_q16          = 45875;   // 0.70 damped dual step
        int32_t eps_floor_q16         = 66;      // ~0.001 share smoothing
        int32_t relax_threshold_q16   = 49152;   // 0.75 sum(q_max) trigger for relaxation
        int32_t warm_blend_old_q16    = 31130;   // 0.475 old dual weight
        int32_t warm_blend_new_q16    = 32768;   // 0.500 new dual weight
        int32_t idle_decay_q16        = 58982;   // 0.900 decay for ineligible actions
        int32_t iterations            = 4;
    };

    BandConstrainedSinkhornQ16() = default;

    explicit BandConstrainedSinkhornQ16(size_t total_slots) {
        Resize(total_slots);
    }

    void Resize(size_t total_slots) {
        shadow_price_q16_.assign(total_slots, 0);
        col_mass_q16_.resize(total_slots, 0);
    }

    void Reset() noexcept {
        std::fill(shadow_price_q16_.begin(), shadow_price_q16_.end(), 0);
    }

    [[nodiscard]] size_t SlotCount() const noexcept {
        return shadow_price_q16_.size();
    }

    [[nodiscard]] int32_t GetShadowPriceQ16(size_t slot) const noexcept {
        return (slot < shadow_price_q16_.size()) ? shadow_price_q16_[slot] : 0;
    }

    void SetShadowPriceQ16(size_t slot, int32_t psi_q16, int32_t psi_max_q16 = 163840) noexcept {
        if (slot < shadow_price_q16_.size()) {
            shadow_price_q16_[slot] = std::clamp(psi_q16, -psi_max_q16, psi_max_q16);
        }
    }

    // Sparse CSR Sinkhorn pass:
    // - row_off has length (row_count + 1)
    // - csr_col_idx[e] in [0, action_count)
    // - csr_base_logit_q16[e] = beta_i * u_{i,a} in Q16.16
    // - csr_weight_scratch_q16 has length >= row_off[row_count]
    // - out_work_psi_q16 has length >= action_count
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
        if (action_count == 0u || slot_base + action_count > shadow_price_q16_.size()) return;
        if (row_off.size() < row_count + 1u || elig_count.size() < action_count ||
            q_min_q16.size() < action_count || q_max_q16.size() < action_count ||
            out_work_psi_q16.size() < action_count) {
            return;
        }
        if (col_mass_q16_.size() < action_count) return;

        for (size_t k = 0u; k < action_count; ++k) {
            out_work_psi_q16[k] = shadow_price_q16_[slot_base + k];
        }

        size_t active_rows = 0u;
        for (size_t i = 0u; i < row_count; ++i) {
            if (row_off[i + 1u] > row_off[i]) ++active_rows;
        }
        if (active_rows == 0u) return;

        // Feasible-domain auto-relaxation: guarantees non-empty polytope when restrictive masks
        // cause sum(q_max) < 1 or sum(q_min) > 1 over eligible actions.
        int64_t sum_min = 0;
        int64_t sum_max = 0;
        size_t eligible_actions = 0u;
        for (size_t k = 0u; k < action_count; ++k) {
            if (elig_count[k] == 0u) continue;
            sum_min += (std::max)(0, q_min_q16[k]);
            sum_max += (std::max)(1, q_max_q16[k]);
            ++eligible_actions;
        }
        if (eligible_actions == 0u) return;

        const int32_t min_scale_q16 = (sum_min > q16::kOne)
            ? static_cast<int32_t>((static_cast<int64_t>(q16::kOne - 2048) << 16) / sum_min)
            : q16::kOne;
        const int32_t max_scale_q16 = (sum_max < static_cast<int64_t>(cfg.relax_threshold_q16))
            ? static_cast<int32_t>((std::min)(
                  1048576LL, ((static_cast<int64_t>(q16::kOne) << 16) + sum_max - 1LL) / sum_max))
            : q16::kOne;

        for (int32_t it = 0; it < cfg.iterations; ++it) {
            for (size_t k = 0u; k < action_count; ++k) col_mass_q16_[k] = 0;

            for (size_t i = 0u; i < row_count; ++i) {
                const uint32_t start = row_off[i];
                const uint32_t end = row_off[i + 1u];
                if (start >= end) continue;

                int32_t max_l = (std::numeric_limits<int32_t>::min)();
                for (uint32_t e = start; e < end; ++e) {
                    const int32_t l = csr_base_logit_q16[e] - out_work_psi_q16[csr_col_idx[e]];
                    if (l > max_l) max_l = l;
                }

                int64_t sum_w = 0;
                for (uint32_t e = start; e < end; ++e) {
                    const int32_t d = max_l - (csr_base_logit_q16[e] - out_work_psi_q16[csr_col_idx[e]]);
                    const int32_t w = q16::ExpNeg(d);
                    csr_weight_scratch_q16[e] = w;
                    sum_w += static_cast<int64_t>(w);
                }
                if (sum_w <= 0) continue;

                for (uint32_t e = start; e < end; ++e) {
                    const int64_t p_q16 = (static_cast<int64_t>(csr_weight_scratch_q16[e]) << 16) / sum_w;
                    col_mass_q16_[csr_col_idx[e]] += p_q16;
                }
            }

            int64_t psi_sum = 0;
            int32_t elig_k = 0;
            for (size_t k = 0u; k < action_count; ++k) {
                if (elig_count[k] == 0u) continue;
                const int32_t eff_min = (min_scale_q16 == q16::kOne)
                    ? q_min_q16[k]
                    : q16::Mul(q_min_q16[k], min_scale_q16);
                int32_t eff_max = (max_scale_q16 == q16::kOne)
                    ? q_max_q16[k]
                    : (std::min)(q16::kOne, q16::Mul(q_max_q16[k], max_scale_q16));
                if (eff_max < eff_min) eff_max = eff_min;

                const int32_t q_hat = static_cast<int32_t>(col_mass_q16_[k] / static_cast<int64_t>(active_rows));
                const int32_t delta = q16::BandLogRatio(q_hat, eff_min, eff_max, cfg.eps_floor_q16);
                const int32_t step = q16::Mul(cfg.eta_step_q16, delta);
                const int32_t next_psi = std::clamp(out_work_psi_q16[k] + step, -cfg.psi_max_q16, cfg.psi_max_q16);
                out_work_psi_q16[k] = next_psi;
                psi_sum += static_cast<int64_t>(next_psi);
                ++elig_k;
            }

            // Re-center dual potentials so softmax probabilities remain invariant without drift.
            if (elig_k > 0) {
                const int32_t mean_psi = static_cast<int32_t>(psi_sum / static_cast<int64_t>(elig_k));
                for (size_t k = 0u; k < action_count; ++k) {
                    if (elig_count[k] > 0u) {
                        out_work_psi_q16[k] = std::clamp(out_work_psi_q16[k] - mean_psi, -cfg.psi_max_q16, cfg.psi_max_q16);
                    }
                }
            }
        }

        for (size_t k = 0u; k < action_count; ++k) {
            const size_t slot = slot_base + k;
            if (elig_count[k] > 0u) {
                const int64_t blended = (static_cast<int64_t>(shadow_price_q16_[slot]) * cfg.warm_blend_old_q16
                                       + static_cast<int64_t>(out_work_psi_q16[k]) * cfg.warm_blend_new_q16) >> 16;
                shadow_price_q16_[slot] = static_cast<int32_t>(std::clamp(
                    blended, static_cast<int64_t>(-cfg.psi_max_q16), static_cast<int64_t>(cfg.psi_max_q16)));
            } else {
                shadow_price_q16_[slot] = static_cast<int32_t>(
                    (static_cast<int64_t>(shadow_price_q16_[slot]) * cfg.idle_decay_q16) >> 16);
            }
        }
    }

    // Streaming telemetry dual-price update for actions selected outside the CSR pass.
    void UpdateDualPricesFromTelemetry(
        size_t slot_base,
        std::span<const uint64_t> counts,
        uint64_t total_exec,
        int32_t q_min_q16 = 131,
        int32_t q_max_q16 = 2097,
        int32_t eps_q16 = 66,
        int32_t eta_q16 = 29491,
        int32_t psi_cap_q16 = 98304) noexcept {
        if (total_exec == 0u || counts.empty() || slot_base + counts.size() > shadow_price_q16_.size()) return;

        int64_t sum_psi = 0;
        int32_t active = 0;
        for (size_t i = 0u; i < counts.size(); ++i) {
            const size_t slot = slot_base + i;
            const int64_t decayed = (static_cast<int64_t>(shadow_price_q16_[slot]) * 58982LL) >> 16;
            if (counts[i] == 0u) {
                shadow_price_q16_[slot] = static_cast<int32_t>(
                    std::clamp(decayed - 6554LL, -39322LL, static_cast<int64_t>(psi_cap_q16)));
                continue;
            }
            const int32_t q_hat = static_cast<int32_t>((counts[i] << 16) / total_exec);
            const int32_t delta = q16::BandLogRatio(q_hat, q_min_q16, q_max_q16, eps_q16);
            const int32_t next = static_cast<int32_t>(std::clamp(
                decayed + static_cast<int64_t>(q16::Mul(eta_q16, delta)),
                static_cast<int64_t>(-psi_cap_q16),
                static_cast<int64_t>(psi_cap_q16)));
            shadow_price_q16_[slot] = next;
            sum_psi += static_cast<int64_t>(next);
            ++active;
        }
        if (active > 0) {
            const int32_t mean_psi = static_cast<int32_t>(sum_psi / static_cast<int64_t>(active));
            for (size_t i = 0u; i < counts.size(); ++i) {
                if (counts[i] > 0u) {
                    const size_t slot = slot_base + i;
                    shadow_price_q16_[slot] = std::clamp(shadow_price_q16_[slot] - mean_psi, -psi_cap_q16, psi_cap_q16);
                }
            }
        }
    }

    // Zero-mean Ricardian comparative advantage score in Q16.16:
    // centers an agent's skill vector around its own mean so even high-all-round agents specialize
    // in their relative strongest dimensions (Galichon-Salanie cross-ratio sorting).
    template <size_t Dim>
    static void ComputeZeroMeanComparativeAdvantageQ16(
        const std::array<int32_t, Dim>& raw_skills,
        std::array<int32_t, Dim>& out_comp_adv_q16,
        int32_t norm_scale = 200) noexcept {
        int64_t sum = 0;
        for (size_t d = 0u; d < Dim; ++d) sum += static_cast<int64_t>((std::max)(0, raw_skills[d]));
        const int64_t mean = sum / static_cast<int64_t>(Dim);
        const int64_t denom = (std::max)(1, norm_scale);
        for (size_t d = 0u; d < Dim; ++d) {
            const int64_t dev = static_cast<int64_t>((std::max)(0, raw_skills[d])) - mean;
            const int64_t scaled = (dev << 16) / denom;
            out_comp_adv_q16[d] = static_cast<int32_t>(std::clamp(scaled, -65536LL, 65536LL));
        }
    }

private:
    std::vector<int32_t> shadow_price_q16_;
    std::vector<int64_t> col_mass_q16_;
};

}  // namespace eng::algo
