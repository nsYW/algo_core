#pragma once

#include "q16_transcendental.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace eng::algo {

// ============================================================================
// 100% Pure Q16.16 Integer Coupled Supercritical Hopf / Stuart-Landau
// Endogenous Limit-Cycle + Sparse CSR Graph Diffusion & Kuramoto Anti-Sync
// Spatial-Temporal Field Engine (Zero Float, Cross-CPU Bit-Exact).
//
// Maintains bounded, self-sustaining macro and regional oscillations over any
// user-supplied CSR graph topology with zero external noise or seasonal forcing.
// ============================================================================
class HopfGraphFieldQ16 {
public:
    struct MacroParams {
        int32_t u_eq_q16          = 28180;    // 0.43 equilibrium tension
        int32_t v_eq_q16          = 34079;    // 0.52 equilibrium prosperity
        int32_t target_r2_q16     = 865;      // r0^2 = 0.0132 (r0 ~ 0.115)
        int32_t hopf_gain_q16     = 1572864;  // 24.0 * (r0^2 - r^2)
        int32_t omega_rot_q16     = 36700;    // 0.56 predator-prey rotation
        int32_t cubic_wall_q16    = 49152;    // 0.75 cubic restoring potential
        int32_t dt_q16            = 36045;    // 0.55 integration step
        int32_t min_state_q16     = 7864;     // 0.12 lower guardrail
        int32_t max_state_q16     = 57672;    // 0.88 upper guardrail
        int32_t regional_wave_q16 = 9175;     // 0.14 local phase wave amplitude
        int32_t kuramoto_k_q16    = 1252;     // repulsive phase coupling
        int32_t diff_blend_q16    = 16384;    // 0.25 neighbor Laplacian weight
        int32_t macro_pull_q16    = 16384;    // 0.25 macro anchor pull
    };

    HopfGraphFieldQ16() = default;

    // Initializes field over a CSR graph (row_off length = node_count + 1, adj holds neighbor ids).
    // Optional corridor_partner[node] >= 0 specifies a long-range trade/telegraph link partner.
    void Initialize(
        size_t node_count,
        std::span<const uint32_t> csr_row_off,
        std::span<const uint32_t> csr_adj,
        uint64_t world_seed,
        std::span<const int32_t> corridor_partner = {}) {
        node_count_ = node_count;
        csr_row_off_.assign(csr_row_off.begin(), csr_row_off.end());
        csr_adj_.assign(csr_adj.begin(), csr_adj.end());
        corridor_partner_.assign(node_count, -1);
        for (size_t i = 0u; i < node_count && i < corridor_partner.size(); ++i) {
            corridor_partner_[i] = corridor_partner[i];
        }

        macro_u_q16_ = 27525;  // 0.42
        macro_v_q16_ = 36700;  // 0.56

        node_u_q16_.resize(node_count, macro_u_q16_);
        node_v_q16_.resize(node_count, macro_v_q16_);
        node_phase_u16_.resize(node_count, 0u);
        next_u_q16_.resize(node_count, 0);
        next_v_q16_.resize(node_count, 0);
        next_phase_u16_.resize(node_count, 0u);

        for (size_t i = 0u; i < node_count; ++i) {
            const uint32_t h = philox::NextU32(world_seed, 0u, 101u, static_cast<uint32_t>(i), 0u);
            const int32_t u_q16 = static_cast<int32_t>(h & 0xFFFFu);
            node_phase_u16_[i] = static_cast<uint16_t>(u_q16);
            node_u_q16_[i] = std::clamp(20972 + q16::Mul(15729, u_q16), 5243, 60293);
            node_v_q16_[i] = std::clamp(29491 + q16::Mul(15729, q16::kOne - u_q16), 6554, 60293);
        }
    }

    // Advances both macro limit cycle and all graph nodes by 1 discrete step.
    // external_u_forcing / external_v_forcing are optional Q16.16 per-node perturbations.
    void Step(
        const MacroParams& p = {},
        int32_t macro_u_bias_q16 = 0,
        int32_t macro_v_bias_q16 = 0,
        std::span<const int32_t> node_u_forcing_q16 = {},
        std::span<const int32_t> node_v_forcing_q16 = {}) noexcept {
        // 1. Macro supercritical Hopf / Stuart-Landau limit cycle (pure integer Q16.16)
        const int32_t du = macro_u_q16_ - p.u_eq_q16;
        const int32_t dv = macro_v_q16_ - p.v_eq_q16;
        const int32_t r2 = q16::Mul(du, du) + q16::Mul(dv, dv);
        const int32_t pump_coeff = std::clamp(
            q16::Mul(p.hopf_gain_q16, p.target_r2_q16 - r2), -36045, 26214);

        const int32_t d_u = q16::Mul(p.omega_rot_q16, dv)
                          + q16::Mul(pump_coeff, du)
                          - q16::Mul(p.cubic_wall_q16, q16::Cube(du))
                          + macro_u_bias_q16;
        const int32_t d_v = -q16::Mul(p.omega_rot_q16, du)
                          + q16::Mul(pump_coeff, dv)
                          - q16::Mul(p.cubic_wall_q16, q16::Cube(dv))
                          + macro_v_bias_q16;

        macro_u_q16_ = std::clamp(macro_u_q16_ + q16::Mul(p.dt_q16, d_u), p.min_state_q16, p.max_state_q16);
        macro_v_q16_ = std::clamp(macro_v_q16_ + q16::Mul(p.dt_q16, d_v), p.min_state_q16, p.max_state_q16);

        if (node_count_ == 0u || csr_row_off_.size() < node_count_ + 1u) return;

        // 2. CSR graph Laplacian diffusion + Kuramoto repulsive phase anti-synchronization
        const int32_t self_keep_q16 = q16::kOne - p.diff_blend_q16 - p.macro_pull_q16;
        for (size_t i = 0u; i < node_count_; ++i) {
            const uint32_t start = csr_row_off_[i];
            const uint32_t end = csr_row_off_[i + 1u];
            const uint32_t deg = (end > start) ? (end - start) : 0u;

            int64_t nb_u_sum = 0;
            int64_t nb_v_sum = 0;
            int64_t sin_diff_sum = 0;
            const uint16_t my_phase = node_phase_u16_[i];

            for (uint32_t e = start; e < end; ++e) {
                const uint32_t nb = csr_adj_[e];
                if (nb >= node_count_) continue;
                nb_u_sum += node_u_q16_[nb];
                nb_v_sum += node_v_q16_[nb];
                const uint16_t diff = static_cast<uint16_t>(node_phase_u16_[nb] - my_phase);
                sin_diff_sum += q16::Sin(diff);
            }

            int32_t nb_u_avg = (deg > 0u) ? static_cast<int32_t>(nb_u_sum / static_cast<int64_t>(deg)) : macro_u_q16_;
            int32_t nb_v_avg = (deg > 0u) ? static_cast<int32_t>(nb_v_sum / static_cast<int64_t>(deg)) : macro_v_q16_;

            const int32_t partner = corridor_partner_[i];
            if (partner >= 0 && static_cast<size_t>(partner) < node_count_) {
                nb_v_avg = (nb_v_avg * 85 + node_v_q16_[static_cast<size_t>(partner)] * 15) / 100;
                nb_u_avg = (nb_u_avg * 92 + node_u_q16_[static_cast<size_t>(partner)] * 8) / 100;
            }

            const int32_t omega_u16 = static_cast<int32_t>(65536u / (18u + static_cast<uint32_t>(i % 19u)));
            const int32_t avg_sin = (deg > 0u) ? static_cast<int32_t>(sin_diff_sum / static_cast<int64_t>(deg)) : 0;
            const int32_t kuramoto_delta = -q16::Mul(p.kuramoto_k_q16, avg_sin);
            const uint16_t next_phase = static_cast<uint16_t>(
                static_cast<int32_t>(my_phase) + omega_u16 + kuramoto_delta);
            next_phase_u16_[i] = next_phase;

            const int32_t wave = q16::Mul(p.regional_wave_q16, q16::Sin(next_phase));
            const int32_t f_u = (i < node_u_forcing_q16.size()) ? q16::Mul(13107, q16::Tanh(node_u_forcing_q16[i])) : 0;
            const int32_t f_v = (i < node_v_forcing_q16.size()) ? q16::Mul(13107, q16::Tanh(node_v_forcing_q16[i])) : 0;

            const int32_t nu = q16::Mul(self_keep_q16, node_u_q16_[i])
                             + q16::Mul(p.diff_blend_q16, nb_u_avg)
                             + q16::Mul(p.macro_pull_q16, macro_u_q16_ + wave)
                             + f_u;
            const int32_t nv = q16::Mul(self_keep_q16, node_v_q16_[i])
                             + q16::Mul(p.diff_blend_q16, nb_v_avg)
                             + q16::Mul(p.macro_pull_q16, macro_v_q16_ - (wave >> 1))
                             + f_v;

            next_u_q16_[i] = std::clamp(nu, 5243, 60293);
            next_v_q16_[i] = std::clamp(nv, 5243, 60293);
        }

        node_u_q16_.swap(next_u_q16_);
        node_v_q16_.swap(next_v_q16_);
        node_phase_u16_.swap(next_phase_u16_);
    }

    // Pure integer Q16.16 Shannon entropy H(p) in bits over non-negative channel counts.
    [[nodiscard]] static int32_t ComputeShannonEntropyBitsQ16(std::span<const uint64_t> counts) noexcept {
        uint64_t total = 0u;
        for (uint64_t c : counts) total += c;
        if (total == 0u) return 0;
        const int64_t log2_total = q16::Mul(q16::LnU64(total), q16::kInvLn2);
        int64_t h_num = 0;
        for (uint64_t c : counts) {
            if (c == 0u) continue;
            const int64_t log2_c = q16::Mul(q16::LnU64(c), q16::kInvLn2);
            h_num += static_cast<int64_t>(c) * (log2_total - log2_c);
        }
        return static_cast<int32_t>(h_num / static_cast<int64_t>(total));
    }

    [[nodiscard]] int32_t MacroUQ16() const noexcept { return macro_u_q16_; }
    [[nodiscard]] int32_t MacroVQ16() const noexcept { return macro_v_q16_; }
    [[nodiscard]] size_t NodeCount() const noexcept { return node_count_; }
    [[nodiscard]] int32_t NodeUQ16(size_t i) const noexcept { return (i < node_count_) ? node_u_q16_[i] : macro_u_q16_; }
    [[nodiscard]] int32_t NodeVQ16(size_t i) const noexcept { return (i < node_count_) ? node_v_q16_[i] : macro_v_q16_; }
    [[nodiscard]] uint16_t NodePhaseU16(size_t i) const noexcept { return (i < node_count_) ? node_phase_u16_[i] : 0u; }

private:
    size_t node_count_ = 0u;
    std::vector<uint32_t> csr_row_off_;
    std::vector<uint32_t> csr_adj_;
    std::vector<int32_t> corridor_partner_;

    int32_t macro_u_q16_ = 27525;
    int32_t macro_v_q16_ = 36700;

    std::vector<int32_t> node_u_q16_;
    std::vector<int32_t> node_v_q16_;
    std::vector<uint16_t> node_phase_u16_;
    std::vector<int32_t> next_u_q16_;
    std::vector<int32_t> next_v_q16_;
    std::vector<uint16_t> next_phase_u16_;
};

}  // namespace eng::algo
