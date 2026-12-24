#pragma once

#include "algo_bit_ops.h"
#include "fast_primitives.h"
#include "q16_transcendental.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace eng::algo {
class HopfGraphFieldQ16 {
public:
    struct MacroParams {
        int32_t u_eq_q16           = 28180;
        int32_t v_eq_q16           = 34079;
        int32_t target_r2_q16      = 865;
        int32_t hopf_gain_q16      = 1572864;
        int32_t omega_rot_q16      = 36700;
        int32_t cubic_wall_q16     = 49152;
        int32_t dt_q16             = 36045;
        int32_t min_state_q16      = 7864;
        int32_t max_state_q16      = 57672;
        int32_t regional_wave_q16  = 9175;
        int32_t kuramoto_k_q16     = 1252;
        int32_t diff_blend_q16     = 16384;
        int32_t macro_pull_q16     = 16384;
        int32_t node_min_state_q16 = 5243;
        int32_t node_max_state_q16 = 60293;
        int32_t corridor_u_q16     = 5243;
        int32_t corridor_v_q16     = 9830;
        int32_t forcing_gain_q16   = 13107;
    };

    HopfGraphFieldQ16() = default;

    void Initialize(
        size_t node_count,
        std::span<const uint32_t> csr_row_off,
        std::span<const uint32_t> csr_adj,
        uint64_t world_seed,
        std::span<const int32_t> corridor_partner = {},
        const MacroParams& init_params = {}) {
        node_count_ = node_count;
        csr_row_off_.assign(csr_row_off.begin(), csr_row_off.end());
        csr_adj_.assign(csr_adj.begin(), csr_adj.end());
        corridor_partner_.assign(node_count, -1);
        for (size_t i = 0u; i < node_count && i < corridor_partner.size(); ++i) {
            corridor_partner_[i] = corridor_partner[i];
        }

        const int32_t macro_min = (std::min)(init_params.min_state_q16, init_params.max_state_q16);
        const int32_t macro_max = (std::max)(init_params.min_state_q16, init_params.max_state_q16);
        macro_u_q16_ = std::clamp(init_params.u_eq_q16 - 655, macro_min, macro_max);
        macro_v_q16_ = std::clamp(init_params.v_eq_q16 + 2621, macro_min, macro_max);

        node_u_q16_.resize(node_count, macro_u_q16_);
        node_v_q16_.resize(node_count, macro_v_q16_);
        node_phase_u16_.resize(node_count, 0u);
        node_omega_u16_.resize(node_count, 0u);
        next_u_q16_.resize(node_count, 0);
        next_v_q16_.resize(node_count, 0);
        next_phase_u16_.resize(node_count, 0u);

        const int32_t node_min = (std::min)(init_params.node_min_state_q16, init_params.node_max_state_q16);
        const int32_t node_max = (std::max)(init_params.node_min_state_q16, init_params.node_max_state_q16);
        for (size_t i = 0u; i < node_count; ++i) {
            const uint32_t h = philox::NextU32(world_seed, 0u, 101u, static_cast<uint32_t>(i), 0u);
            const int32_t u_q16 = static_cast<int32_t>(h & 0xFFFFu);
            node_phase_u16_[i] = static_cast<uint16_t>(u_q16);
            node_omega_u16_[i] = static_cast<uint16_t>(65536u / (18u + static_cast<uint32_t>(i % 19u)));
            node_u_q16_[i] = std::clamp(20972 + q16::Mul(15729, u_q16), node_min, node_max);
            node_v_q16_[i] = std::clamp(29491 + q16::Mul(15729, q16::kOne - u_q16), (std::max)(node_min, 6554), node_max);
        }
    }

    void Step(
        const MacroParams& p = {},
        int32_t macro_u_bias_q16 = 0,
        int32_t macro_v_bias_q16 = 0,
        std::span<const int32_t> node_u_forcing_q16 = {},
        std::span<const int32_t> node_v_forcing_q16 = {}) noexcept {
        const int32_t macro_min = (std::min)(p.min_state_q16, p.max_state_q16);
        const int32_t macro_max = (std::max)(p.min_state_q16, p.max_state_q16);
        const int32_t du0 = macro_u_q16_ - p.u_eq_q16;
        const int32_t dv0 = macro_v_q16_ - p.v_eq_q16;

        constexpr int64_t kInvTwoPiQ32 = 683565276LL;
        const int64_t omega_dt_q16 = (static_cast<int64_t>(p.omega_rot_q16) * static_cast<int64_t>(p.dt_q16)) >> 16;
        const int64_t half_phase_i64 =
            (omega_dt_q16 * kInvTwoPiQ32 + ((omega_dt_q16 >= 0) ? (1LL << 32) : -(1LL << 32))) >> 33;
        const uint16_t half_phase = static_cast<uint16_t>(half_phase_i64);
        const int32_t cos_h = q16::Cos(half_phase);
        const int32_t sin_h = q16::Sin(half_phase);

        const int32_t du1 = q16::Mul(du0, cos_h) + q16::Mul(dv0, sin_h);
        const int32_t dv1 = -q16::Mul(du0, sin_h) + q16::Mul(dv0, cos_h);

        const int64_t r2_q16 = (static_cast<int64_t>(du1) * du1 + static_cast<int64_t>(dv1) * dv1 + 32768LL) >> 16;
        int32_t lambda_q16 = q16::kOne;
        if (r2_q16 > 0 && p.hopf_gain_q16 > 0 && p.dt_q16 > 0) {
            if (p.target_r2_q16 > 0) {
                const uint64_t g_r0_q16 = bits::MulDivU64Sat(
                    static_cast<uint64_t>(p.hopf_gain_q16),
                    static_cast<uint64_t>(p.target_r2_q16),
                    static_cast<uint64_t>(q16::kOne));
                const uint64_t alpha_u64 = bits::MulDivU64Sat(
                    2ULL * g_r0_q16, static_cast<uint64_t>(p.dt_q16), static_cast<uint64_t>(q16::kOne));
                const int32_t alpha_q16 = static_cast<int32_t>((std::min)(alpha_u64, 1114112ULL));
                const uint64_t e_q16 = static_cast<uint64_t>(q16::ExpNeg(alpha_q16));
                const uint64_t denom_q32 = static_cast<uint64_t>(r2_q16) * (static_cast<uint64_t>(q16::kOne) - e_q16)
                                         + static_cast<uint64_t>(p.target_r2_q16) * e_q16;
                if (denom_q32 > 0ULL) {
                    const uint64_t ratio_q32 = bits::MulDivU64Sat(
                        static_cast<uint64_t>(p.target_r2_q16) << 16u, 1ULL << 32u, denom_q32);
                    const uint64_t lam = ExactISqrt64(ratio_q32);
                    lambda_q16 = static_cast<int32_t>((std::min)(lam, 262144ULL));
                }
            } else {
                const uint64_t g_r2_q16 = bits::MulDivU64Sat(
                    static_cast<uint64_t>(p.hopf_gain_q16),
                    static_cast<uint64_t>(r2_q16),
                    static_cast<uint64_t>(q16::kOne));
                const uint64_t two_dt_g_r2 = bits::MulDivU64Sat(
                    2ULL * g_r2_q16, static_cast<uint64_t>(p.dt_q16), static_cast<uint64_t>(q16::kOne));
                const uint64_t denom_q16 = static_cast<uint64_t>(q16::kOne) + two_dt_g_r2;
                const uint64_t ratio_q32 = bits::MulDivU64Sat(static_cast<uint64_t>(q16::kOne), 1ULL << 32u, denom_q16);
                lambda_q16 = static_cast<int32_t>(ExactISqrt64(ratio_q32));
            }
        }

        const int32_t du_rad = q16::MulTowardZero(du1, lambda_q16);
        const int32_t dv_rad = q16::MulTowardZero(dv1, lambda_q16);
        const int32_t du2 = du_rad + q16::Mul(p.dt_q16, -q16::Mul(p.cubic_wall_q16, q16::Cube(du_rad)) + macro_u_bias_q16);
        const int32_t dv2 = dv_rad + q16::Mul(p.dt_q16, -q16::Mul(p.cubic_wall_q16, q16::Cube(dv_rad)) + macro_v_bias_q16);

        const int32_t du3 = q16::Mul(du2, cos_h) + q16::Mul(dv2, sin_h);
        const int32_t dv3 = -q16::Mul(du2, sin_h) + q16::Mul(dv2, cos_h);

        macro_u_q16_ = static_cast<int32_t>(
            std::clamp(static_cast<int64_t>(p.u_eq_q16) + static_cast<int64_t>(du3),
                       static_cast<int64_t>(macro_min), static_cast<int64_t>(macro_max)));
        macro_v_q16_ = static_cast<int32_t>(
            std::clamp(static_cast<int64_t>(p.v_eq_q16) + static_cast<int64_t>(dv3),
                       static_cast<int64_t>(macro_min), static_cast<int64_t>(macro_max)));

        if (node_count_ == 0u || csr_row_off_.size() < node_count_ + 1u) return;

        const int32_t diff_blend = std::clamp(p.diff_blend_q16, 0, q16::kOne);
        const int32_t macro_pull = std::clamp(p.macro_pull_q16, 0, q16::kOne - diff_blend);
        const int32_t self_keep_q16 = q16::kOne - diff_blend - macro_pull;
        const int32_t corr_u = std::clamp(p.corridor_u_q16, 0, q16::kOne);
        const int32_t corr_v = std::clamp(p.corridor_v_q16, 0, q16::kOne);
        const int32_t node_min = (std::min)(p.node_min_state_q16, p.node_max_state_q16);
        const int32_t node_max = (std::max)(p.node_min_state_q16, p.node_max_state_q16);
        const uint32_t adj_size = static_cast<uint32_t>(csr_adj_.size());

        for (size_t i = 0u; i < node_count_; ++i) {
            const uint32_t end = (std::min)(csr_row_off_[i + 1u], adj_size);
            const uint32_t start = (std::min)(csr_row_off_[i], end);

            int64_t nb_u_sum = 0;
            int64_t nb_v_sum = 0;
            int64_t sin_diff_sum = 0;
            uint32_t valid_deg = 0u;
            const uint16_t my_phase = node_phase_u16_[i];

            for (uint32_t e = start; e < end; ++e) {
                const uint32_t nb = csr_adj_[e];
                if (nb >= node_count_) continue;
                nb_u_sum += node_u_q16_[nb];
                nb_v_sum += node_v_q16_[nb];
                const uint16_t diff = static_cast<uint16_t>(node_phase_u16_[nb] - my_phase);
                sin_diff_sum += q16::Sin(diff);
                ++valid_deg;
            }

            int32_t nb_u_avg = (valid_deg > 0u) ? static_cast<int32_t>(nb_u_sum / static_cast<int64_t>(valid_deg)) : macro_u_q16_;
            int32_t nb_v_avg = (valid_deg > 0u) ? static_cast<int32_t>(nb_v_sum / static_cast<int64_t>(valid_deg)) : macro_v_q16_;

            const int32_t partner = corridor_partner_[i];
            if (partner >= 0 && static_cast<size_t>(partner) < node_count_) {
                nb_v_avg = q16::Mul(q16::kOne - corr_v, nb_v_avg) + q16::Mul(corr_v, node_v_q16_[static_cast<size_t>(partner)]);
                nb_u_avg = q16::Mul(q16::kOne - corr_u, nb_u_avg) + q16::Mul(corr_u, node_u_q16_[static_cast<size_t>(partner)]);
            }

            const int64_t avg_sin = (valid_deg > 0u) ? (sin_diff_sum / static_cast<int64_t>(valid_deg)) : 0LL;
            const int64_t kuramoto_delta = -(static_cast<int64_t>(p.kuramoto_k_q16) * avg_sin) >> 16;
            const uint16_t next_phase = static_cast<uint16_t>(
                static_cast<int64_t>(my_phase) + static_cast<int64_t>(node_omega_u16_[i]) + kuramoto_delta);
            next_phase_u16_[i] = next_phase;

            const int32_t wave = q16::Mul(p.regional_wave_q16, q16::Sin(next_phase));
            const int32_t f_u = (i < node_u_forcing_q16.size()) ? q16::Mul(p.forcing_gain_q16, q16::Tanh(node_u_forcing_q16[i])) : 0;
            const int32_t f_v = (i < node_v_forcing_q16.size()) ? q16::Mul(p.forcing_gain_q16, q16::Tanh(node_v_forcing_q16[i])) : 0;

            const int64_t nu = static_cast<int64_t>(q16::Mul(self_keep_q16, node_u_q16_[i]))
                             + static_cast<int64_t>(q16::Mul(diff_blend, nb_u_avg))
                             + static_cast<int64_t>(q16::Mul(macro_pull, macro_u_q16_ + wave))
                             + static_cast<int64_t>(f_u);
            const int64_t nv = static_cast<int64_t>(q16::Mul(self_keep_q16, node_v_q16_[i]))
                             + static_cast<int64_t>(q16::Mul(diff_blend, nb_v_avg))
                             + static_cast<int64_t>(q16::Mul(macro_pull, macro_v_q16_ - (wave >> 1)))
                             + static_cast<int64_t>(f_v);

            next_u_q16_[i] = static_cast<int32_t>(std::clamp(nu, static_cast<int64_t>(node_min), static_cast<int64_t>(node_max)));
            next_v_q16_[i] = static_cast<int32_t>(std::clamp(nv, static_cast<int64_t>(node_min), static_cast<int64_t>(node_max)));
        }

        node_u_q16_.swap(next_u_q16_);
        node_v_q16_.swap(next_v_q16_);
        node_phase_u16_.swap(next_phase_u16_);
    }

    [[nodiscard]] static int32_t ComputeShannonEntropyBitsQ16(std::span<const uint64_t> counts) noexcept {
        uint64_t total = 0u;
        for (uint64_t c : counts) {
            if (c > (std::numeric_limits<uint64_t>::max)() - total) {
                total = (std::numeric_limits<uint64_t>::max)();
                break;
            }
            total += c;
        }
        if (total == 0u) return 0;

        const uint64_t log2_total = static_cast<uint64_t>(q16::Log2U64(total));
        uint64_t acc_q = 0u;
        uint64_t acc_r = 0u;
        for (uint64_t c : counts) {
            if (c == 0u) continue;
            const uint64_t log2_c = static_cast<uint64_t>(q16::Log2U64(c));
            if (log2_total <= log2_c) continue;
            const uint64_t diff = log2_total - log2_c;
            uint64_t lo = 0u;
            uint64_t hi = 0u;
            bits::MulU64Full(c, diff, lo, hi);
            const uint64_t lo2 = lo + acc_r;
            if (lo2 < lo) ++hi;
            lo = lo2;
            uint64_t q = 0u;
            if (hi == 0u) {
                q = lo / total;
                acc_r = lo % total;
            } else {
                q = bits::Div128By64Exact(hi, lo, total);
                uint64_t qd_lo = 0u;
                uint64_t qd_hi = 0u;
                bits::MulU64Full(q, total, qd_lo, qd_hi);
                acc_r = lo - qd_lo;
            }
            acc_q += q;
        }
        return static_cast<int32_t>(
            (std::min)(acc_q, static_cast<uint64_t>((std::numeric_limits<int32_t>::max)())));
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
    std::vector<uint16_t> node_omega_u16_;
    std::vector<int32_t> next_u_q16_;
    std::vector<int32_t> next_v_q16_;
    std::vector<uint16_t> next_phase_u16_;
};

}
