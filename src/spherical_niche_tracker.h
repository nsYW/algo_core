#pragma once

#include "fast_primitives.h"
#include "q16_transcendental.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace eng::algo {

// ============================================================================
// Unit-Sphere Niche Differentiation & Dual-Timescale Identity Tracker
// (S^{Dim-1} in Q14, 100% Pure Integer, Zero Float).
//
// Prevents behavioral homogenization among identical agents via:
//   1. Stateless Philox innate sphere prior on S^{Dim-1} (0 RAM for idle agents)
//   2. Slow exponential learning trace (long-horizon identity inertia)
//   3. Fast satiation ring buffer with cosine cross-satiation (anti-repetition)
//   4. Role-transition plasticity (re-anchors trace when identity signature changes)
//   5. Exact Q16.16 Miller-Madow bias-corrected mutual information evaluator
// ============================================================================
template <size_t Dim = 8u, size_t RecentRingSize = 4u>
class SphericalNicheTracker {
    static_assert(Dim >= 2u && Dim <= 32u, "Dim must be in [2, 32]");
    static_assert(RecentRingSize >= 1u && RecentRingSize <= 16u, "RecentRingSize must be in [1, 16]");

public:
    static constexpr int32_t kOneQ14             = 16384;
    static constexpr int64_t kTraceDecayQ16      = 61604LL;  // ~0.94 (11.2-step half-life)
    static constexpr int32_t kLearnSuccessQ14    = 4915;     // 0.30
    static constexpr int32_t kLearnAttemptQ14    = 2458;     // 0.15
    static constexpr int64_t kTraceBlendQ16      = 65536LL;  // 1.00

    static constexpr std::array<int32_t, 8> kSatiationDecayQ16 = {{
        65536, 41285, 26008, 16384, 10321, 6502, 4096, 2580
    }};

    SphericalNicheTracker() = default;

    explicit SphericalNicheTracker(size_t action_slot_count) {
        ResizeActionSlots(action_slot_count);
    }

    void ResizeActionSlots(size_t action_slot_count) {
        action_loading_q14_.assign(action_slot_count * Dim, 0);
        for (size_t s = 0u; s < action_slot_count; ++s) {
            action_loading_q14_[s * Dim] = static_cast<int16_t>(kOneQ14);
        }
    }

    void ResetEntities() {
        entity_to_slot_.clear();
        slot_entity_id_.clear();
        slot_last_step_.clear();
        slot_identity_sig_.clear();
        trace_q14_.clear();
        recent_slots_.clear();
        recent_steps_.clear();
        recent_cursor_.clear();
    }

    [[nodiscard]] size_t ActiveEntityCount() const noexcept {
        return slot_entity_id_.size();
    }

    void SetActionLoading(size_t action_slot, const std::array<int32_t, Dim>& raw_vec) noexcept {
        if ((action_slot + 1u) * Dim > action_loading_q14_.size()) return;
        std::array<int32_t, Dim> unit{};
        NormalizeToUnitQ14(raw_vec, unit);
        const size_t off = action_slot * Dim;
        for (size_t d = 0u; d < Dim; ++d) {
            action_loading_q14_[off + d] = static_cast<int16_t>(unit[d]);
        }
    }

    static void NormalizeToUnitQ14(
        const std::array<int32_t, Dim>& raw,
        std::array<int32_t, Dim>& out_q14) noexcept {
        uint64_t norm_sq = 0ULL;
        for (size_t d = 0u; d < Dim; ++d) {
            const int64_t v = static_cast<int64_t>(raw[d]);
            norm_sq += static_cast<uint64_t>(v * v);
        }
        if (norm_sq == 0ULL) {
            out_q14.fill(0);
            out_q14[0] = kOneQ14;
            return;
        }
        uint64_t norm = ExactISqrt64(norm_sq);
        if (norm == 0ULL) norm = 1ULL;
        for (size_t d = 0u; d < Dim; ++d) {
            const int64_t scaled = (static_cast<int64_t>(raw[d]) * kOneQ14) / static_cast<int64_t>(norm);
            out_q14[d] = static_cast<int32_t>(std::clamp(scaled, static_cast<int64_t>(-kOneQ14), static_cast<int64_t>(kOneQ14)));
        }
    }

    // Stateless Irwin-Hall spherical prior on S^{Dim-1} in Q14 (bit-exact across threads).
    static void ComputeInnateSphereQ14(
        uint64_t world_seed,
        uint32_t entity_id,
        std::array<int32_t, Dim>& out_vec_q14) noexcept {
        std::array<int32_t, Dim> raw{};
        for (size_t d = 0u; d < Dim; ++d) {
            const uint32_t r = philox::NextU32(world_seed, 0u, 7711u, entity_id, static_cast<uint32_t>(d));
            raw[d] = static_cast<int32_t>(r & 0xFFu)
                   + static_cast<int32_t>((r >> 8) & 0xFFu)
                   + static_cast<int32_t>((r >> 16) & 0xFFu)
                   + static_cast<int32_t>(r >> 24) - 510;
        }
        NormalizeToUnitQ14(raw, out_vec_q14);
    }

    void ComputeEffectiveNicheQ14(
        uint64_t world_seed,
        uint32_t entity_id,
        std::array<int32_t, Dim>& out_vec_q14) const noexcept {
        ComputeInnateSphereQ14(world_seed, entity_id, out_vec_q14);
        const auto it = entity_to_slot_.find(entity_id);
        if (it == entity_to_slot_.end()) return;

        const size_t off = it->second * Dim;
        std::array<int32_t, Dim> blended{};
        for (size_t d = 0u; d < Dim; ++d) {
            blended[d] = out_vec_q14[d] + static_cast<int32_t>(
                (static_cast<int64_t>(trace_q14_[off + d]) * kTraceBlendQ16) >> 16);
        }
        NormalizeToUnitQ14(blended, out_vec_q14);
    }

    // Cosine alignment in Q16.16 ([-65536, +65536]) between effective niche and action loading.
    [[nodiscard]] int32_t ComputeAlignmentQ16(
        const std::array<int32_t, Dim>& effective_niche_q14,
        size_t action_slot) const noexcept {
        if ((action_slot + 1u) * Dim > action_loading_q14_.size()) return 0;
        const size_t off = action_slot * Dim;
        int64_t dot = 0;
        for (size_t d = 0u; d < Dim; ++d) {
            dot += static_cast<int64_t>(effective_niche_q14[d]) * static_cast<int64_t>(action_loading_q14_[off + d]);
        }
        return static_cast<int32_t>(std::clamp(dot >> 12, -65536LL, 65536LL));
    }

    // Fast satiation penalty in Q16.16 (exact repeat + cosine cross-satiation over recent ring).
    [[nodiscard]] int32_t ComputeSatiationPenaltyQ16(
        uint32_t entity_id,
        size_t candidate_slot,
        int32_t current_step,
        int32_t repeat_weight_q16 = 52429,
        int32_t cross_weight_q16  = 29491,
        int32_t cross_thresh_q16  = 39322) const noexcept {
        if ((candidate_slot + 1u) * Dim > action_loading_q14_.size()) return 0;
        const auto it = entity_to_slot_.find(entity_id);
        if (it == entity_to_slot_.end()) return 0;

        const size_t slot = it->second;
        const size_t r_base = slot * RecentRingSize;
        const size_t cand_off = candidate_slot * Dim;
        int64_t penalty = 0;

        for (size_t k = 0u; k < RecentRingSize; ++k) {
            const uint32_t prev_action = recent_slots_[r_base + k];
            if (prev_action == 0xFFFFFFFFu) continue;
            const int32_t age = current_step - recent_steps_[r_base + k];
            if (age < 0 || age >= static_cast<int32_t>(kSatiationDecayQ16.size())) continue;
            const int32_t decay = kSatiationDecayQ16[static_cast<size_t>(age)];

            if (prev_action == candidate_slot) {
                penalty += (static_cast<int64_t>(repeat_weight_q16) * decay) >> 16;
            } else if ((static_cast<size_t>(prev_action) + 1u) * Dim <= action_loading_q14_.size()) {
                const size_t prev_off = static_cast<size_t>(prev_action) * Dim;
                int64_t dot = 0;
                for (size_t d = 0u; d < Dim; ++d) {
                    dot += static_cast<int64_t>(action_loading_q14_[cand_off + d])
                         * static_cast<int64_t>(action_loading_q14_[prev_off + d]);
                }
                const int32_t cos_q16 = static_cast<int32_t>(dot >> 12);
                if (cos_q16 > cross_thresh_q16) {
                    const int64_t cross = (static_cast<int64_t>(cos_q16 - cross_thresh_q16) * cross_weight_q16) >> 16;
                    penalty += (cross * decay) >> 16;
                }
            }
        }
        return static_cast<int32_t>((std::min)(penalty, 262144LL));
    }

    void RecordExecution(
        uint32_t entity_id,
        size_t action_slot,
        bool succeeded,
        int32_t current_step) {
        if (entity_id == 0u || (action_slot + 1u) * Dim > action_loading_q14_.size()) return;
        const size_t slot = GetOrCreateSlot(entity_id, current_step);
        const size_t t_off = slot * Dim;
        const size_t a_off = action_slot * Dim;
        const int32_t lr = succeeded ? kLearnSuccessQ14 : kLearnAttemptQ14;

        std::array<int32_t, Dim> next_trace{};
        for (size_t d = 0u; d < Dim; ++d) {
            const int64_t cur = trace_q14_[t_off + d];
            const int64_t delta = (static_cast<int64_t>(action_loading_q14_[a_off + d]) * lr) >> 14;
            next_trace[d] = static_cast<int32_t>(std::clamp(cur + delta, -32768LL, 32768LL));
        }
        std::array<int32_t, Dim> norm_trace{};
        NormalizeToUnitQ14(next_trace, norm_trace);
        for (size_t d = 0u; d < Dim; ++d) {
            trace_q14_[t_off + d] = static_cast<int16_t>(norm_trace[d]);
        }

        const size_t r_base = slot * RecentRingSize;
        const uint8_t cur = recent_cursor_[slot];
        recent_slots_[r_base + cur] = static_cast<uint32_t>(action_slot);
        recent_steps_[r_base + cur] = current_step;
        recent_cursor_[slot] = static_cast<uint8_t>((cur + 1u) % RecentRingSize);
        slot_last_step_[slot] = current_step;
    }

    // Re-anchors learning trace (40% old / 60% new anchor) when an entity's role signature changes.
    bool ObserveIdentityAndApplyPlasticity(
        uint32_t entity_id,
        uint32_t new_signature,
        const std::array<int32_t, Dim>& new_anchor_q14,
        int32_t current_step,
        int32_t retain_pct = 40) noexcept {
        const auto it = entity_to_slot_.find(entity_id);
        if (it == entity_to_slot_.end()) return false;
        const size_t slot = it->second;
        const uint32_t prev = slot_identity_sig_[slot];
        if (prev == 0u) {
            slot_identity_sig_[slot] = new_signature;
            return false;
        }
        if (prev == new_signature) return false;

        const int32_t r_pct = std::clamp(retain_pct, 0, 100);
        const int32_t n_pct = 100 - r_pct;
        const size_t off = slot * Dim;
        for (size_t d = 0u; d < Dim; ++d) {
            const int32_t shifted = (static_cast<int32_t>(trace_q14_[off + d]) * r_pct
                                   + new_anchor_q14[d] * n_pct) / 100;
            trace_q14_[off + d] = static_cast<int16_t>(std::clamp(shifted, -kOneQ14, kOneQ14));
        }
        slot_identity_sig_[slot] = new_signature;
        slot_last_step_[slot] = current_step;
        return true;
    }

    void DecayStep() noexcept {
        for (size_t i = 0u; i < slot_entity_id_.size(); ++i) {
            const size_t off = i * Dim;
            for (size_t d = 0u; d < Dim; ++d) {
                trace_q14_[off + d] = static_cast<int16_t>(
                    (static_cast<int64_t>(trace_q14_[off + d]) * kTraceDecayQ16) >> 16);
            }
        }
    }

    // Miller-Madow bias-corrected mutual information I_MM(Entity; Action) in Q16.16 bits
    // over a contingency matrix counts[entity * num_actions + action].
    [[nodiscard]] static int32_t ComputeMillerMadowMutualInfoBitsQ16(
        size_t num_entities,
        size_t num_actions,
        std::span<const uint32_t> counts) noexcept {
        if (num_entities == 0u || num_actions == 0u || counts.size() < num_entities * num_actions) return 0;
        std::vector<uint64_t> col_sum(num_actions, 0u);
        std::vector<uint64_t> row_sum(num_entities, 0u);
        uint64_t total = 0u;
        size_t non_zero_cells = 0u;

        for (size_t i = 0u; i < num_entities; ++i) {
            for (size_t a = 0u; a < num_actions; ++a) {
                const uint32_t c = counts[i * num_actions + a];
                if (c > 0u) {
                    row_sum[i] += c;
                    col_sum[a] += c;
                    total += c;
                    ++non_zero_cells;
                }
            }
        }
        if (total == 0u) return 0;

        auto entropy_bits_q16 = [](std::span<const uint64_t> dist, uint64_t n) -> int64_t {
            if (n == 0u) return 0;
            const int64_t log2_n = q16::Mul(q16::LnU64(n), q16::kInvLn2);
            int64_t h_sum = 0;
            for (uint64_t c : dist) {
                if (c == 0u) continue;
                const int64_t log2_c = q16::Mul(q16::LnU64(c), q16::kInvLn2);
                h_sum += static_cast<int64_t>(c) * (log2_n - log2_c);
            }
            return h_sum / static_cast<int64_t>(n);
        };

        const int64_t h_a = entropy_bits_q16(col_sum, total);
        int64_t h_a_given_i_num = 0;
        size_t active_rows = 0u;
        std::vector<uint64_t> row_buf(num_actions, 0u);
        for (size_t i = 0u; i < num_entities; ++i) {
            if (row_sum[i] == 0u) continue;
            ++active_rows;
            for (size_t a = 0u; a < num_actions; ++a) row_buf[a] = counts[i * num_actions + a];
            h_a_given_i_num += static_cast<int64_t>(row_sum[i]) * entropy_bits_q16(row_buf, row_sum[i]);
        }
        const int64_t h_a_given_i = h_a_given_i_num / static_cast<int64_t>(total);
        size_t active_cols = 0u;
        for (uint64_t c : col_sum) {
            if (c > 0u) ++active_cols;
        }

        // Miller-Madow finite-sample bias correction: (K_joint - K_row - K_col + 1) / (2 * N * ln(2))
        const int64_t dof = static_cast<int64_t>(non_zero_cells)
                          - static_cast<int64_t>(active_rows)
                          - static_cast<int64_t>(active_cols) + 1LL;
        const int64_t bias_q16 = (dof > 0)
            ? ((dof * static_cast<int64_t>(q16::kInvLn2)) / (2LL * static_cast<int64_t>(total)))
            : 0LL;
        const int64_t mi = h_a - h_a_given_i - bias_q16;
        return static_cast<int32_t>((std::max)(0LL, mi));
    }

private:
    size_t GetOrCreateSlot(uint32_t entity_id, int32_t step) {
        const auto it = entity_to_slot_.find(entity_id);
        if (it != entity_to_slot_.end()) return it->second;
        const size_t slot = slot_entity_id_.size();
        entity_to_slot_.emplace(entity_id, slot);
        slot_entity_id_.push_back(entity_id);
        slot_last_step_.push_back(step);
        slot_identity_sig_.push_back(0u);
        trace_q14_.resize((slot + 1u) * Dim, 0);
        recent_slots_.resize((slot + 1u) * RecentRingSize, 0xFFFFFFFFu);
        recent_steps_.resize((slot + 1u) * RecentRingSize, -10000);
        recent_cursor_.push_back(0u);
        return slot;
    }

    std::vector<int16_t> action_loading_q14_;
    std::unordered_map<uint32_t, size_t> entity_to_slot_;
    std::vector<uint32_t> slot_entity_id_;
    std::vector<int32_t> slot_last_step_;
    std::vector<uint32_t> slot_identity_sig_;
    std::vector<int16_t> trace_q14_;
    std::vector<uint32_t> recent_slots_;
    std::vector<int32_t> recent_steps_;
    std::vector<uint8_t> recent_cursor_;
};

}  // namespace eng::algo
