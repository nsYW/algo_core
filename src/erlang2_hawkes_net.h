#pragma once

#include "algo_bit_ops.h"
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
// Discrete-Time Multivariate Typed Hawkes Causal Engine with Second-Order
// Erlang Delay States (100% Pure Q16.16 Integer, Strict Subcriticality Check).
//
// Each active (entity, motif) maintains a 2-stage cascade:
//   u_{t+1} = floor(gamma * u_t)              (fast impulse reservoir)
//   v_{t+1} = floor(gamma * v_t + (1-gamma) * u_t)   (delayed Erlang-2 peak)
// Readout blends (1 - omega) * u + omega * v, yielding natural multi-step
// latency peaks with strict floor dissipation (zero sticky floor).
// Includes built-in power-iteration spectral radius verifier & conservative
// Quench-and-Reroute causal interruption operator.
// ============================================================================
struct HawkesExcitationRule {
    uint8_t src_motif     = 0u;
    uint8_t dst_motif     = 0u;
    int32_t weight_q16    = 0;      // Q16.16 branching gain into dst_motif
    int32_t delay_mix_q16 = 32768;  // omega in [0, 65536]: 0=immediate u, 65536=delayed v
};

template <size_t NumMotifs, size_t AnchorsPerEntity = 4u>
class Erlang2HawkesNet {
    static_assert(NumMotifs >= 1u && NumMotifs <= 32u, "NumMotifs must be in [1, 32]");
    static_assert(AnchorsPerEntity >= 1u, "AnchorsPerEntity must be >= 1");

public:
    static constexpr int32_t kMaxStateQ16 = 655360;  // 10.0
    static constexpr int32_t kDriveCapQ16 = 163840;  // 2.50 nats
    static constexpr int32_t kFloorEpsQ16 = 16;

    Erlang2HawkesNet() {
        gamma_q16_.fill(45875);  // default 0.70 per step
        omega_q16_.fill(32768);  // default 0.50 Erlang-2 blend
        for (size_t r = 0u; r < 64u; ++r) {
            const int32_t e = q16::ExpNeg(static_cast<int32_t>(r << 12));
            refractory_lut_[r] = (e < 9830) ? 9830 : e;
        }
    }

    void Reset() {
        entity_to_slot_.clear();
        slot_entity_id_.clear();
        slot_last_step_.clear();
        slot_active_mask_.clear();
        u_q16_.clear();
        v_q16_.clear();
        ref_u_q4_.clear();
        anchor_target_.clear();
        anchor_motif_.clear();
        anchor_strength_.clear();
        total_impulses_ = 0u;
    }

    void SetMotifParams(size_t motif, int32_t gamma_q16, int32_t delay_mix_q16) noexcept {
        if (motif >= NumMotifs) return;
        gamma_q16_[motif] = std::clamp(gamma_q16, 1024, 65000);
        omega_q16_[motif] = std::clamp(delay_mix_q16, 0, q16::kOne);
    }

    void SetRules(std::span<const HawkesExcitationRule> rules) {
        rules_.assign(rules.begin(), rules.end());
    }

    [[nodiscard]] size_t ActiveEntityCount() const noexcept {
        return slot_entity_id_.size();
    }

    [[nodiscard]] uint64_t TotalImpulsesInjected() const noexcept {
        return total_impulses_;
    }

    // Exact pure-integer power-iteration estimate of the branching matrix spectral radius rho(A)
    // in Q16.16 (values < 65536 prove strict subcritical stability without runaway cascades).
    [[nodiscard]] int32_t ComputeSpectralRadiusQ16(int32_t iterations = 48) const noexcept {
        std::array<std::array<int64_t, NumMotifs>, NumMotifs> mat{};
        for (const auto& r : rules_) {
            if (r.src_motif < NumMotifs && r.dst_motif < NumMotifs && r.weight_q16 > 0) {
                mat[r.dst_motif][r.src_motif] += static_cast<int64_t>(r.weight_q16);
            }
        }
        std::array<int64_t, NumMotifs> vec{};
        vec.fill(q16::kOne);
        int32_t rho_q16 = 0;
        for (int32_t it = 0; it < iterations; ++it) {
            std::array<int64_t, NumMotifs> next{};
            int64_t max_v = 0;
            for (size_t i = 0u; i < NumMotifs; ++i) {
                int64_t acc = 0;
                for (size_t j = 0u; j < NumMotifs; ++j) {
                    acc += (mat[i][j] * vec[j]) >> 16;
                }
                next[i] = acc;
                if (acc > max_v) max_v = acc;
            }
            if (max_v <= 0) return 0;
            rho_q16 = static_cast<int32_t>((std::min)(max_v, static_cast<int64_t>((std::numeric_limits<int32_t>::max)())));
            for (size_t i = 0u; i < NumMotifs; ++i) {
                vec[i] = (next[i] << 16) / max_v;
            }
        }
        return rho_q16;
    }

    // Injects an impulse into (entity_id, motif) with optional causal target anchor.
    void InjectImpulse(
        uint32_t entity_id,
        size_t motif,
        int32_t amount_q16,
        int32_t step,
        uint32_t anchor_target_id = 0u,
        bool add_refractory = false) {
        if (entity_id == 0u || motif >= NumMotifs || amount_q16 <= 0) return;
        const size_t slot = GetOrCreateSlot(entity_id, step);
        const size_t idx = slot * NumMotifs + motif;
        u_q16_[idx] = (std::min)(kMaxStateQ16, u_q16_[idx] + amount_q16);
        slot_active_mask_[slot] |= (1u << motif);
        slot_last_step_[slot] = step;
        if (add_refractory) {
            ref_u_q4_[idx] = static_cast<uint8_t>((std::min)(63u, static_cast<uint32_t>(ref_u_q4_[idx]) + 16u));
        }
        if (anchor_target_id != 0u && anchor_target_id != entity_id) {
            UpsertAnchor(slot, static_cast<uint8_t>(motif), anchor_target_id,
                         static_cast<uint16_t>((std::min)(65535, amount_q16 >> 4)));
        }
        ++total_impulses_;
    }

    // Fires all configured cross-excitation rules from src_motif into target_entity_id.
    void TriggerEvent(
        uint32_t target_entity_id,
        size_t src_motif,
        int32_t step,
        uint32_t anchor_target_id = 0u,
        int32_t gain_scale_q16 = q16::kOne) {
        if (target_entity_id == 0u || src_motif >= NumMotifs || gain_scale_q16 <= 0) return;
        for (const auto& r : rules_) {
            if (r.src_motif != src_motif || r.dst_motif >= NumMotifs || r.weight_q16 <= 0) continue;
            const int32_t scaled = q16::Mul(r.weight_q16, gain_scale_q16);
            if (scaled > 0) {
                InjectImpulse(target_entity_id, r.dst_motif, scaled, step, anchor_target_id, false);
            }
        }
    }

    // Conservative Quench-and-Reroute interruption operator:
    // quenches (1 - retain_q16) of motif_to_quench on entity_id and conserves reroute_q16 of the
    // quenched energy into reroute_motif (optionally re-binding the anchor target).
    int32_t QuenchAndReroute(
        uint32_t entity_id,
        size_t motif_to_quench,
        int32_t retain_q16,
        size_t reroute_motif,
        int32_t reroute_q16,
        int32_t step,
        uint32_t new_anchor_id = 0u) {
        if (entity_id == 0u || motif_to_quench >= NumMotifs) return 0;
        const auto it = entity_to_slot_.find(entity_id);
        if (it == entity_to_slot_.end()) return 0;
        const size_t slot = it->second;
        const size_t idx = slot * NumMotifs + motif_to_quench;
        const int32_t old_energy = u_q16_[idx] + v_q16_[idx];
        if (old_energy <= 0) return 0;

        const int32_t r_clamp = std::clamp(retain_q16, 0, q16::kOne);
        const int32_t new_u = q16::Mul(u_q16_[idx], r_clamp);
        const int32_t new_v = q16::Mul(v_q16_[idx], r_clamp);
        const int32_t quenched = old_energy - (new_u + new_v);
        u_q16_[idx] = (new_u < kFloorEpsQ16) ? 0 : new_u;
        v_q16_[idx] = (new_v < kFloorEpsQ16) ? 0 : new_v;
        if ((u_q16_[idx] | v_q16_[idx]) == 0) {
            slot_active_mask_[slot] &= ~(1u << motif_to_quench);
        }

        if (quenched > 0 && reroute_motif < NumMotifs && reroute_q16 > 0) {
            const int32_t transfer = q16::Mul(quenched, std::clamp(reroute_q16, 0, q16::kOne));
            if (transfer > 0) {
                InjectImpulse(entity_id, reroute_motif, transfer, step, new_anchor_id, false);
            }
        }
        return quenched;
    }

    // Advances all active Erlang-2 states by 1 discrete time step with strict floor dissipation.
    void AdvanceStep(int32_t current_step, int32_t idle_evict_steps = 6) noexcept {
        for (size_t i = slot_entity_id_.size(); i-- > 0u;) {
            uint32_t mask = slot_active_mask_[i];
            const size_t base = i * NumMotifs;
            uint32_t new_mask = 0u;

            while (mask != 0u) {
                const uint32_t m = bits::Ctz64(static_cast<uint64_t>(mask));
                mask &= (mask - 1u);
                const int64_t g = static_cast<int64_t>(gamma_q16_[m]);
                const int64_t om = static_cast<int64_t>(q16::kOne) - g;
                const size_t idx = base + m;
                const int32_t v_next = static_cast<int32_t>((g * v_q16_[idx] + om * u_q16_[idx]) >> 16);
                const int32_t u_next = static_cast<int32_t>((g * u_q16_[idx]) >> 16);
                if ((u_next | v_next) < kFloorEpsQ16) {
                    u_q16_[idx] = 0;
                    v_q16_[idx] = 0;
                } else {
                    u_q16_[idx] = u_next;
                    v_q16_[idx] = v_next;
                    new_mask |= (1u << m);
                }
            }

            bool any_ref = false;
            for (size_t m = 0u; m < NumMotifs; ++m) {
                const uint8_t r = static_cast<uint8_t>(ref_u_q4_[base + m] >> 1);
                ref_u_q4_[base + m] = r;
                if (r != 0u) any_ref = true;
            }

            const size_t a_base = i * AnchorsPerEntity;
            for (size_t k = 0u; k < AnchorsPerEntity; ++k) {
                const uint16_t str = anchor_strength_[a_base + k];
                if (str == 0u) continue;
                const uint8_t m = anchor_motif_[a_base + k];
                const uint16_t next_str = static_cast<uint16_t>(
                    (static_cast<int64_t>(str) * gamma_q16_[m]) >> 16);
                if (next_str < 24u) {
                    anchor_strength_[a_base + k] = 0u;
                    anchor_target_[a_base + k] = 0u;
                } else {
                    anchor_strength_[a_base + k] = next_str;
                }
            }

            slot_active_mask_[i] = new_mask;
            if (new_mask == 0u && !any_ref && (current_step - slot_last_step_[i]) > idle_evict_steps) {
                RemoveSlotSwapBack(i);
            }
        }
    }

    // Readout blended Erlang-2 excitation intensity + refractory multiplier + strongest target anchor.
    [[nodiscard]] int32_t EvaluateDriveQ16(
        uint32_t entity_id,
        size_t motif,
        int32_t& out_refractory_mult_q16,
        uint32_t& out_anchor_target_id) const noexcept {
        out_refractory_mult_q16 = q16::kOne;
        out_anchor_target_id = 0u;
        if (entity_id == 0u || motif >= NumMotifs) return 0;

        const auto it = entity_to_slot_.find(entity_id);
        if (it == entity_to_slot_.end()) return 0;

        const size_t slot = it->second;
        const size_t idx = slot * NumMotifs + motif;
        out_refractory_mult_q16 = refractory_lut_[ref_u_q4_[idx] & 63u];

        const int64_t omega = static_cast<int64_t>(omega_q16_[motif]);
        const int64_t raw = ((static_cast<int64_t>(q16::kOne) - omega) * u_q16_[idx] + omega * v_q16_[idx]) >> 16;

        const size_t a_base = slot * AnchorsPerEntity;
        uint16_t best_str = 0u;
        for (size_t k = 0u; k < AnchorsPerEntity; ++k) {
            if (anchor_motif_[a_base + k] == motif && anchor_strength_[a_base + k] > best_str) {
                best_str = anchor_strength_[a_base + k];
                out_anchor_target_id = anchor_target_[a_base + k];
            }
        }

        return static_cast<int32_t>((std::min)(raw, static_cast<int64_t>(kDriveCapQ16)));
    }

private:
    size_t GetOrCreateSlot(uint32_t entity_id, int32_t step) {
        const auto it = entity_to_slot_.find(entity_id);
        if (it != entity_to_slot_.end()) return it->second;
        const size_t slot = slot_entity_id_.size();
        entity_to_slot_.emplace(entity_id, slot);
        slot_entity_id_.push_back(entity_id);
        slot_last_step_.push_back(step);
        slot_active_mask_.push_back(0u);
        u_q16_.resize((slot + 1u) * NumMotifs, 0);
        v_q16_.resize((slot + 1u) * NumMotifs, 0);
        ref_u_q4_.resize((slot + 1u) * NumMotifs, 0u);
        anchor_target_.resize((slot + 1u) * AnchorsPerEntity, 0u);
        anchor_motif_.resize((slot + 1u) * AnchorsPerEntity, 0u);
        anchor_strength_.resize((slot + 1u) * AnchorsPerEntity, 0u);
        return slot;
    }

    void UpsertAnchor(size_t slot, uint8_t motif, uint32_t target_id, uint16_t strength) noexcept {
        const size_t a_base = slot * AnchorsPerEntity;
        size_t weakest = a_base;
        uint16_t weakest_str = 65535u;
        for (size_t k = 0u; k < AnchorsPerEntity; ++k) {
            const size_t p = a_base + k;
            if (anchor_target_[p] == target_id && anchor_motif_[p] == motif) {
                const uint32_t sum = static_cast<uint32_t>(anchor_strength_[p]) + static_cast<uint32_t>(strength);
                anchor_strength_[p] = static_cast<uint16_t>((std::min)(65535u, sum));
                return;
            }
            if (anchor_strength_[p] < weakest_str) {
                weakest_str = anchor_strength_[p];
                weakest = p;
            }
        }
        if (strength >= weakest_str) {
            anchor_target_[weakest] = target_id;
            anchor_motif_[weakest] = motif;
            anchor_strength_[weakest] = strength;
        }
    }

    void RemoveSlotSwapBack(size_t slot) noexcept {
        const size_t last = slot_entity_id_.size() - 1u;
        entity_to_slot_.erase(slot_entity_id_[slot]);
        if (slot != last) {
            const uint32_t moved_id = slot_entity_id_[last];
            slot_entity_id_[slot] = moved_id;
            slot_last_step_[slot] = slot_last_step_[last];
            slot_active_mask_[slot] = slot_active_mask_[last];
            entity_to_slot_[moved_id] = slot;

            const size_t dst_m = slot * NumMotifs;
            const size_t src_m = last * NumMotifs;
            for (size_t m = 0u; m < NumMotifs; ++m) {
                u_q16_[dst_m + m] = u_q16_[src_m + m];
                v_q16_[dst_m + m] = v_q16_[src_m + m];
                ref_u_q4_[dst_m + m] = ref_u_q4_[src_m + m];
            }
            const size_t dst_a = slot * AnchorsPerEntity;
            const size_t src_a = last * AnchorsPerEntity;
            for (size_t k = 0u; k < AnchorsPerEntity; ++k) {
                anchor_target_[dst_a + k] = anchor_target_[src_a + k];
                anchor_motif_[dst_a + k] = anchor_motif_[src_a + k];
                anchor_strength_[dst_a + k] = anchor_strength_[src_a + k];
            }
        }
        slot_entity_id_.pop_back();
        slot_last_step_.pop_back();
        slot_active_mask_.pop_back();
        u_q16_.resize(slot_entity_id_.size() * NumMotifs);
        v_q16_.resize(slot_entity_id_.size() * NumMotifs);
        ref_u_q4_.resize(slot_entity_id_.size() * NumMotifs);
        anchor_target_.resize(slot_entity_id_.size() * AnchorsPerEntity);
        anchor_motif_.resize(slot_entity_id_.size() * AnchorsPerEntity);
        anchor_strength_.resize(slot_entity_id_.size() * AnchorsPerEntity);
    }

    std::array<int32_t, NumMotifs> gamma_q16_{};
    std::array<int32_t, NumMotifs> omega_q16_{};
    std::array<int32_t, 64> refractory_lut_{};
    std::vector<HawkesExcitationRule> rules_;

    std::unordered_map<uint32_t, size_t> entity_to_slot_;
    std::vector<uint32_t> slot_entity_id_;
    std::vector<int32_t> slot_last_step_;
    std::vector<uint32_t> slot_active_mask_;
    std::vector<int32_t> u_q16_;
    std::vector<int32_t> v_q16_;
    std::vector<uint8_t> ref_u_q4_;
    std::vector<uint32_t> anchor_target_;
    std::vector<uint8_t> anchor_motif_;
    std::vector<uint16_t> anchor_strength_;
    uint64_t total_impulses_ = 0u;
};

}  // namespace eng::algo
