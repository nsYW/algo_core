#pragma once

#include "algo_bit_ops.h"
#include "fast_primitives.h"
#include "q16_transcendental.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace eng::algo {
struct HawkesExcitationRule {
    uint8_t src_motif     = 0u;
    uint8_t dst_motif     = 0u;
    int32_t weight_q16    = 0;
    int32_t delay_mix_q16 = 32768;
};

struct SpectralRadiusBoundsQ16 {
    int32_t lower_q16 = 0;
    int32_t upper_q16 = 0;
};

template <size_t NumMotifs, size_t AnchorsPerEntity = 4u>
class Erlang2HawkesNet {
    static_assert(NumMotifs >= 1u && NumMotifs <= 32u, "NumMotifs must be in [1, 32]");
    static_assert(AnchorsPerEntity >= 1u, "AnchorsPerEntity must be >= 1");

public:
    static constexpr int32_t kMaxStateQ16 = 655360;
    static constexpr int32_t kDriveCapQ16 = 163840;
    static constexpr int32_t kFloorEpsQ16 = 16;

    Erlang2HawkesNet() noexcept {
        gamma_q16_.fill(45875);
        omega_q16_.fill(32768);
    }

    void Reset() noexcept {
        entity_to_slot_.Clear();
        slot_entity_id_.clear();
        slot_last_step_.clear();
        slot_active_mask_.clear();
        slot_ref_mask_.clear();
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

    [[nodiscard]] bool TrySetRulesWithDestinationMix(std::span<const HawkesExcitationRule> rules) {
        auto next_mix = omega_q16_;
        std::array<bool, NumMotifs> assigned{};
        for (const auto& r : rules) {
            if (r.weight_q16 <= 0) continue;
            if (r.src_motif >= NumMotifs || r.dst_motif >= NumMotifs ||
                r.delay_mix_q16 < 0 || r.delay_mix_q16 > q16::kOne) return false;
            const size_t dst = r.dst_motif;
            if (assigned[dst] && next_mix[dst] != r.delay_mix_q16) return false;
            assigned[dst] = true;
            next_mix[dst] = r.delay_mix_q16;
        }
        std::vector<HawkesExcitationRule> next_rules(rules.begin(), rules.end());
        rules_.swap(next_rules);
        omega_q16_ = next_mix;
        return true;
    }

    [[nodiscard]] size_t ActiveEntityCount() const noexcept {
        return slot_entity_id_.size();
    }

    [[nodiscard]] uint64_t TotalImpulsesInjected() const noexcept {
        return total_impulses_;
    }

    [[nodiscard]] SpectralRadiusBoundsQ16 ComputeSpectralRadiusBoundsQ16(int32_t iterations = 48) const noexcept {
        constexpr uint64_t kMaxEntry = 1ULL << 38u;  // 32 * 2^38 * 2^20 = 2^63 < UINT64_MAX
        std::array<std::array<uint64_t, NumMotifs>, NumMotifs> mat{};
        for (const auto& r : rules_) {
            if (r.src_motif < NumMotifs && r.dst_motif < NumMotifs && r.weight_q16 > 0) {
                uint64_t& cell = mat[r.dst_motif][r.src_motif];
                const uint64_t add = static_cast<uint64_t>(r.weight_q16);
                cell = (cell + add > kMaxEntry) ? kMaxEntry : (cell + add);
            }
        }

        std::array<uint32_t, NumMotifs> reach{};
        for (size_t i = 0u; i < NumMotifs; ++i) {
            uint32_t row_mask = 0u;
            for (size_t j = 0u; j < NumMotifs; ++j) {
                if (mat[i][j] > 0ULL) row_mask |= (1u << j);
            }
            reach[i] = row_mask;
        }
        for (size_t k = 0u; k < NumMotifs; ++k) {
            const uint32_t bit_k = 1u << k;
            const uint32_t rk = reach[k];
            for (size_t i = 0u; i < NumMotifs; ++i) {
                if ((reach[i] & bit_k) != 0u) reach[i] |= rk;
            }
        }

        const int32_t iters = std::clamp(iterations, 1, 256);
        uint32_t visited = 0u;
        uint64_t global_lo = 0ULL;
        uint64_t global_hi = 0ULL;

        for (size_t i = 0u; i < NumMotifs; ++i) {
            const uint32_t bit_i = 1u << i;
            if ((visited & bit_i) != 0u) continue;
            if ((reach[i] & bit_i) == 0u) {
                visited |= bit_i;
                continue;
            }

            std::array<size_t, NumMotifs> nodes{};
            size_t m = 0u;
            for (size_t j = 0u; j < NumMotifs; ++j) {
                if (((reach[i] & (1u << j)) != 0u) && ((reach[j] & bit_i) != 0u)) {
                    nodes[m++] = j;
                    visited |= (1u << j);
                }
            }

            uint64_t scc_lo = 0ULL;
            uint64_t scc_hi = 0ULL;

            if (m == 1u) {
                scc_lo = mat[nodes[0]][nodes[0]];
                scc_hi = scc_lo;
            } else if (m == 2u) {
                const uint64_t a = mat[nodes[0]][nodes[0]];
                const uint64_t d = mat[nodes[1]][nodes[1]];
                const uint64_t b = mat[nodes[0]][nodes[1]];
                const uint64_t c = mat[nodes[1]][nodes[0]];
                const uint64_t max_e = (std::max)({a, b, c, d});
                uint32_t shift = 0u;
                while ((max_e >> shift) > (1ULL << 28u)) ++shift;
                const uint64_t as = a >> shift;
                const uint64_t ds = d >> shift;
                const uint64_t bs = b >> shift;
                const uint64_t cs = c >> shift;
                const uint64_t diff = (as >= ds) ? (as - ds) : (ds - as);
                const uint64_t disc_lo = diff * diff + 4ULL * bs * cs;
                const uint64_t r_lo = ExactISqrt64(disc_lo);
                if (shift == 0u) {
                    const uint64_t r_hi = (r_lo * r_lo == disc_lo) ? r_lo : (r_lo + 1ULL);
                    scc_lo = (as + ds + r_lo) >> 1u;
                    scc_hi = (as + ds + r_hi + 1ULL) >> 1u;
                } else {
                    const uint64_t a_up = as + 1ULL;
                    const uint64_t d_up = ds + 1ULL;
                    const uint64_t b_up = bs + 1ULL;
                    const uint64_t c_up = cs + 1ULL;
                    const uint64_t diff_up = diff + 1ULL;
                    const uint64_t disc_hi = diff_up * diff_up + 4ULL * b_up * c_up;
                    const uint64_t r_hi = ExactISqrt64(disc_hi) + 1ULL;
                    scc_lo = ((as + ds + r_lo) >> 1u) << shift;
                    scc_hi = ((a_up + d_up + r_hi + 1ULL) >> 1u) << shift;
                }
            } else {
                uint64_t r_min = (std::numeric_limits<uint64_t>::max)();
                uint64_t r_max = 0ULL;
                for (size_t a = 0u; a < m; ++a) {
                    uint64_t row_sum = 0ULL;
                    for (size_t b = 0u; b < m; ++b) row_sum += mat[nodes[a]][nodes[b]];
                    if (row_sum < r_min) r_min = row_sum;
                    if (row_sum > r_max) r_max = row_sum;
                }
                uint64_t sigma = 1ULL;
                if (r_max <= (1ULL << 31u)) {
                    sigma = (std::max)(1ULL, ExactISqrt64(r_min * r_max));
                } else {
                    sigma = (std::max)(1ULL, (r_min >> 1u) + (r_max >> 1u));
                }

                constexpr uint64_t kVecScale = 1ULL << 20u;
                std::array<uint64_t, NumMotifs> vec{};
                std::array<uint64_t, NumMotifs> next{};
                for (size_t a = 0u; a < m; ++a) vec[a] = kVecScale;

                for (int32_t it = 0; it < iters; ++it) {
                    uint64_t max_y = 0ULL;
                    for (size_t a = 0u; a < m; ++a) {
                        uint64_t acc = sigma * vec[a];
                        for (size_t b = 0u; b < m; ++b) {
                            acc += mat[nodes[a]][nodes[b]] * vec[b];
                        }
                        next[a] = acc;
                        if (acc > max_y) max_y = acc;
                    }
                    if (max_y == 0ULL) break;
                    for (size_t a = 0u; a < m; ++a) {
                        const uint64_t scaled = bits::MulDivU64Sat(next[a], kVecScale, max_y);
                        vec[a] = (scaled == 0ULL) ? 1ULL : scaled;
                    }
                }

                scc_lo = (std::numeric_limits<uint64_t>::max)();
                scc_hi = 0ULL;
                for (size_t a = 0u; a < m; ++a) {
                    uint64_t num = 0ULL;
                    for (size_t b = 0u; b < m; ++b) {
                        num += mat[nodes[a]][nodes[b]] * vec[b];
                    }
                    const uint64_t xa = vec[a];
                    const uint64_t lo_a = num / xa;
                    const uint64_t hi_a = (num + xa - 1ULL) / xa;
                    if (lo_a < scc_lo) scc_lo = lo_a;
                    if (hi_a > scc_hi) scc_hi = hi_a;
                }
            }

            if (scc_lo > global_lo) global_lo = scc_lo;
            if (scc_hi > global_hi) global_hi = scc_hi;
        }

        const uint64_t max_i32 = static_cast<uint64_t>((std::numeric_limits<int32_t>::max)());
        return {
            static_cast<int32_t>((std::min)(global_lo, max_i32)),
            static_cast<int32_t>((std::min)(global_hi, max_i32))
        };
    }

    [[nodiscard]] int32_t ComputeSpectralRadiusQ16(int32_t iterations = 48) const noexcept {
        return ComputeSpectralRadiusBoundsQ16(iterations).upper_q16;
    }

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
        const int64_t next_u = static_cast<int64_t>(u_q16_[idx]) + static_cast<int64_t>(amount_q16);
        u_q16_[idx] = static_cast<int32_t>((std::min)(static_cast<int64_t>(kMaxStateQ16), next_u));
        slot_active_mask_[slot] |= (1u << motif);
        slot_last_step_[slot] = step;
        if (add_refractory) {
            ref_u_q4_[idx] = static_cast<uint8_t>((std::min)(63u, static_cast<uint32_t>(ref_u_q4_[idx]) + 16u));
            slot_ref_mask_[slot] |= (1u << motif);
        }
        if (anchor_target_id != 0u && anchor_target_id != entity_id) {
            const uint16_t str = static_cast<uint16_t>((std::min)(65535, amount_q16 >> 4));
            if (str > 0u) {
                UpsertAnchor(slot, static_cast<uint8_t>(motif), anchor_target_id, str);
            }
        }
        ++total_impulses_;
    }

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

    int32_t QuenchAndReroute(
        uint32_t entity_id,
        size_t motif_to_quench,
        int32_t retain_q16,
        size_t reroute_motif,
        int32_t reroute_q16,
        int32_t step,
        uint32_t new_anchor_id = 0u) noexcept {
        if (entity_id == 0u || motif_to_quench >= NumMotifs) return 0;
        const size_t slot = entity_to_slot_.Find(entity_id);
        if (slot == FlatU32SlotMap::kNpos) return 0;

        const size_t idx = slot * NumMotifs + motif_to_quench;
        const int32_t old_energy = u_q16_[idx] + v_q16_[idx];
        if (old_energy <= 0) return 0;

        const int32_t r_clamp = std::clamp(retain_q16, 0, q16::kOne);
        const int32_t raw_u = q16::Mul(u_q16_[idx], r_clamp);
        const int32_t raw_v = q16::Mul(v_q16_[idx], r_clamp);
        const int32_t new_u = (raw_u < kFloorEpsQ16) ? 0 : raw_u;
        const int32_t new_v = (raw_v < kFloorEpsQ16) ? 0 : raw_v;
        const int32_t quenched = old_energy - (new_u + new_v);

        u_q16_[idx] = new_u;
        v_q16_[idx] = new_v;
        if ((std::max)(new_u, new_v) == 0) {
            slot_active_mask_[slot] &= ~(1u << motif_to_quench);
        }

        const size_t a_base = slot * AnchorsPerEntity;
        for (size_t k = 0u; k < AnchorsPerEntity; ++k) {
            if (anchor_motif_[a_base + k] == motif_to_quench && anchor_strength_[a_base + k] > 0u) {
                const uint16_t scaled_str = static_cast<uint16_t>(
                    (static_cast<int64_t>(anchor_strength_[a_base + k]) * r_clamp) >> 16);
                if (scaled_str < 24u || (std::max)(new_u, new_v) == 0) {
                    anchor_strength_[a_base + k] = 0u;
                    anchor_target_[a_base + k] = 0u;
                } else {
                    anchor_strength_[a_base + k] = scaled_str;
                }
            }
        }

        slot_last_step_[slot] = step;
        if (quenched > 0 && reroute_motif < NumMotifs && reroute_motif != motif_to_quench && reroute_q16 > 0) {
            const int32_t transfer = q16::Mul(quenched, std::clamp(reroute_q16, 0, q16::kOne));
            if (transfer > 0) {
                const size_t r_idx = slot * NumMotifs + reroute_motif;
                const int64_t next_u = static_cast<int64_t>(u_q16_[r_idx]) + static_cast<int64_t>(transfer);
                u_q16_[r_idx] = static_cast<int32_t>((std::min)(static_cast<int64_t>(kMaxStateQ16), next_u));
                slot_active_mask_[slot] |= (1u << reroute_motif);
                if (new_anchor_id != 0u && new_anchor_id != entity_id) {
                    const uint16_t str = static_cast<uint16_t>((std::min)(65535, transfer >> 4));
                    if (str > 0u) {
                        UpsertAnchor(slot, static_cast<uint8_t>(reroute_motif), new_anchor_id, str);
                    }
                }
            }
        }
        return quenched;
    }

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
                if ((std::max)(u_next, v_next) < kFloorEpsQ16) {
                    u_q16_[idx] = 0;
                    v_q16_[idx] = 0;
                } else {
                    u_q16_[idx] = u_next;
                    v_q16_[idx] = v_next;
                    new_mask |= (1u << m);
                }
            }

            uint32_t ref_mask = slot_ref_mask_[i];
            uint32_t new_ref_mask = 0u;
            while (ref_mask != 0u) {
                const uint32_t m = bits::Ctz64(static_cast<uint64_t>(ref_mask));
                ref_mask &= (ref_mask - 1u);
                const uint8_t r = static_cast<uint8_t>(ref_u_q4_[base + m] >> 1u);
                ref_u_q4_[base + m] = r;
                if (r != 0u) new_ref_mask |= (1u << m);
            }
            slot_ref_mask_[i] = new_ref_mask;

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
            if (new_mask == 0u && new_ref_mask == 0u &&
                (static_cast<int64_t>(current_step) - static_cast<int64_t>(slot_last_step_[i])) > idle_evict_steps) {
                RemoveSlotSwapBack(i);
            }
        }
    }

    [[nodiscard]] int32_t EvaluateDriveQ16(
        uint32_t entity_id,
        size_t motif,
        int32_t& out_refractory_mult_q16,
        uint32_t& out_anchor_target_id) const noexcept {
        out_refractory_mult_q16 = q16::kOne;
        out_anchor_target_id = 0u;
        if (entity_id == 0u || motif >= NumMotifs) return 0;

        const size_t slot = entity_to_slot_.Find(entity_id);
        if (slot == FlatU32SlotMap::kNpos) return 0;

        const size_t idx = slot * NumMotifs + motif;
        out_refractory_mult_q16 = kRefractoryLut[ref_u_q4_[idx] & 63u];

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
    class FlatU32SlotMap {
    public:
        static constexpr size_t kNpos = ~size_t(0u);

        struct Entry {
            uint32_t key = 0u;
            uint32_t val = 0u;
        };

        void Clear() noexcept {
            std::fill(table_.begin(), table_.end(), Entry{});
            size_ = 0u;
        }

        [[nodiscard]] size_t Find(uint32_t key) const noexcept {
            if (key == 0u || table_.empty()) return kNpos;
            const size_t mask = table_.size() - 1u;
            size_t pos = static_cast<size_t>(bits::Mix64(key)) & mask;
            while (table_[pos].key != 0u) {
                if (table_[pos].key == key) return static_cast<size_t>(table_[pos].val);
                pos = (pos + 1u) & mask;
            }
            return kNpos;
        }

        void Update(uint32_t key, uint32_t val) noexcept {
            if (key == 0u || table_.empty()) return;
            const size_t mask = table_.size() - 1u;
            size_t pos = static_cast<size_t>(bits::Mix64(key)) & mask;
            while (table_[pos].key != 0u) {
                if (table_[pos].key == key) {
                    table_[pos].val = val;
                    return;
                }
                pos = (pos + 1u) & mask;
            }
        }

        void Insert(uint32_t key, uint32_t val) {
            if (key == 0u) return;
            if ((size_ + 1u) * 10u >= table_.size() * 7u) {
                Rehash(table_.empty() ? 16u : (table_.size() << 1u));
            }
            const size_t mask = table_.size() - 1u;
            size_t pos = static_cast<size_t>(bits::Mix64(key)) & mask;
            while (table_[pos].key != 0u) {
                if (table_[pos].key == key) {
                    table_[pos].val = val;
                    return;
                }
                pos = (pos + 1u) & mask;
            }
            table_[pos] = {key, val};
            ++size_;
        }

        void Erase(uint32_t key) noexcept {
            if (key == 0u || table_.empty()) return;
            const size_t mask = table_.size() - 1u;
            size_t pos = static_cast<size_t>(bits::Mix64(key)) & mask;
            while (table_[pos].key != 0u && table_[pos].key != key) {
                pos = (pos + 1u) & mask;
            }
            if (table_[pos].key == 0u) return;

            size_t hole = pos;
            size_t cur = (pos + 1u) & mask;
            while (table_[cur].key != 0u) {
                const size_t home = static_cast<size_t>(bits::Mix64(table_[cur].key)) & mask;
                if (((cur - home) & mask) >= ((cur - hole) & mask)) {
                    table_[hole] = table_[cur];
                    hole = cur;
                }
                cur = (cur + 1u) & mask;
            }
            table_[hole] = Entry{};
            --size_;
        }

    private:
        void Rehash(size_t new_cap) {
            std::vector<Entry> next(new_cap);
            const size_t mask = new_cap - 1u;
            for (const auto& e : table_) {
                if (e.key == 0u) continue;
                size_t pos = static_cast<size_t>(bits::Mix64(e.key)) & mask;
                while (next[pos].key != 0u) pos = (pos + 1u) & mask;
                next[pos] = e;
            }
            table_.swap(next);
        }

        std::vector<Entry> table_;
        size_t size_ = 0u;
    };

    static constexpr std::array<int32_t, 64> BuildRefractoryLut() noexcept {
        std::array<int32_t, 64> lut{};
        for (size_t r = 0u; r < 64u; ++r) {
            const int32_t e = q16::ExpNeg(static_cast<int32_t>(r << 12u));
            lut[r] = (e < 9830) ? 9830 : e;
        }
        return lut;
    }

    static constexpr std::array<int32_t, 64> kRefractoryLut = BuildRefractoryLut();

    size_t GetOrCreateSlot(uint32_t entity_id, int32_t step) {
        const size_t existing = entity_to_slot_.Find(entity_id);
        if (existing != FlatU32SlotMap::kNpos) return existing;
        const size_t slot = slot_entity_id_.size();
        entity_to_slot_.Insert(entity_id, static_cast<uint32_t>(slot));
        slot_entity_id_.push_back(entity_id);
        slot_last_step_.push_back(step);
        slot_active_mask_.push_back(0u);
        slot_ref_mask_.push_back(0u);
        u_q16_.resize((slot + 1u) * NumMotifs, 0);
        v_q16_.resize((slot + 1u) * NumMotifs, 0);
        ref_u_q4_.resize((slot + 1u) * NumMotifs, 0u);
        anchor_target_.resize((slot + 1u) * AnchorsPerEntity, 0u);
        anchor_motif_.resize((slot + 1u) * AnchorsPerEntity, 0u);
        anchor_strength_.resize((slot + 1u) * AnchorsPerEntity, 0u);
        return slot;
    }

    void UpsertAnchor(size_t slot, uint8_t motif, uint32_t target_id, uint16_t strength) noexcept {
        if (strength == 0u) return;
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
        entity_to_slot_.Erase(slot_entity_id_[slot]);
        if (slot != last) {
            const uint32_t moved_id = slot_entity_id_[last];
            slot_entity_id_[slot] = moved_id;
            slot_last_step_[slot] = slot_last_step_[last];
            slot_active_mask_[slot] = slot_active_mask_[last];
            slot_ref_mask_[slot] = slot_ref_mask_[last];
            entity_to_slot_.Update(moved_id, static_cast<uint32_t>(slot));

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
        slot_ref_mask_.pop_back();
        u_q16_.resize(slot_entity_id_.size() * NumMotifs);
        v_q16_.resize(slot_entity_id_.size() * NumMotifs);
        ref_u_q4_.resize(slot_entity_id_.size() * NumMotifs);
        anchor_target_.resize(slot_entity_id_.size() * AnchorsPerEntity);
        anchor_motif_.resize(slot_entity_id_.size() * AnchorsPerEntity);
        anchor_strength_.resize(slot_entity_id_.size() * AnchorsPerEntity);
    }

    std::array<int32_t, NumMotifs> gamma_q16_{};
    std::array<int32_t, NumMotifs> omega_q16_{};
    std::vector<HawkesExcitationRule> rules_;

    FlatU32SlotMap entity_to_slot_;
    std::vector<uint32_t> slot_entity_id_;
    std::vector<int32_t> slot_last_step_;
    std::vector<uint32_t> slot_active_mask_;
    std::vector<uint32_t> slot_ref_mask_;
    std::vector<int32_t> u_q16_;
    std::vector<int32_t> v_q16_;
    std::vector<uint8_t> ref_u_q4_;
    std::vector<uint32_t> anchor_target_;
    std::vector<uint8_t> anchor_motif_;
    std::vector<uint16_t> anchor_strength_;
    uint64_t total_impulses_ = 0u;
};

}
