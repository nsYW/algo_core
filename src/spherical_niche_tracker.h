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
template <size_t Dim = 8u, size_t RecentRingSize = 4u>
class SphericalNicheTracker {
    static_assert(Dim >= 2u && Dim <= 32u, "Dim must be in [2, 32]");
    static_assert(RecentRingSize >= 1u && RecentRingSize <= 16u, "RecentRingSize must be in [1, 16]");

public:
    static constexpr int32_t kOneQ14             = 16384;
    static constexpr int64_t kTraceDecayQ16      = 61604LL;
    static constexpr int32_t kLearnSuccessQ14    = 4915;
    static constexpr int32_t kLearnAttemptQ14    = 2458;
    static constexpr int64_t kTraceBlendQ16      = 65536LL;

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

    void ResetEntities() noexcept {
        entity_to_slot_.Clear();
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

    static void ProjectToUnitBallQ14(
        const std::array<int32_t, Dim>& raw,
        std::array<int32_t, Dim>& out_q14) noexcept {
        constexpr uint64_t kUnitSq = static_cast<uint64_t>(kOneQ14) * static_cast<uint64_t>(kOneQ14);
        uint64_t norm_sq = 0ULL;
        for (size_t d = 0u; d < Dim; ++d) {
            const int64_t v = static_cast<int64_t>(raw[d]);
            norm_sq += static_cast<uint64_t>(v * v);
        }
        if (norm_sq <= kUnitSq) {
            for (size_t d = 0u; d < Dim; ++d) {
                out_q14[d] = std::clamp(raw[d], -kOneQ14, kOneQ14);
            }
            return;
        }
        NormalizeToUnitQ14(raw, out_q14);
    }

    static void ComputeInnateSphereQ14(
        uint64_t world_seed,
        uint32_t entity_id,
        std::array<int32_t, Dim>& out_vec_q14) noexcept {
        std::array<int32_t, Dim> raw{};
        for (size_t d = 0u; d < Dim; ++d) {
            const uint32_t r = philox::NextU32(world_seed, 0u, 7711u, entity_id, static_cast<uint32_t>(d));
            raw[d] = static_cast<int32_t>(r & 0xFFu)
                   + static_cast<int32_t>((r >> 8u) & 0xFFu)
                   + static_cast<int32_t>((r >> 16u) & 0xFFu)
                   + static_cast<int32_t>(r >> 24u) - 510;
        }
        NormalizeToUnitQ14(raw, out_vec_q14);
    }

    void ComputeEffectiveNicheQ14(
        uint64_t world_seed,
        uint32_t entity_id,
        std::array<int32_t, Dim>& out_vec_q14) const noexcept {
        ComputeInnateSphereQ14(world_seed, entity_id, out_vec_q14);
        const size_t slot = entity_to_slot_.Find(entity_id);
        if (slot == FlatU32SlotMap::kNpos) return;

        const size_t off = slot * Dim;
        uint32_t nz_or = 0u;
        for (size_t d = 0u; d < Dim; ++d) {
            nz_or |= static_cast<uint32_t>(static_cast<uint16_t>(trace_q14_[off + d]));
        }
        if (nz_or == 0u) return;

        std::array<int32_t, Dim> blended{};
        uint64_t norm_sq = 0ULL;
        for (size_t d = 0u; d < Dim; ++d) {
            const int64_t t_scaled = bits::ScaleTowardZeroQ16(trace_q14_[off + d], kTraceBlendQ16);
            blended[d] = out_vec_q14[d] + static_cast<int32_t>(t_scaled);
            const int64_t v = static_cast<int64_t>(blended[d]);
            norm_sq += static_cast<uint64_t>(v * v);
        }
        if (norm_sq == 0ULL) return;
        NormalizeToUnitQ14(blended, out_vec_q14);
    }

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

    [[nodiscard]] int32_t ComputeSatiationPenaltyQ16(
        uint32_t entity_id,
        size_t candidate_slot,
        int32_t current_step,
        int32_t repeat_weight_q16 = 52429,
        int32_t cross_weight_q16  = 29491,
        int32_t cross_thresh_q16  = 39322) const noexcept {
        if ((candidate_slot + 1u) * Dim > action_loading_q14_.size()) return 0;
        const size_t slot = entity_to_slot_.Find(entity_id);
        if (slot == FlatU32SlotMap::kNpos) return 0;

        const size_t r_base = slot * RecentRingSize;
        const size_t cand_off = candidate_slot * Dim;
        int64_t penalty = 0;

        for (size_t k = 0u; k < RecentRingSize; ++k) {
            const uint32_t prev_action = recent_slots_[r_base + k];
            if (prev_action == 0xFFFFFFFFu) continue;
            const int64_t age = static_cast<int64_t>(current_step) - static_cast<int64_t>(recent_steps_[r_base + k]);
            if (age < 0 || age >= static_cast<int64_t>(kSatiationDecayQ16.size())) continue;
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
        const int64_t lr = succeeded ? kLearnSuccessQ14 : kLearnAttemptQ14;

        std::array<int32_t, Dim> next_trace{};
        for (size_t d = 0u; d < Dim; ++d) {
            const int64_t cur = trace_q14_[t_off + d];
            const int64_t prod = static_cast<int64_t>(action_loading_q14_[a_off + d]) * lr;
            const int64_t delta = (prod + ((prod >> 63) & 16383LL)) >> 14;
            next_trace[d] = static_cast<int32_t>(std::clamp(cur + delta, -32768LL, 32768LL));
        }
        std::array<int32_t, Dim> proj_trace{};
        ProjectToUnitBallQ14(next_trace, proj_trace);
        for (size_t d = 0u; d < Dim; ++d) {
            trace_q14_[t_off + d] = static_cast<int16_t>(proj_trace[d]);
        }

        const size_t r_base = slot * RecentRingSize;
        const uint8_t cur = recent_cursor_[slot];
        recent_slots_[r_base + cur] = static_cast<uint32_t>(action_slot);
        recent_steps_[r_base + cur] = current_step;
        recent_cursor_[slot] = static_cast<uint8_t>((cur + 1u) % RecentRingSize);
        slot_last_step_[slot] = current_step;
    }

    bool ObserveIdentityAndApplyPlasticity(
        uint32_t entity_id,
        uint32_t new_signature,
        const std::array<int32_t, Dim>& new_anchor_q14,
        int32_t current_step,
        int32_t retain_pct = 40) noexcept {
        if (entity_id == 0u || new_signature == 0u) return false;
        const size_t slot = entity_to_slot_.Find(entity_id);
        if (slot == FlatU32SlotMap::kNpos) return false;
        const uint32_t prev = slot_identity_sig_[slot];
        if (prev == 0u) {
            slot_identity_sig_[slot] = new_signature;
            return false;
        }
        if (prev == new_signature) return false;

        std::array<int32_t, Dim> unit_anchor{};
        uint64_t anchor_sq = 0ULL;
        for (size_t d = 0u; d < Dim; ++d) {
            const int64_t v = static_cast<int64_t>(new_anchor_q14[d]);
            anchor_sq += static_cast<uint64_t>(v * v);
        }
        if (anchor_sq > 0ULL) {
            NormalizeToUnitQ14(new_anchor_q14, unit_anchor);
        }

        const int64_t r_pct = std::clamp(retain_pct, 0, 100);
        const int64_t n_pct = 100LL - r_pct;
        const size_t off = slot * Dim;
        std::array<int32_t, Dim> blended{};
        for (size_t d = 0u; d < Dim; ++d) {
            const int64_t shifted = (static_cast<int64_t>(trace_q14_[off + d]) * r_pct
                                   + static_cast<int64_t>(unit_anchor[d]) * n_pct) / 100LL;
            blended[d] = static_cast<int32_t>(std::clamp(shifted, static_cast<int64_t>(-kOneQ14), static_cast<int64_t>(kOneQ14)));
        }
        std::array<int32_t, Dim> proj{};
        ProjectToUnitBallQ14(blended, proj);
        for (size_t d = 0u; d < Dim; ++d) {
            trace_q14_[off + d] = static_cast<int16_t>(proj[d]);
        }
        slot_identity_sig_[slot] = new_signature;
        slot_last_step_[slot] = current_step;
        return true;
    }

    void DecayStep(int32_t current_step = 0, int32_t idle_evict_steps = -1) noexcept {
        for (size_t i = slot_entity_id_.size(); i-- > 0u;) {
            const size_t off = i * Dim;
            uint32_t nz_or = 0u;
            for (size_t d = 0u; d < Dim; ++d) {
                const int16_t decayed = static_cast<int16_t>(
                    bits::ScaleTowardZeroQ16(trace_q14_[off + d], kTraceDecayQ16));
                trace_q14_[off + d] = decayed;
                nz_or |= static_cast<uint32_t>(static_cast<uint16_t>(decayed));
            }
            if (idle_evict_steps >= 0 && nz_or == 0u &&
                (static_cast<int64_t>(current_step) - static_cast<int64_t>(slot_last_step_[i])) > idle_evict_steps) {
                bool recent_active = false;
                const size_t r_base = i * RecentRingSize;
                for (size_t k = 0u; k < RecentRingSize; ++k) {
                    if (recent_slots_[r_base + k] == 0xFFFFFFFFu) continue;
                    const int64_t age = static_cast<int64_t>(current_step) - static_cast<int64_t>(recent_steps_[r_base + k]);
                    if (age >= 0 && age < static_cast<int64_t>(kSatiationDecayQ16.size())) {
                        recent_active = true;
                        break;
                    }
                }
                if (!recent_active) {
                    RemoveSlotSwapBack(i);
                }
            }
        }
    }

    [[nodiscard]] static int32_t ComputeMillerMadowMutualInfoBitsQ16(
        size_t num_entities,
        size_t num_actions,
        std::span<const uint32_t> counts) noexcept {
        if (num_entities == 0u || num_actions == 0u) return 0;
        if (num_entities > counts.size() / num_actions) return 0;

        constexpr size_t kStackCols = 256u;
        std::array<uint64_t, kStackCols> stack_col_sum{};

        uint64_t total = 0u;
        size_t non_zero_cells = 0u;
        size_t active_rows = 0u;

        for (size_t i = 0u; i < num_entities; ++i) {
            const size_t row_off = i * num_actions;
            uint64_t rsum = 0u;
            for (size_t a = 0u; a < num_actions; ++a) {
                const uint32_t c = counts[row_off + a];
                if (c > 0u) {
                    rsum += c;
                    if (num_actions <= kStackCols) stack_col_sum[a] += c;
                    ++non_zero_cells;
                }
            }
            if (rsum > 0u) {
                total += rsum;
                ++active_rows;
            }
        }
        if (total == 0u) return 0;

        const uint64_t log2_total = static_cast<uint64_t>(q16::Log2U64(total));
        uint64_t h_a_q16 = 0u;
        uint64_t h_a_rem = 0u;
        size_t active_cols = 0u;

        auto add_entropy_term = [&](uint64_t c, uint64_t diff_log2_q16, uint64_t denom, uint64_t& acc_q, uint64_t& acc_r) noexcept {
            uint64_t lo = 0u;
            uint64_t hi = 0u;
            bits::MulU64Full(c, diff_log2_q16, lo, hi);
            const uint64_t lo2 = lo + acc_r;
            if (lo2 < lo) ++hi;
            lo = lo2;
            uint64_t q = 0u;
            if (hi == 0u) {
                q = lo / denom;
                acc_r = lo % denom;
            } else {
                q = bits::Div128By64Exact(hi, lo, denom);
                uint64_t qd_lo = 0u;
                uint64_t qd_hi = 0u;
                bits::MulU64Full(q, denom, qd_lo, qd_hi);
                acc_r = lo - qd_lo;
            }
            acc_q += q;
        };

        if (num_actions <= kStackCols) {
            for (size_t a = 0u; a < num_actions; ++a) {
                const uint64_t c = stack_col_sum[a];
                if (c == 0u) continue;
                ++active_cols;
                const uint64_t log2_c = static_cast<uint64_t>(q16::Log2U64(c));
                if (log2_total > log2_c) {
                    add_entropy_term(c, log2_total - log2_c, total, h_a_q16, h_a_rem);
                }
            }
        } else {
            for (size_t a = 0u; a < num_actions; ++a) {
                uint64_t c = 0u;
                for (size_t i = 0u; i < num_entities; ++i) c += counts[i * num_actions + a];
                if (c == 0u) continue;
                ++active_cols;
                const uint64_t log2_c = static_cast<uint64_t>(q16::Log2U64(c));
                if (log2_total > log2_c) {
                    add_entropy_term(c, log2_total - log2_c, total, h_a_q16, h_a_rem);
                }
            }
        }

        uint64_t h_cond_q16 = 0u;
        uint64_t h_cond_rem = 0u;
        for (size_t i = 0u; i < num_entities; ++i) {
            const size_t row_off = i * num_actions;
            uint64_t rsum = 0u;
            for (size_t a = 0u; a < num_actions; ++a) rsum += counts[row_off + a];
            if (rsum == 0u) continue;
            const uint64_t log2_r = static_cast<uint64_t>(q16::Log2U64(rsum));
            for (size_t a = 0u; a < num_actions; ++a) {
                const uint32_t c = counts[row_off + a];
                if (c == 0u) continue;
                const uint64_t log2_c = static_cast<uint64_t>(q16::Log2U64(c));
                if (log2_r > log2_c) {
                    add_entropy_term(static_cast<uint64_t>(c), log2_r - log2_c, total, h_cond_q16, h_cond_rem);
                }
            }
        }

        const int64_t dof = static_cast<int64_t>(non_zero_cells)
                          - static_cast<int64_t>(active_rows)
                          - static_cast<int64_t>(active_cols) + 1LL;
        uint64_t bias_q16 = 0u;
        if (dof > 0) {
            const uint64_t two_n = (total <= ((std::numeric_limits<uint64_t>::max)() >> 1u))
                ? (total << 1u)
                : (std::numeric_limits<uint64_t>::max)();
            bias_q16 = bits::MulDivU64Sat(static_cast<uint64_t>(dof), static_cast<uint64_t>(q16::kInvLn2), two_n);
        }

        const int64_t mi = static_cast<int64_t>(h_a_q16) - static_cast<int64_t>(h_cond_q16) - static_cast<int64_t>(bias_q16);
        return static_cast<int32_t>(std::clamp(mi, 0LL, static_cast<int64_t>((std::numeric_limits<int32_t>::max)())));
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

    size_t GetOrCreateSlot(uint32_t entity_id, int32_t step) {
        const size_t existing = entity_to_slot_.Find(entity_id);
        if (existing != FlatU32SlotMap::kNpos) return existing;
        const size_t slot = slot_entity_id_.size();
        entity_to_slot_.Insert(entity_id, static_cast<uint32_t>(slot));
        slot_entity_id_.push_back(entity_id);
        slot_last_step_.push_back(step);
        slot_identity_sig_.push_back(0u);
        trace_q14_.resize((slot + 1u) * Dim, 0);
        recent_slots_.resize((slot + 1u) * RecentRingSize, 0xFFFFFFFFu);
        recent_steps_.resize((slot + 1u) * RecentRingSize, -10000);
        recent_cursor_.push_back(0u);
        return slot;
    }

    void RemoveSlotSwapBack(size_t slot) noexcept {
        const size_t last = slot_entity_id_.size() - 1u;
        entity_to_slot_.Erase(slot_entity_id_[slot]);
        if (slot != last) {
            const uint32_t moved_id = slot_entity_id_[last];
            slot_entity_id_[slot] = moved_id;
            slot_last_step_[slot] = slot_last_step_[last];
            slot_identity_sig_[slot] = slot_identity_sig_[last];
            recent_cursor_[slot] = recent_cursor_[last];
            entity_to_slot_.Update(moved_id, static_cast<uint32_t>(slot));

            const size_t dst_t = slot * Dim;
            const size_t src_t = last * Dim;
            for (size_t d = 0u; d < Dim; ++d) {
                trace_q14_[dst_t + d] = trace_q14_[src_t + d];
            }
            const size_t dst_r = slot * RecentRingSize;
            const size_t src_r = last * RecentRingSize;
            for (size_t k = 0u; k < RecentRingSize; ++k) {
                recent_slots_[dst_r + k] = recent_slots_[src_r + k];
                recent_steps_[dst_r + k] = recent_steps_[src_r + k];
            }
        }
        slot_entity_id_.pop_back();
        slot_last_step_.pop_back();
        slot_identity_sig_.pop_back();
        recent_cursor_.pop_back();
        trace_q14_.resize(slot_entity_id_.size() * Dim);
        recent_slots_.resize(slot_entity_id_.size() * RecentRingSize);
        recent_steps_.resize(slot_entity_id_.size() * RecentRingSize);
    }

    std::vector<int16_t> action_loading_q14_;
    FlatU32SlotMap entity_to_slot_;
    std::vector<uint32_t> slot_entity_id_;
    std::vector<int32_t> slot_last_step_;
    std::vector<uint32_t> slot_identity_sig_;
    std::vector<int16_t> trace_q14_;
    std::vector<uint32_t> recent_slots_;
    std::vector<int32_t> recent_steps_;
    std::vector<uint8_t> recent_cursor_;
};

}
