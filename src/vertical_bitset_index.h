#pragma once

#include "algo_bit_ops.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace algo_core {

class VerticalBitsetIndex {
public:
    static constexpr uint32_t kWordsPerBlock = 64u; // 64 * 64 = 4096 rules per super-block

    void Clear() noexcept {
        num_rules_       = 0u;
        num_rule_words_  = 0u;
        num_superblocks_ = 0u;
        finalized_       = false;
        raw_reqs_.clear();
        valid_word_mask_.clear();
        valid_sb_mask_.clear();
        attrs_.clear();
        attr_bits_.clear();
        attr_summary_.clear();
    }

    // Registers a new rule requiring all attributes in [req_attrs, req_attrs + count).
    // Returns the assigned 0-based rule ID. Call Finalize() after adding all rules.
    uint32_t AddRule(const uint32_t* req_attrs, size_t count) {
        finalized_ = false;
        const uint32_t rule_id = num_rules_++;
        std::vector<uint32_t> reqs;
        if (count > 0u && req_attrs) {
            reqs.assign(req_attrs, req_attrs + count);
            std::sort(reqs.begin(), reqs.end());
            reqs.erase(std::unique(reqs.begin(), reqs.end()), reqs.end());
        }
        raw_reqs_.push_back(std::move(reqs));
        return rule_id;
    }

    uint32_t AddRule(const std::vector<uint32_t>& req_attrs) {
        return AddRule(req_attrs.empty() ? nullptr : req_attrs.data(), req_attrs.size());
    }

    void BuildFromRules(const std::vector<std::vector<uint32_t>>& rule_reqs) {
        Clear();
        raw_reqs_.reserve(rule_reqs.size());
        for (const auto& r : rule_reqs) {
            (void)AddRule(r);
        }
        Finalize();
    }

    // Transposes accumulated rules into vertical bit-slices V[a] + 2-level summary masks,
    // ordered by descending rule-elimination count (deterministic tie-break by attr_id).
    void Finalize() {
        attrs_.clear();
        attr_bits_.clear();
        attr_summary_.clear();
        valid_word_mask_.clear();
        valid_sb_mask_.clear();

        if (num_rules_ == 0u) {
            num_rule_words_  = 0u;
            num_superblocks_ = 0u;
            finalized_       = true;
            return;
        }

        num_rule_words_  = (num_rules_ + 63u) / 64u;
        num_superblocks_ = (num_rule_words_ + kWordsPerBlock - 1u) / kWordsPerBlock;

        valid_word_mask_.assign(num_rule_words_, ~0ULL);
        const uint32_t rem_bits = num_rules_ & 63u;
        if (rem_bits != 0u) {
            valid_word_mask_[num_rule_words_ - 1u] = (1ULL << rem_bits) - 1ULL;
        }
        valid_sb_mask_.assign(num_superblocks_, 0ULL);
        for (uint32_t w = 0u; w < num_rule_words_; ++w) {
            if (valid_word_mask_[w] != 0ULL) {
                valid_sb_mask_[w >> 6] |= (1ULL << (w & 63u));
            }
        }

        struct Pair {
            uint32_t attr_id;
            uint32_t rule_id;
        };
        size_t total_pairs = 0u;
        for (const auto& r : raw_reqs_) total_pairs += r.size();

        std::vector<Pair> pairs;
        pairs.reserve(total_pairs);
        for (uint32_t r = 0u; r < num_rules_; ++r) {
            for (uint32_t a : raw_reqs_[r]) {
                pairs.push_back(Pair{a, r});
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const Pair& x, const Pair& y) {
            if (x.attr_id != y.attr_id) return x.attr_id < y.attr_id;
            return x.rule_id < y.rule_id;
        });

        struct AttrSpan {
            uint32_t attr_id;
            uint32_t rule_count;
            size_t   begin;
            size_t   end;
        };
        std::vector<AttrSpan> spans;
        for (size_t i = 0u; i < pairs.size(); ) {
            const uint32_t aid = pairs[i].attr_id;
            size_t j = i + 1u;
            while (j < pairs.size() && pairs[j].attr_id == aid) ++j;
            spans.push_back(AttrSpan{aid, static_cast<uint32_t>(j - i), i, j});
            i = j;
        }

        std::sort(spans.begin(), spans.end(), [](const AttrSpan& x, const AttrSpan& y) {
            if (x.rule_count != y.rule_count) return x.rule_count > y.rule_count;
            return x.attr_id < y.attr_id;
        });

        const size_t num_active = spans.size();
        attrs_.resize(num_active);
        attr_bits_.assign(num_active * static_cast<size_t>(num_rule_words_), 0ULL);
        attr_summary_.assign(num_active * static_cast<size_t>(num_superblocks_), 0ULL);

        for (size_t idx = 0u; idx < num_active; ++idx) {
            const AttrSpan& sp = spans[idx];
            attrs_[idx] = ActiveAttr{sp.attr_id, sp.rule_count};
            uint64_t* const bits = attr_bits_.data() + idx * static_cast<size_t>(num_rule_words_);
            uint64_t* const summ = attr_summary_.data() + idx * static_cast<size_t>(num_superblocks_);
            for (size_t p = sp.begin; p < sp.end; ++p) {
                const uint32_t r = pairs[p].rule_id;
                const uint32_t w = r >> 6;
                bits[w] |= (1ULL << (r & 63u));
                summ[w >> 6] |= (1ULL << (w & 63u));
            }
        }

        finalized_ = true;
    }

    // Evaluates ~OR_{a not in S} V[a]; attributes >= num_attr_words*64 are treated as absent.
    void QuerySatisfied(const uint64_t* entity_bits,
                        size_t num_attr_words,
                        std::vector<uint32_t>& out_rule_ids) const {
        QuerySatisfiedPred(
            [entity_bits, num_attr_words](uint32_t attr_id) noexcept -> bool {
                const size_t w = static_cast<size_t>(attr_id >> 6);
                if (w >= num_attr_words || !entity_bits) return false;
                return (entity_bits[w] & (1ULL << (attr_id & 63u))) != 0ULL;
            },
            out_rule_ids);
    }

    void QuerySatisfied(const std::vector<uint64_t>& entity_bits,
                        std::vector<uint32_t>& out_rule_ids) const {
        QuerySatisfied(entity_bits.empty() ? nullptr : entity_bits.data(),
                       entity_bits.size(),
                       out_rule_ids);
    }

    // Generic predicate query: has_attr(uint32_t attr_id) -> bool.
    template <typename HasAttrFn>
    void QuerySatisfiedPred(HasAttrFn&& has_attr, std::vector<uint32_t>& out_rule_ids) const {
        out_rule_ids.clear();
        if (!finalized_ || num_rules_ == 0u) return;

        const size_t num_active = attrs_.size();
        const uint32_t rw       = num_rule_words_;
        const uint32_t nsb      = num_superblocks_;

        for (uint32_t sb = 0u; sb < nsb; ++sb) {
            const uint32_t word_base = sb * kWordsPerBlock;
            const uint32_t word_cnt  = ((word_base + kWordsPerBlock) <= rw)
                                           ? kWordsPerBlock
                                           : (rw - word_base);

            uint64_t block_alive[kWordsPerBlock];
            for (uint32_t j = 0u; j < word_cnt; ++j) {
                block_alive[j] = valid_word_mask_[word_base + j];
            }
            uint64_t sb_mask = valid_sb_mask_[sb];

            for (size_t idx = 0u; idx < num_active && sb_mask != 0ULL; ++idx) {
                const uint32_t aid = attrs_[idx].attr_id;
                if (has_attr(aid)) continue;

                const uint64_t summ = attr_summary_[idx * static_cast<size_t>(nsb) + static_cast<size_t>(sb)];
                uint64_t touch = summ & sb_mask;
                if (touch == 0ULL) continue; // 2-level summary skips entire 4096-rule block in O(1)

                const uint64_t* const v_block =
                    attr_bits_.data() + idx * static_cast<size_t>(rw) + static_cast<size_t>(word_base);
                while (touch != 0ULL) {
                    const uint32_t j = Ctz64(touch);
                    touch &= (touch - 1ULL);
                    const uint64_t rem = block_alive[j] & ~v_block[j];
                    block_alive[j] = rem;
                    if (rem == 0ULL) {
                        sb_mask &= ~(1ULL << j);
                    }
                }
            }

            while (sb_mask != 0ULL) {
                const uint32_t j = Ctz64(sb_mask);
                sb_mask &= (sb_mask - 1ULL);
                uint64_t m = block_alive[j];
                const uint32_t rule_base = (word_base + j) << 6;
                while (m != 0ULL) {
                    const uint32_t bit = Ctz64(m);
                    m &= (m - 1ULL);
                    out_rule_ids.push_back(rule_base | bit);
                }
            }
        }
    }

    [[nodiscard]] uint32_t RuleCount() const noexcept { return num_rules_; }
    [[nodiscard]] size_t ActiveAttributeCount() const noexcept { return attrs_.size(); }
    [[nodiscard]] bool IsFinalized() const noexcept { return finalized_; }

private:
    struct ActiveAttr {
        uint32_t attr_id    = 0u;
        uint32_t rule_count = 0u;
    };

    [[nodiscard]] static __forceinline uint32_t Ctz64(uint64_t x) noexcept {
        return ::eng::algo::bits::Ctz64(x);
    }

    uint32_t                           num_rules_       = 0u;
    uint32_t                           num_rule_words_  = 0u;
    uint32_t                           num_superblocks_ = 0u;
    bool                               finalized_       = false;
    std::vector<std::vector<uint32_t>> raw_reqs_;
    std::vector<uint64_t>              valid_word_mask_;
    std::vector<uint64_t>              valid_sb_mask_;
    std::vector<ActiveAttr>            attrs_;
    std::vector<uint64_t>              attr_bits_;
    std::vector<uint64_t>              attr_summary_;
};

template <size_t MaxAtoms = 64u, size_t MaxCores = 64u>
class SpernerAntichainPruner {
public:
    static_assert(MaxAtoms >= 1u && MaxAtoms <= 512u, "MaxAtoms must be in [1, 512]");
    static_assert(MaxCores >= 1u && MaxCores <= 256u, "MaxCores must be in [1, 256]");

    static constexpr size_t kMaxAtoms = MaxAtoms;
    static constexpr size_t kMaxCores = MaxCores;
    static constexpr size_t kWords    = (MaxAtoms + 63u) / 64u;

    struct Mask {
        uint64_t words[kWords]{};

        constexpr void ClearAll() noexcept {
            for (size_t w = 0u; w < kWords; ++w) words[w] = 0ULL;
        }

        constexpr void Set(uint32_t atom) noexcept {
            if (atom < MaxAtoms) {
                words[atom >> 6] |= (1ULL << (atom & 63u));
            }
        }

        constexpr void Reset(uint32_t atom) noexcept {
            if (atom < MaxAtoms) {
                words[atom >> 6] &= ~(1ULL << (atom & 63u));
            }
        }

        [[nodiscard]] constexpr bool Test(uint32_t atom) const noexcept {
            if (atom >= MaxAtoms) return false;
            return ((words[atom >> 6] >> (atom & 63u)) & 1ULL) != 0ULL;
        }

        [[nodiscard]] constexpr bool Empty() const noexcept {
            uint64_t acc = 0ULL;
            for (size_t w = 0u; w < kWords; ++w) acc |= words[w];
            return acc == 0ULL;
        }

        [[nodiscard]] constexpr uint32_t Popcount() const noexcept {
            uint32_t total = 0u;
            for (size_t w = 0u; w < kWords; ++w) {
                total += ::eng::algo::bits::Popcount64Swar(words[w]);
            }
            return total;
        }

        [[nodiscard]] constexpr bool IsSubsetOf(const Mask& superset) const noexcept {
            if constexpr (kWords == 1u) {
                return (words[0] & superset.words[0]) == words[0];
            } else {
                uint64_t diff = 0ULL;
                for (size_t w = 0u; w < kWords; ++w) {
                    diff |= (words[w] & ~superset.words[w]);
                }
                return diff == 0ULL;
            }
        }

        [[nodiscard]] constexpr bool Intersects(const Mask& other) const noexcept {
            if constexpr (kWords == 1u) {
                return (words[0] & other.words[0]) != 0ULL;
            } else {
                uint64_t acc = 0ULL;
                for (size_t w = 0u; w < kWords; ++w) {
                    acc |= (words[w] & other.words[w]);
                }
                return acc != 0ULL;
            }
        }

        [[nodiscard]] static constexpr Mask FromU64(uint64_t bits) noexcept {
            Mask m{};
            if constexpr (MaxAtoms < 64u) {
                m.words[0] = bits & ((1ULL << MaxAtoms) - 1ULL);
            } else {
                m.words[0] = bits;
            }
            return m;
        }

        [[nodiscard]] static constexpr Mask FromAtom(uint32_t atom) noexcept {
            Mask m{};
            m.Set(atom);
            return m;
        }

        [[nodiscard]] constexpr bool operator==(const Mask& other) const noexcept {
            for (size_t w = 0u; w < kWords; ++w) {
                if (words[w] != other.words[w]) return false;
            }
            return true;
        }

        [[nodiscard]] constexpr bool operator!=(const Mask& other) const noexcept {
            return !(*this == other);
        }
    };
    static_assert(alignof(Mask) <= 8u);

    void Reset() noexcept {
        single_failed_.ClearAll();
        multi_count_ = 0u;
    }

    bool RecordFailedAtom(uint32_t atom) noexcept {
        if (atom >= MaxAtoms) return false;
        const size_t w = static_cast<size_t>(atom >> 6);
        const uint64_t bit = 1ULL << (atom & 63u);
        if ((single_failed_.words[w] & bit) != 0ULL) return false;
        single_failed_.words[w] |= bit;

        size_t dst = 0u;
        for (size_t i = 0u; i < multi_count_; ++i) {
            if ((cores_[i].words[w] & bit) == 0ULL) {
                if (dst != i) cores_[dst] = cores_[i];
                ++dst;
            }
        }
        multi_count_ = dst;
        return true;
    }

    bool AddFailingCore(const Mask& raw_core) noexcept {
        Mask core = Sanitize(raw_core);
        const uint32_t pc = core.Popcount();
        if (pc == 0u) return false;
        if (pc == 1u) {
            for (size_t w = 0u; w < kWords; ++w) {
                if (core.words[w] != 0ULL) {
                    const uint32_t bit = ::eng::algo::bits::Ctz64(core.words[w]);
                    return RecordFailedAtom(static_cast<uint32_t>(w << 6) | bit);
                }
            }
            return false;
        }

        if (core.Intersects(single_failed_)) return false;
        for (size_t i = 0u; i < multi_count_; ++i) {
            if (cores_[i].IsSubsetOf(core)) return false;
        }

        size_t dst = 0u;
        for (size_t i = 0u; i < multi_count_; ++i) {
            if (!core.IsSubsetOf(cores_[i])) {
                if (dst != i) cores_[dst] = cores_[i];
                ++dst;
            }
        }
        multi_count_ = dst;

        if (multi_count_ < MaxCores) {
            cores_[multi_count_++] = core;
            return true;
        }

        size_t worst_idx = 0u;
        uint32_t worst_pc = cores_[0].Popcount();
        for (size_t i = 1u; i < multi_count_; ++i) {
            const uint32_t ipc = cores_[i].Popcount();
            if (ipc >= worst_pc) {
                worst_pc = ipc;
                worst_idx = i;
            }
        }
        if (pc < worst_pc) {
            cores_[worst_idx] = core;
            return true;
        }
        return false;
    }

    bool AddFailingCore(uint64_t core_bits) noexcept requires (kWords == 1u) {
        return AddFailingCore(Mask::FromU64(core_bits));
    }

    [[nodiscard]] __forceinline bool IsPruned(const Mask& rule_mask) const noexcept {
        if (rule_mask.Intersects(single_failed_)) return true;
        for (size_t i = 0u; i < multi_count_; ++i) {
            if (cores_[i].IsSubsetOf(rule_mask)) return true;
        }
        return false;
    }

    [[nodiscard]] __forceinline bool IsPruned(uint64_t rule_mask) const noexcept requires (kWords == 1u) {
        if ((rule_mask & single_failed_.words[0]) != 0ULL) return true;
        for (size_t i = 0u; i < multi_count_; ++i) {
            const uint64_t c = cores_[i].words[0];
            if ((c & rule_mask) == c) return true;
        }
        return false;
    }

    [[nodiscard]] bool VerifyAntichainInvariant() const noexcept {
        for (size_t i = 0u; i < multi_count_; ++i) {
            if (cores_[i].Popcount() < 2u) return false;
            if (cores_[i].Intersects(single_failed_)) return false;
            for (size_t j = i + 1u; j < multi_count_; ++j) {
                if (cores_[i].IsSubsetOf(cores_[j]) || cores_[j].IsSubsetOf(cores_[i])) {
                    return false;
                }
            }
        }
        return true;
    }

    [[nodiscard]] const Mask& SingleFailedMask() const noexcept { return single_failed_; }
    [[nodiscard]] size_t MultiCoreCount() const noexcept { return multi_count_; }
    [[nodiscard]] const Mask& MultiCore(size_t i) const noexcept { return cores_[i]; }
    [[nodiscard]] size_t AntichainSize() const noexcept {
        return static_cast<size_t>(single_failed_.Popcount()) + multi_count_;
    }

private:
    [[nodiscard]] static constexpr Mask Sanitize(Mask m) noexcept {
        constexpr size_t rem = MaxAtoms & 63u;
        if constexpr (rem != 0u) {
            m.words[kWords - 1u] &= ((1ULL << rem) - 1ULL);
        }
        return m;
    }

    Mask   single_failed_{};
    size_t multi_count_ = 0u;
    Mask   cores_[MaxCores]{};
};

class PrefixFactoredRuleTrie {
public:
    static constexpr uint32_t kRootRank = 0xFFFFFFFFu;

    struct TrieNode {
        uint32_t atom_id     = 0u;
        uint32_t atom_rank   = kRootRank;
        uint32_t child_begin = 0u;
        uint32_t child_end   = 0u;
        uint32_t rule_begin  = 0u;
        uint32_t rule_end    = 0u;
    };

    struct EvalFrame {
        uint32_t next_child;
        uint32_t child_end;
    };

    struct EvalScratch {
        std::vector<uint64_t>  known_words;
        std::vector<uint64_t>  pass_words;
        std::vector<EvalFrame> stack;

        void Reserve(size_t max_atoms, size_t max_depth) {
            const size_t nw = (max_atoms + 63u) / 64u;
            known_words.reserve(nw);
            pass_words.reserve(nw);
            stack.reserve(max_depth + 1u);
        }
    };

    void Clear() noexcept {
        num_rules_ = 0u;
        max_depth_ = 0u;
        finalized_ = false;
        raw_reqs_.clear();
        raw_costs_.clear();
        active_atoms_.clear();
        nodes_.clear();
        rule_ids_.clear();
    }

    void SetAtomCost(uint32_t atom_id, uint32_t cost) {
        finalized_ = false;
        raw_costs_.push_back(CostEntry{atom_id, (cost == 0u) ? 1u : cost});
    }

    uint32_t AddRule(const uint32_t* req_atoms, size_t count) {
        finalized_ = false;
        const uint32_t rule_id = num_rules_++;
        std::vector<uint32_t> reqs;
        if (count > 0u && req_atoms) {
            reqs.assign(req_atoms, req_atoms + count);
            std::sort(reqs.begin(), reqs.end());
            reqs.erase(std::unique(reqs.begin(), reqs.end()), reqs.end());
        }
        raw_reqs_.push_back(std::move(reqs));
        return rule_id;
    }

    uint32_t AddRule(const std::vector<uint32_t>& req_atoms) {
        return AddRule(req_atoms.empty() ? nullptr : req_atoms.data(), req_atoms.size());
    }

    uint32_t AddRuleMask(uint64_t atom_mask) {
        uint32_t tmp[64];
        size_t cnt = 0u;
        while (atom_mask != 0ULL) {
            const uint32_t bit = ::eng::algo::bits::Ctz64(atom_mask);
            atom_mask &= (atom_mask - 1ULL);
            tmp[cnt++] = bit;
        }
        return AddRule(tmp, cnt);
    }

    uint32_t AddRuleMask(const uint64_t* words, size_t num_words) {
        std::vector<uint32_t> reqs;
        if (words && num_words > 0u) {
            for (size_t w = 0u; w < num_words; ++w) {
                uint64_t m = words[w];
                const uint32_t base = static_cast<uint32_t>(w << 6);
                while (m != 0ULL) {
                    const uint32_t bit = ::eng::algo::bits::Ctz64(m);
                    m &= (m - 1ULL);
                    reqs.push_back(base | bit);
                }
            }
        }
        return AddRule(reqs);
    }

    void Finalize() {
        active_atoms_.clear();
        nodes_.clear();
        rule_ids_.clear();
        max_depth_ = 0u;

        if (num_rules_ == 0u) {
            finalized_ = true;
            return;
        }

        size_t total_atoms = 0u;
        for (const auto& r : raw_reqs_) total_atoms += r.size();

        std::vector<uint32_t> all_ids;
        all_ids.reserve(total_atoms);
        for (const auto& r : raw_reqs_) {
            for (uint32_t a : r) all_ids.push_back(a);
        }
        std::sort(all_ids.begin(), all_ids.end());

        std::vector<CostEntry> sorted_costs = raw_costs_;
        std::stable_sort(sorted_costs.begin(), sorted_costs.end(),
                         [](const CostEntry& a, const CostEntry& b) noexcept {
                             return a.atom_id < b.atom_id;
                         });
        std::vector<CostEntry> unique_costs;
        unique_costs.reserve(sorted_costs.size());
        for (size_t i = 0u; i < sorted_costs.size(); ) {
            size_t j = i + 1u;
            while (j < sorted_costs.size() && sorted_costs[j].atom_id == sorted_costs[i].atom_id) ++j;
            unique_costs.push_back(sorted_costs[j - 1u]);
            i = j;
        }

        size_t cost_cursor = 0u;
        for (size_t i = 0u; i < all_ids.size(); ) {
            const uint32_t aid = all_ids[i];
            size_t j = i + 1u;
            while (j < all_ids.size() && all_ids[j] == aid) ++j;
            const uint32_t freq = static_cast<uint32_t>(j - i);

            while (cost_cursor < unique_costs.size() && unique_costs[cost_cursor].atom_id < aid) {
                ++cost_cursor;
            }
            uint32_t cost = 1u;
            if (cost_cursor < unique_costs.size() && unique_costs[cost_cursor].atom_id == aid) {
                cost = unique_costs[cost_cursor].cost;
            }
            const uint64_t score = static_cast<uint64_t>(freq) * static_cast<uint64_t>(cost);
            active_atoms_.push_back(AtomInfo{aid, freq, cost, score});
            i = j;
        }

        std::sort(active_atoms_.begin(), active_atoms_.end(),
                  [](const AtomInfo& x, const AtomInfo& y) noexcept {
                      if (x.score != y.score) return x.score > y.score;
                      return x.atom_id < y.atom_id;
                  });

        struct IdRank {
            uint32_t atom_id;
            uint32_t rank;
        };
        std::vector<IdRank> id_to_rank(active_atoms_.size());
        for (size_t r = 0u; r < active_atoms_.size(); ++r) {
            id_to_rank[r] = IdRank{active_atoms_[r].atom_id, static_cast<uint32_t>(r)};
        }
        std::sort(id_to_rank.begin(), id_to_rank.end(),
                  [](const IdRank& x, const IdRank& y) noexcept {
                      return x.atom_id < y.atom_id;
                  });

        auto lookup_rank = [&](uint32_t aid) noexcept -> uint32_t {
            size_t lo = 0u;
            size_t hi = id_to_rank.size();
            while (lo < hi) {
                const size_t mid = lo + ((hi - lo) >> 1u);
                if (id_to_rank[mid].atom_id < aid) lo = mid + 1u;
                else hi = mid;
            }
            return id_to_rank[lo].rank;
        };

        struct RankedRule {
            uint32_t              rule_id;
            std::vector<uint32_t> ranks;
        };
        std::vector<RankedRule> ranked(num_rules_);
        for (uint32_t r = 0u; r < num_rules_; ++r) {
            ranked[r].rule_id = r;
            const auto& reqs = raw_reqs_[r];
            ranked[r].ranks.resize(reqs.size());
            for (size_t k = 0u; k < reqs.size(); ++k) {
                ranked[r].ranks[k] = lookup_rank(reqs[k]);
            }
            std::sort(ranked[r].ranks.begin(), ranked[r].ranks.end());
            if (ranked[r].ranks.size() > max_depth_) {
                max_depth_ = static_cast<uint32_t>(ranked[r].ranks.size());
            }
        }

        std::sort(ranked.begin(), ranked.end(), [](const RankedRule& a, const RankedRule& b) noexcept {
            if (a.ranks != b.ranks) return a.ranks < b.ranks;
            return a.rule_id < b.rule_id;
        });

        struct BuildNode {
            uint32_t              atom_id   = 0u;
            uint32_t              atom_rank = kRootRank;
            std::vector<uint32_t> children;
            std::vector<uint32_t> rules;
        };
        std::vector<BuildNode> bnodes;
        bnodes.reserve(total_atoms + 1u);
        bnodes.push_back(BuildNode{});

        for (const auto& rr : ranked) {
            uint32_t cur = 0u;
            for (uint32_t rank : rr.ranks) {
                auto& ch = bnodes[cur].children;
                if (!ch.empty() && bnodes[ch.back()].atom_rank == rank) {
                    cur = ch.back();
                } else {
                    const uint32_t next_id = static_cast<uint32_t>(bnodes.size());
                    bnodes.push_back(BuildNode{active_atoms_[rank].atom_id, rank, {}, {}});
                    bnodes[cur].children.push_back(next_id);
                    cur = next_id;
                }
            }
            bnodes[cur].rules.push_back(rr.rule_id);
        }

        const size_t num_nodes = bnodes.size();
        nodes_.resize(num_nodes);
        rule_ids_.reserve(num_rules_);

        std::vector<uint32_t> bfs_old;
        bfs_old.reserve(num_nodes);
        bfs_old.push_back(0u);

        for (size_t fi = 0u; fi < num_nodes; ++fi) {
            const BuildNode& bn = bnodes[bfs_old[fi]];
            TrieNode& tn = nodes_[fi];
            tn.atom_id   = bn.atom_id;
            tn.atom_rank = bn.atom_rank;
            tn.rule_begin = static_cast<uint32_t>(rule_ids_.size());
            for (uint32_t rid : bn.rules) rule_ids_.push_back(rid);
            tn.rule_end   = static_cast<uint32_t>(rule_ids_.size());
            tn.child_begin = static_cast<uint32_t>(bfs_old.size());
            for (uint32_t child_old : bn.children) bfs_old.push_back(child_old);
            tn.child_end   = static_cast<uint32_t>(bfs_old.size());
        }

        finalized_ = true;
    }

    template <typename EvalAtomFn, typename EmitRuleFn>
    void EvaluateEach(EvalAtomFn&& eval_atom, EmitRuleFn&& emit_rule) const {
        if (!finalized_ || nodes_.empty()) return;

        constexpr size_t kInlineWords = 4u;
        constexpr size_t kInlineDepth = 256u;
        const size_t num_words = (active_atoms_.size() + 63u) / 64u;
        if (num_words <= kInlineWords && max_depth_ <= kInlineDepth) {
            uint64_t known[kInlineWords]{};
            uint64_t pass[kInlineWords]{};
            EvalFrame stack[kInlineDepth + 1u];
            EvaluateCore(eval_atom, emit_rule, known, pass, stack);
        } else {
            EvalScratch scratch;
            EvaluateEachWithScratch(eval_atom, emit_rule, scratch);
        }
    }

    template <typename EvalAtomFn, typename EmitRuleFn>
    void EvaluateEachWithScratch(EvalAtomFn&& eval_atom,
                                 EmitRuleFn&& emit_rule,
                                 EvalScratch& scratch) const {
        if (!finalized_ || nodes_.empty()) return;
        const size_t num_words = (active_atoms_.size() + 63u) / 64u;
        scratch.known_words.assign(num_words > 0u ? num_words : 1u, 0ULL);
        scratch.pass_words.assign(num_words > 0u ? num_words : 1u, 0ULL);
        scratch.stack.resize(static_cast<size_t>(max_depth_) + 1u);
        EvaluateCore(eval_atom, emit_rule,
                     scratch.known_words.data(),
                     scratch.pass_words.data(),
                     scratch.stack.data());
    }

    template <typename EvalAtomFn>
    void EvaluatePred(EvalAtomFn&& eval_atom, std::vector<uint32_t>& out_rule_ids) const {
        out_rule_ids.clear();
        EvaluateEach(eval_atom, [&out_rule_ids](uint32_t rid) {
            out_rule_ids.push_back(rid);
        });
    }

    void Evaluate(const uint64_t* entity_bits,
                  size_t num_attr_words,
                  std::vector<uint32_t>& out_rule_ids) const {
        EvaluatePred(
            [entity_bits, num_attr_words](uint32_t atom_id) noexcept -> bool {
                const size_t w = static_cast<size_t>(atom_id >> 6);
                if (w >= num_attr_words || !entity_bits) return false;
                return (entity_bits[w] & (1ULL << (atom_id & 63u))) != 0ULL;
            },
            out_rule_ids);
    }

    void Evaluate(const std::vector<uint64_t>& entity_bits,
                  std::vector<uint32_t>& out_rule_ids) const {
        Evaluate(entity_bits.empty() ? nullptr : entity_bits.data(),
                 entity_bits.size(),
                 out_rule_ids);
    }

    [[nodiscard]] uint32_t RuleCount() const noexcept { return num_rules_; }
    [[nodiscard]] size_t NodeCount() const noexcept { return nodes_.size(); }
    [[nodiscard]] size_t ActiveAtomCount() const noexcept { return active_atoms_.size(); }
    [[nodiscard]] uint32_t MaxDepth() const noexcept { return max_depth_; }
    [[nodiscard]] bool IsFinalized() const noexcept { return finalized_; }
    [[nodiscard]] const TrieNode& Node(size_t i) const noexcept { return nodes_[i]; }
    [[nodiscard]] uint32_t ActiveAtomIdByRank(uint32_t rank) const noexcept {
        return active_atoms_[rank].atom_id;
    }
    [[nodiscard]] uint64_t ActiveAtomScoreByRank(uint32_t rank) const noexcept {
        return active_atoms_[rank].score;
    }

private:
    struct CostEntry {
        uint32_t atom_id;
        uint32_t cost;
    };

    struct AtomInfo {
        uint32_t atom_id;
        uint32_t freq;
        uint32_t cost;
        uint64_t score;
    };

    template <typename EvalAtomFn, typename EmitRuleFn>
    void EvaluateCore(EvalAtomFn&& eval_atom,
                      EmitRuleFn&& emit_rule,
                      uint64_t* known_words,
                      uint64_t* pass_words,
                      EvalFrame* stack) const {
        const TrieNode& root = nodes_[0];
        for (uint32_t ri = root.rule_begin; ri < root.rule_end; ++ri) {
            emit_rule(rule_ids_[ri]);
        }
        if (root.child_begin == root.child_end) return;

        size_t sp = 0u;
        stack[sp++] = EvalFrame{root.child_begin, root.child_end};

        while (sp > 0u) {
            EvalFrame& top = stack[sp - 1u];
            if (top.next_child == top.child_end) {
                --sp;
                continue;
            }
            const uint32_t ci = top.next_child++;
            const TrieNode& ch = nodes_[ci];

            const size_t w = static_cast<size_t>(ch.atom_rank >> 6);
            const uint64_t bit = 1ULL << (ch.atom_rank & 63u);
            bool passed = false;
            if ((known_words[w] & bit) != 0ULL) {
                passed = (pass_words[w] & bit) != 0ULL;
            } else {
                known_words[w] |= bit;
                passed = static_cast<bool>(eval_atom(ch.atom_id));
                if (passed) pass_words[w] |= bit;
            }
            if (!passed) continue;

            for (uint32_t ri = ch.rule_begin; ri < ch.rule_end; ++ri) {
                emit_rule(rule_ids_[ri]);
            }
            if (ch.child_begin < ch.child_end) {
                stack[sp++] = EvalFrame{ch.child_begin, ch.child_end};
            }
        }
    }

    uint32_t                           num_rules_ = 0u;
    uint32_t                           max_depth_ = 0u;
    bool                               finalized_ = false;
    std::vector<std::vector<uint32_t>> raw_reqs_;
    std::vector<CostEntry>             raw_costs_;
    std::vector<AtomInfo>              active_atoms_;
    std::vector<TrieNode>              nodes_;
    std::vector<uint32_t>              rule_ids_;
};

} // namespace algo_core

namespace eng::algo {
using ::algo_core::VerticalBitsetIndex;
template <size_t MaxAtoms = 64u, size_t MaxCores = 64u>
using SpernerAntichainPruner = ::algo_core::SpernerAntichainPruner<MaxAtoms, MaxCores>;
using ::algo_core::PrefixFactoredRuleTrie;
} // namespace eng::algo
