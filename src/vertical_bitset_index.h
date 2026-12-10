#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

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
#if defined(_MSC_VER) && defined(_M_X64)
        unsigned long idx = 0ul;
        _BitScanForward64(&idx, x);
        return static_cast<uint32_t>(idx);
#else
        return static_cast<uint32_t>(std::countr_zero(x));
#endif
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

} // namespace algo_core

namespace eng::algo {
using ::algo_core::VerticalBitsetIndex;
} // namespace eng::algo
