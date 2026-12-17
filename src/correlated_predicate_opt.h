#pragma once

#include "algo_bit_ops.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace algo_core {

namespace detail {

using ::eng::algo::bits::Popcount64Swar;

[[nodiscard]] inline uint32_t Ctz32Portable(uint32_t x) noexcept {
    if (x == 0u) return 32u;
#if defined(_MSC_VER)
    unsigned long idx = 0u;
    _BitScanForward(&idx, static_cast<unsigned long>(x));
    return static_cast<uint32_t>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctz(x));
#else
    uint32_t n = 0u;
    while ((x & 1u) == 0u) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

} // namespace detail

// Wait-free O(1) correlated predicate profiling ring (8-byte aligned, zero heap alloc).
// Bit i of masks[t] is 1 iff predicate i evaluated to TRUE (passed) on sample t.
struct CorrelatedProfileRing {
    static constexpr uint32_t kRingSize      = 128u;
    static constexpr uint32_t kRingMask      = kRingSize - 1u;
    static constexpr uint32_t kMaxPredicates = 64u;

    std::atomic<uint32_t> write_idx{0u};
    uint32_t              reserved_pad = 0u;
    std::atomic<uint64_t> masks[kRingSize]{};
    std::atomic<uint32_t> cost_ewma[kMaxPredicates]{};

    void Reset() noexcept {
        write_idx.store(0u, std::memory_order_relaxed);
        for (uint32_t i = 0u; i < kRingSize; ++i) {
            masks[i].store(0ULL, std::memory_order_relaxed);
        }
        for (uint32_t i = 0u; i < kMaxPredicates; ++i) {
            cost_ewma[i].store(0u, std::memory_order_relaxed);
        }
    }

    void RecordSampleWaitFree(uint64_t pass_mask) noexcept {
        const uint32_t slot = write_idx.fetch_add(1u, std::memory_order_relaxed) & kRingMask;
        masks[slot].store(pass_mask, std::memory_order_relaxed);
    }

    void RecordCostSample(uint32_t pred_idx, uint32_t cost_cycles) noexcept {
        if (pred_idx >= kMaxPredicates) return;
        const uint32_t clamped = (cost_cycles == 0u) ? 1u : cost_cycles;
        const uint32_t prev    = cost_ewma[pred_idx].load(std::memory_order_relaxed);
        const uint32_t next    = (prev == 0u) ? clamped : ((prev * 7u + clamped + 4u) >> 3);
        cost_ewma[pred_idx].store((next == 0u) ? 1u : next, std::memory_order_relaxed);
    }

    [[nodiscard]] uint32_t SampleCount() const noexcept {
        const uint32_t total = write_idx.load(std::memory_order_relaxed);
        return (total < kRingSize) ? total : kRingSize;
    }

    [[nodiscard]] uint32_t CostEwma(uint32_t pred_idx) const noexcept {
        if (pred_idx >= kMaxPredicates) return 1u;
        const uint32_t c = cost_ewma[pred_idx].load(std::memory_order_relaxed);
        return (c == 0u) ? 1u : c;
    }

    uint32_t SnapshotSamples(uint64_t* out_masks, uint32_t max_count) const noexcept {
        if (!out_masks || max_count == 0u) return 0u;
        const uint32_t total = write_idx.load(std::memory_order_relaxed);
        const uint32_t avail = (total < kRingSize) ? total : kRingSize;
        const uint32_t count = (avail < max_count) ? avail : max_count;
        const uint32_t start = (total >= count) ? (total - count) : 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            out_masks[i] = masks[(start + i) & kRingMask].load(std::memory_order_relaxed);
        }
        return count;
    }
};
static_assert(alignof(CorrelatedProfileRing) <= 8u);

// Exact conjunction ordering via SOS DP + Dirichlet-Smith mixture + Bellman DP (1 <= r <= 12).
// Bit i of pass_masks[t] == 1 means predicate i passed.
inline bool SolveExactConjunctionDP(uint32_t r,
                                    const uint64_t* pass_masks,
                                    uint32_t sample_count,
                                    const uint32_t* weights,
                                    uint32_t* out_order,
                                    uint32_t kappa               = 4u,
                                    uint64_t* out_opt_cost_scaled = nullptr) noexcept {
    static constexpr uint32_t kMaxR     = 12u;
    static constexpr uint32_t kMaxState = 1u << kMaxR;
    static constexpr uint64_t kQ24      = 1ULL << 24;

    if (r == 0u || r > kMaxR || !weights || !out_order) return false;
    if (sample_count > 0u && !pass_masks) return false;

    const uint32_t num_states = 1u << r;
    const uint32_t full_mask  = num_states - 1u;

    uint32_t surv[kMaxState];
    std::memset(surv, 0, static_cast<size_t>(num_states) * sizeof(uint32_t));

    for (uint32_t t = 0u; t < sample_count; ++t) {
        const uint32_t m = static_cast<uint32_t>(pass_masks[t]) & full_mask;
        ++surv[m];
    }

    // Superset Zeta Transform (SOS DP): surv[S] = sum_{M superset of S} freq[M].
    for (uint32_t i = 0u; i < r; ++i) {
        const uint32_t bit = 1u << i;
        for (uint32_t s = 0u; s < num_states; ++s) {
            if ((s & bit) == 0u) {
                surv[s] += surv[s | bit];
            }
        }
    }

    // kappa == 0 uses exact integer surv[S]; otherwise Q24 Dirichlet-Smith convex mixture.
    uint32_t p_scaled[kMaxState];
    if (kappa == 0u && sample_count > 0u) {
        for (uint32_t s = 0u; s < num_states; ++s) {
            p_scaled[s] = surv[s];
        }
    } else {
        uint64_t p_marg_q24[kMaxR];
        for (uint32_t i = 0u; i < r; ++i) {
            if (sample_count > 0u) {
                p_marg_q24[i] =
                    (static_cast<uint64_t>(surv[static_cast<size_t>(1u) << i]) * kQ24) /
                    static_cast<uint64_t>(sample_count);
            } else {
                p_marg_q24[i] = kQ24 >> 1; // Neutral 0.5 prior when zero samples observed.
            }
        }

        uint32_t ind_q24[kMaxState];
        ind_q24[0] = static_cast<uint32_t>(kQ24);
        for (uint32_t s = 1u; s < num_states; ++s) {
            const uint32_t lsb = s & (0u - s);
            const uint32_t j   = detail::Ctz32Portable(lsb);
            ind_q24[s]         = static_cast<uint32_t>((static_cast<uint64_t>(ind_q24[s ^ lsb]) * p_marg_q24[j]) >> 24);
        }

        const uint64_t denom = static_cast<uint64_t>(sample_count) + static_cast<uint64_t>(kappa == 0u ? 1u : kappa);
        const uint64_t eff_k = static_cast<uint64_t>(kappa == 0u ? 1u : kappa);
        for (uint32_t s = 0u; s < num_states; ++s) {
            const uint64_t num = static_cast<uint64_t>(surv[s]) * kQ24 + eff_k * static_cast<uint64_t>(ind_q24[s]);
            p_scaled[s]        = static_cast<uint32_t>(num / denom);
        }
    }

    uint64_t dp[kMaxState];
    uint8_t  choice[kMaxState];
    dp[full_mask]     = 0ULL;
    choice[full_mask] = 0u;

    for (uint32_t rev = 1u; rev <= full_mask; ++rev) {
        const uint32_t s    = full_mask - rev;
        const uint64_t ps   = static_cast<uint64_t>(p_scaled[s]);
        uint64_t       best = std::numeric_limits<uint64_t>::max();
        uint8_t        bi   = 0u;

        uint32_t avail = full_mask ^ s;
        while (avail != 0u) {
            const uint32_t lsb  = avail & (0u - avail);
            const uint32_t i    = detail::Ctz32Portable(lsb);
            avail              ^= lsb;
            const uint64_t wi   = (weights[i] == 0u) ? 1ULL : static_cast<uint64_t>(weights[i]);
            const uint64_t cand = ps * wi + dp[s | lsb];
            if (cand < best) {
                best = cand;
                bi   = static_cast<uint8_t>(i);
            }
        }
        dp[s]     = best;
        choice[s] = bi;
    }

    uint32_t cur = 0u;
    for (uint32_t step = 0u; step < r; ++step) {
        const uint32_t pick = static_cast<uint32_t>(choice[cur]);
        out_order[step]     = pick;
        cur                |= (1u << pick);
    }
    if (out_opt_cost_scaled) {
        *out_opt_cost_scaled = dp[0];
    }
    return true;
}

inline bool SolveExactConjunctionDP(uint32_t r,
                                    const CorrelatedProfileRing& ring,
                                    uint32_t* out_order,
                                    uint32_t kappa               = 4u,
                                    uint64_t* out_opt_cost_scaled = nullptr) noexcept {
    if (r == 0u || r > 12u || !out_order) return false;
    uint64_t samples[CorrelatedProfileRing::kRingSize];
    uint32_t weights[12];
    const uint32_t count = ring.SnapshotSamples(samples, CorrelatedProfileRing::kRingSize);
    for (uint32_t i = 0u; i < r; ++i) {
        weights[i] = ring.CostEwma(i);
    }
    return SolveExactConjunctionDP(r, samples, count, weights, out_order, kappa, out_opt_cost_scaled);
}

// Conditional greedy 4-approx for 1 <= r <= 64 (up to 128 samples) via bit-sliced fail_col.
inline bool SolveGreedyConjunction4Approx(uint32_t r,
                                          const uint64_t* pass_masks,
                                          uint32_t sample_count,
                                          const uint32_t* weights,
                                          uint32_t* out_order) noexcept {
    static constexpr uint32_t kMaxR       = 64u;
    static constexpr uint32_t kMaxSamples = 128u;

    if (r == 0u || r > kMaxR || !weights || !out_order) return false;
    if (sample_count > 0u && !pass_masks) return false;

    const uint32_t n_samp = (sample_count > kMaxSamples) ? kMaxSamples : sample_count;
    const uint64_t* const samp_ptr = (sample_count > kMaxSamples)
                                         ? (pass_masks + (sample_count - kMaxSamples))
                                         : pass_masks;

    // Transpose horizontal pass_masks[t] into vertical fail_col[i][2].
    // Bit t of fail_col[i] is 1 iff predicate i FAILED on sample t.
    uint64_t fail_col[kMaxR][2]{};
    uint32_t marg_fail[kMaxR]{};

    for (uint32_t t = 0u; t < n_samp; ++t) {
        const uint64_t fail_bits = ~samp_ptr[t];
        const uint32_t word      = t >> 6;
        const uint64_t bit_t     = 1ULL << (t & 63u);
        for (uint32_t i = 0u; i < r; ++i) {
            if ((fail_bits & (1ULL << i)) != 0ULL) {
                fail_col[i][word] |= bit_t;
                ++marg_fail[i];
            }
        }
    }

    uint64_t alive[2] = {0ULL, 0ULL};
    if (n_samp >= 64u) {
        alive[0] = ~0ULL;
        const uint32_t hi = n_samp - 64u;
        alive[1] = (hi == 64u) ? ~0ULL : ((1ULL << hi) - 1ULL);
    } else if (n_samp > 0u) {
        alive[0] = (1ULL << n_samp) - 1ULL;
    }

    uint8_t used[kMaxR]{};

    for (uint32_t step = 0u; step < r; ++step) {
        uint32_t best_i    = r;
        uint64_t best_gain = 0ULL;
        uint64_t best_w    = 1ULL;
        uint64_t best_mf   = 0ULL;

        const bool any_alive = (alive[0] != 0ULL || alive[1] != 0ULL);

        for (uint32_t i = 0u; i < r; ++i) {
            if (used[i] != 0u) continue;
            const uint64_t wi = (weights[i] == 0u) ? 1ULL : static_cast<uint64_t>(weights[i]);
            const uint64_t g  = any_alive
                                    ? static_cast<uint64_t>(detail::Popcount64Swar(alive[0] & fail_col[i][0]) +
                                                            detail::Popcount64Swar(alive[1] & fail_col[i][1]))
                                    : 0ULL;
            const uint64_t mf = static_cast<uint64_t>(marg_fail[i]);

            if (best_i == r) {
                best_i    = i;
                best_gain = g;
                best_w    = wi;
                best_mf   = mf;
                continue;
            }

            // Primary criterion: maximize conditional gain_i / w_i via exact cross-multiplication.
            const uint64_t lhs = g * best_w;
            const uint64_t rhs = best_gain * wi;
            if (lhs > rhs) {
                best_i    = i;
                best_gain = g;
                best_w    = wi;
                best_mf   = mf;
            } else if (lhs == rhs) {
                // Secondary tie-break (also governs tail once alive == 0): marginal Smith ratio mf / w_i.
                const uint64_t mlhs = mf * best_w;
                const uint64_t mrhs = best_mf * wi;
                if (mlhs > mrhs || (mlhs == mrhs && wi < best_w)) {
                    best_i    = i;
                    best_gain = g;
                    best_w    = wi;
                    best_mf   = mf;
                }
            }
        }

        used[best_i]    = 1u;
        out_order[step] = best_i;
        alive[0]       &= ~fail_col[best_i][0];
        alive[1]       &= ~fail_col[best_i][1];
    }
    return true;
}

// Monotone AND/OR expression tree over up to 8 leaf predicates (0..m-1).
enum class BoolExprOp : uint8_t {
    Leaf = 0u,
    And  = 1u,
    Or   = 2u
};

struct BoolExprNode {
    BoolExprOp op          = BoolExprOp::Leaf;
    uint8_t    leaf_idx    = 0u;
    uint16_t   child_begin = 0u;
    uint16_t   child_count = 0u;
};

struct MonotoneBoolTree {
    std::vector<BoolExprNode> nodes;
    std::vector<uint16_t>     children;
    uint16_t                  root = 0u;

    void Clear() noexcept {
        nodes.clear();
        children.clear();
        root = 0u;
    }

    uint16_t AddLeaf(uint8_t leaf_idx) {
        const uint16_t id = static_cast<uint16_t>(nodes.size());
        nodes.push_back(BoolExprNode{BoolExprOp::Leaf, leaf_idx, 0u, 0u});
        return id;
    }

    uint16_t AddGate(BoolExprOp op, const uint16_t* child_ids, uint16_t count) {
        const uint16_t begin = static_cast<uint16_t>(children.size());
        for (uint16_t i = 0u; i < count; ++i) {
            children.push_back(child_ids[i]);
        }
        const uint16_t id = static_cast<uint16_t>(nodes.size());
        nodes.push_back(BoolExprNode{op, 0u, begin, count});
        return id;
    }

    uint16_t AddAnd(const uint16_t* child_ids, uint16_t count) {
        return AddGate(BoolExprOp::And, child_ids, count);
    }

    uint16_t AddOr(const uint16_t* child_ids, uint16_t count) {
        return AddGate(BoolExprOp::Or, child_ids, count);
    }

    void SetRoot(uint16_t root_id) noexcept { root = root_id; }

    // Evaluates tree under ternary assignment state[i] in {0=False, 1=True, 2=Unknown}.
    // Returns 0 (forced False), 1 (forced True), or 2 (undetermined).
    [[nodiscard]] uint8_t EvalTernary(const uint8_t* state, uint32_t m) const noexcept {
        if (nodes.empty() || root >= nodes.size()) return 0u;
        return EvalTernaryNode(root, state, m);
    }

    [[nodiscard]] bool EvalBinary(uint64_t pass_mask, uint32_t m) const noexcept {
        uint8_t state[64]{};
        const uint32_t lim = (m > 64u) ? 64u : m;
        for (uint32_t i = 0u; i < lim; ++i) {
            state[i] = ((pass_mask & (1ULL << i)) != 0ULL) ? 1u : 0u;
        }
        return EvalTernary(state, lim) == 1u;
    }

private:
    [[nodiscard]] uint8_t EvalTernaryNode(uint16_t id, const uint8_t* state, uint32_t m) const noexcept {
        const BoolExprNode& nd = nodes[id];
        if (nd.op == BoolExprOp::Leaf) {
            return (nd.leaf_idx < m) ? state[nd.leaf_idx] : 0u;
        }
        if (nd.op == BoolExprOp::And) {
            bool all_one = true;
            for (uint16_t k = 0u; k < nd.child_count; ++k) {
                const uint8_t v = EvalTernaryNode(children[static_cast<size_t>(nd.child_begin) + k], state, m);
                if (v == 0u) return 0u;
                if (v != 1u) all_one = false;
            }
            return all_one ? 1u : 2u;
        }
        bool all_zero = true;
        for (uint16_t k = 0u; k < nd.child_count; ++k) {
            const uint8_t v = EvalTernaryNode(children[static_cast<size_t>(nd.child_begin) + k], state, m);
            if (v == 1u) return 1u;
            if (v != 0u) all_zero = false;
        }
        return all_zero ? 0u : 2u;
    }
};

// Compact 8-byte adaptive decision DAG node (4-byte aligned, zero heap pointers).
struct DecisionDagNode {
    int8_t   pred_idx   = -1; // >= 0: test predicate pred_idx; -1: terminal constant
    uint8_t  term_value = 0u; // 0 = FALSE, 1 = TRUE when pred_idx < 0
    uint16_t on_false   = 0u;
    uint16_t on_true    = 0u;
};
static_assert(sizeof(DecisionDagNode) == 6u || sizeof(DecisionDagNode) == 8u);
static_assert(alignof(DecisionDagNode) <= 8u);

// Evaluates a compiled DecisionDagNode array against pass_mask, optionally accumulating cost.
[[nodiscard]] inline bool EvalDecisionDag(const DecisionDagNode* dag,
                                          size_t dag_size,
                                          uint16_t root,
                                          uint64_t pass_mask,
                                          const uint32_t* weights = nullptr,
                                          uint64_t* out_cost      = nullptr) noexcept {
    if (!dag || root >= dag_size) {
        if (out_cost) *out_cost = 0ULL;
        return false;
    }
    uint64_t cost = 0ULL;
    uint16_t cur  = root;
    for (uint32_t guard = 0u; guard < 64u; ++guard) {
        const DecisionDagNode& nd = dag[cur];
        if (nd.pred_idx < 0) {
            if (out_cost) *out_cost = cost;
            return nd.term_value != 0u;
        }
        const uint32_t p = static_cast<uint32_t>(nd.pred_idx);
        if (weights) {
            cost += (weights[p] == 0u) ? 1ULL : static_cast<uint64_t>(weights[p]);
        }
        const bool passed = (p < 64u) && ((pass_mask & (1ULL << p)) != 0ULL);
        cur               = passed ? nd.on_true : nd.on_false;
        if (cur >= dag_size) break;
    }
    if (out_cost) *out_cost = cost;
    return false;
}

// Exact O(m * 3^m) ternary-state Bellman DP emitting a deduplicated DecisionDagNode array (1 <= m <= 8).
// Base-3 digits d_i in {0=False, 1=True, 2=Unknown(*)}.
inline bool SolveExactAdaptiveTreeDAG(uint32_t m,
                                      const MonotoneBoolTree& tree,
                                      const uint64_t* pass_masks,
                                      uint32_t sample_count,
                                      const uint32_t* weights,
                                      std::vector<DecisionDagNode>& out_dag,
                                      uint16_t& out_root,
                                      uint32_t kappa               = 4u,
                                      uint64_t* out_opt_cost_scaled = nullptr) {
    static constexpr uint32_t kMaxM      = 8u;
    static constexpr uint32_t kMaxStates = 6561u; // 3^8
    static constexpr uint64_t kQ24       = 1ULL << 24;

    out_dag.clear();
    out_root = 0u;
    if (m == 0u || m > kMaxM || !weights || tree.nodes.empty()) return false;
    if (sample_count > 0u && !pass_masks) return false;

    uint32_t pow3[kMaxM + 1u];
    pow3[0] = 1u;
    for (uint32_t i = 0u; i < m; ++i) {
        pow3[i + 1u] = pow3[i] * 3u;
    }
    const uint32_t num_states = pow3[m];

    uint32_t cnt[kMaxStates];
    std::memset(cnt, 0, static_cast<size_t>(num_states) * sizeof(uint32_t));

    uint32_t pass_cnt[kMaxM]{};
    for (uint32_t t = 0u; t < sample_count; ++t) {
        const uint64_t pm  = pass_masks[t];
        uint32_t       idx = 0u;
        for (uint32_t i = 0u; i < m; ++i) {
            if ((pm & (1ULL << i)) != 0ULL) {
                idx += pow3[i];
                ++pass_cnt[i];
            }
        }
        ++cnt[idx];
    }

    for (uint32_t i = 0u; i < m; ++i) {
        const uint32_t step = pow3[i];
        const uint32_t blk  = step * 3u;
        for (uint32_t base = 0u; base < num_states; base += blk) {
            const uint32_t unk_base = base + 2u * step;
            for (uint32_t off = 0u; off < step; ++off) {
                cnt[unk_base + off] = cnt[base + off] + cnt[base + step + off];
            }
        }
    }

    uint32_t p_scaled[kMaxStates];
    if (kappa == 0u && sample_count > 0u) {
        for (uint32_t s = 0u; s < num_states; ++s) {
            p_scaled[s] = cnt[s];
        }
    } else {
        uint64_t p_q24[kMaxM];
        uint64_t q_q24[kMaxM];
        for (uint32_t i = 0u; i < m; ++i) {
            if (sample_count > 0u) {
                p_q24[i] = (static_cast<uint64_t>(pass_cnt[i]) * kQ24) / static_cast<uint64_t>(sample_count);
            } else {
                p_q24[i] = kQ24 >> 1;
            }
            q_q24[i] = kQ24 - p_q24[i];
        }

        const uint64_t eff_k = static_cast<uint64_t>(kappa == 0u ? 1u : kappa);
        const uint64_t denom = static_cast<uint64_t>(sample_count) + eff_k;
        for (uint32_t s = 0u; s < num_states; ++s) {
            uint64_t ind = kQ24;
            uint32_t tmp = s;
            for (uint32_t i = 0u; i < m; ++i) {
                const uint32_t d = tmp % 3u;
                tmp /= 3u;
                if (d == 0u) {
                    ind = (ind * q_q24[i]) >> 24;
                } else if (d == 1u) {
                    ind = (ind * p_q24[i]) >> 24;
                }
            }
            const uint64_t num = static_cast<uint64_t>(cnt[s]) * kQ24 + eff_k * ind;
            p_scaled[s]        = static_cast<uint32_t>(num / denom);
        }
    }

    // Replacing digit 2 with 0 or 1 strictly decreases state index s.
    uint64_t dp[kMaxStates];
    int8_t   choice[kMaxStates];
    uint8_t  term_val[kMaxStates];
    uint8_t  digits[kMaxM];

    for (uint32_t s = 0u; s < num_states; ++s) {
        uint32_t tmp = s;
        for (uint32_t i = 0u; i < m; ++i) {
            digits[i] = static_cast<uint8_t>(tmp % 3u);
            tmp /= 3u;
        }

        const uint8_t tv = tree.EvalTernary(digits, m);
        if (tv != 2u) {
            dp[s]       = 0ULL;
            choice[s]   = -1;
            term_val[s] = tv;
            continue;
        }

        const uint64_t ps   = static_cast<uint64_t>(p_scaled[s]);
        uint64_t       best = std::numeric_limits<uint64_t>::max();
        int8_t         bi   = -1;
        for (uint32_t i = 0u; i < m; ++i) {
            if (digits[i] != 2u) continue;
            const uint64_t wi   = (weights[i] == 0u) ? 1ULL : static_cast<uint64_t>(weights[i]);
            const uint32_t s0   = s - 2u * pow3[i];
            const uint32_t s1   = s - pow3[i];
            const uint64_t cand = ps * wi + dp[s0] + dp[s1];
            if (cand < best) {
                best = cand;
                bi   = static_cast<int8_t>(i);
            }
        }
        dp[s]       = (bi < 0) ? 0ULL : best;
        choice[s]   = bi;
        term_val[s] = 0u;
    }

    out_dag.push_back(DecisionDagNode{-1, 0u, 0u, 0u}); // node 0: FALSE
    out_dag.push_back(DecisionDagNode{-1, 1u, 1u, 1u}); // node 1: TRUE

    std::vector<int32_t> state_to_node(static_cast<size_t>(num_states), -1);

    auto build_dag = [&](auto&& self, uint32_t s) -> uint16_t {
        if (state_to_node[s] >= 0) {
            return static_cast<uint16_t>(state_to_node[s]);
        }
        if (choice[s] < 0) {
            const uint16_t tid = (term_val[s] != 0u) ? 1u : 0u;
            state_to_node[s]   = static_cast<int32_t>(tid);
            return tid;
        }
        const uint32_t p   = static_cast<uint32_t>(choice[s]);
        const uint16_t nf  = self(self, s - 2u * pow3[p]);
        const uint16_t nt  = self(self, s - pow3[p]);
        if (nf == nt) {
            state_to_node[s] = static_cast<int32_t>(nf);
            return nf;
        }
        // Deduplicate identical (pred_idx, on_false, on_true) nodes.
        for (size_t i = 2u; i < out_dag.size(); ++i) {
            if (out_dag[i].pred_idx == choice[s] &&
                out_dag[i].on_false == nf &&
                out_dag[i].on_true == nt) {
                state_to_node[s] = static_cast<int32_t>(i);
                return static_cast<uint16_t>(i);
            }
        }
        const uint16_t nid = static_cast<uint16_t>(out_dag.size());
        out_dag.push_back(DecisionDagNode{choice[s], 0u, nf, nt});
        state_to_node[s] = static_cast<int32_t>(nid);
        return nid;
    };

    const uint32_t root_state = num_states - 1u;
    out_root                  = build_dag(build_dag, root_state);
    if (out_opt_cost_scaled) {
        *out_opt_cost_scaled = dp[root_state];
    }
    return true;
}

// 4-Level Static Effect / Purity Lattice for Paradox Scripted Trigger Reordering (Book 23 Sec 3.2):
//   P0_StrictPure          : read-only attribute/flag/constant check; freely reorderable
//   P1_GuardDep            : depends on prerequisite guard bits in `prereq_masks[i]` (partial order)
//   P2_TempWriteBarrier    : mutates temporary scope/event target; hard reordering barrier
//   P3_OosSideEffectBarrier: PRNG / I/O / external state write; hard OOS reordering barrier
enum class PredicatePurity : uint8_t {
    P0_StrictPure           = 0u,
    P1_GuardDep             = 1u,
    P2_TempWriteBarrier     = 2u,
    P3_OosSideEffectBarrier = 3u
};

// Partial-order-constrained exact conjunction SOS DP (1 <= r <= 12).
// Predicate `i` may only be scheduled in state `s` when `(s & prereq_masks[i]) == prereq_masks[i]`.
inline bool SolvePartialOrderConjunctionDP(uint32_t r,
                                           const uint64_t* pass_masks,
                                           uint32_t sample_count,
                                           const uint32_t* weights,
                                           const uint32_t* prereq_masks,
                                           uint32_t* out_order,
                                           uint32_t kappa               = 4u,
                                           uint64_t* out_opt_cost_scaled = nullptr) noexcept {
    static constexpr uint32_t kMaxR     = 12u;
    static constexpr uint32_t kMaxState = 1u << kMaxR;
    static constexpr uint64_t kQ24      = 1ULL << 24;
    static constexpr uint64_t kInf      = (std::numeric_limits<uint64_t>::max)() >> 2;

    if (r == 0u || r > kMaxR || !weights || !out_order) return false;
    if (sample_count > 0u && !pass_masks) return false;

    const uint32_t num_states = 1u << r;
    const uint32_t full_mask  = num_states - 1u;

    uint32_t prereq[kMaxR]{};
    for (uint32_t i = 0u; i < r; ++i) {
        prereq[i] = prereq_masks ? (prereq_masks[i] & full_mask & ~(1u << i)) : 0u;
    }

    uint32_t surv[kMaxState];
    std::memset(surv, 0, static_cast<size_t>(num_states) * sizeof(uint32_t));
    for (uint32_t t = 0u; t < sample_count; ++t) {
        ++surv[static_cast<uint32_t>(pass_masks[t]) & full_mask];
    }
    for (uint32_t i = 0u; i < r; ++i) {
        const uint32_t bit = 1u << i;
        for (uint32_t s = 0u; s < num_states; ++s) {
            if ((s & bit) == 0u) surv[s] += surv[s | bit];
        }
    }

    uint32_t p_scaled[kMaxState];
    if (kappa == 0u && sample_count > 0u) {
        for (uint32_t s = 0u; s < num_states; ++s) p_scaled[s] = surv[s];
    } else {
        uint64_t p_marg_q24[kMaxR];
        for (uint32_t i = 0u; i < r; ++i) {
            p_marg_q24[i] = (sample_count > 0u)
                ? ((static_cast<uint64_t>(surv[static_cast<size_t>(1u) << i]) * kQ24) / static_cast<uint64_t>(sample_count))
                : (kQ24 >> 1);
        }
        uint32_t ind_q24[kMaxState];
        ind_q24[0] = static_cast<uint32_t>(kQ24);
        for (uint32_t s = 1u; s < num_states; ++s) {
            const uint32_t lsb = s & (0u - s);
            const uint32_t j   = detail::Ctz32Portable(lsb);
            ind_q24[s] = static_cast<uint32_t>((static_cast<uint64_t>(ind_q24[s ^ lsb]) * p_marg_q24[j]) >> 24);
        }
        const uint64_t eff_k = static_cast<uint64_t>(kappa == 0u ? 1u : kappa);
        const uint64_t denom = static_cast<uint64_t>(sample_count) + eff_k;
        for (uint32_t s = 0u; s < num_states; ++s) {
            p_scaled[s] = static_cast<uint32_t>((static_cast<uint64_t>(surv[s]) * kQ24 + eff_k * static_cast<uint64_t>(ind_q24[s])) / denom);
        }
    }

    uint64_t dp[kMaxState];
    uint8_t  choice[kMaxState];
    dp[full_mask]     = 0ULL;
    choice[full_mask] = 0u;

    for (uint32_t rev = 1u; rev <= full_mask; ++rev) {
        const uint32_t s  = full_mask - rev;
        const uint64_t ps = static_cast<uint64_t>(p_scaled[s]);
        uint64_t best     = kInf;
        uint8_t  bi       = 0xFFu;

        uint32_t avail = full_mask ^ s;
        while (avail != 0u) {
            const uint32_t lsb = avail & (0u - avail);
            const uint32_t i   = detail::Ctz32Portable(lsb);
            avail             ^= lsb;
            if ((s & prereq[i]) != prereq[i]) continue; // Enforce partial-order guard!
            const uint64_t sub = dp[s | lsb];
            if (sub >= kInf) continue;
            const uint64_t wi   = (weights[i] == 0u) ? 1ULL : static_cast<uint64_t>(weights[i]);
            const uint64_t cand = ps * wi + sub;
            if (cand < best) {
                best = cand;
                bi   = static_cast<uint8_t>(i);
            }
        }
        dp[s]     = best;
        choice[s] = bi;
    }

    if (dp[0] >= kInf) return false; // Cyclic prerequisites -> fail closed
    uint32_t cur = 0u;
    for (uint32_t step = 0u; step < r; ++step) {
        const uint32_t pick = static_cast<uint32_t>(choice[cur]);
        if (pick >= r) return false;
        out_order[step] = pick;
        cur            |= (1u << pick);
    }
    if (out_opt_cost_scaled) *out_opt_cost_scaled = dp[0];
    return true;
}

// Segment-aware conjunction scheduler: splits at P2/P3 barriers and optimizes each P0/P1 segment
// with exact partial-order SOS DP (k <= 12) or topological greedy (k <= 64).
inline bool ScheduleConjunctionWithPurityLattice(uint32_t n,
                                                 const PredicatePurity* purity,
                                                 const uint64_t* prereq_masks,
                                                 const uint64_t* pass_masks,
                                                 uint32_t sample_count,
                                                 const uint32_t* weights,
                                                 uint32_t* out_order,
                                                 uint32_t kappa = 4u) noexcept {
    if (n == 0u || n > 64u || !weights || !out_order) return false;
    if (sample_count > 0u && !pass_masks) return false;
    uint32_t pos = 0u;
    while (pos < n) {
        if (purity && static_cast<uint8_t>(purity[pos]) >= static_cast<uint8_t>(PredicatePurity::P2_TempWriteBarrier)) {
            if (prereq_masks && (pos + 1u) < 64u && (prereq_masks[pos] >> (pos + 1u)) != 0ULL) {
                return false;
            }
            out_order[pos] = pos;
            ++pos;
            continue;
        }
        uint32_t seg_end = pos;
        while (seg_end < n &&
               (!purity || static_cast<uint8_t>(purity[seg_end]) < static_cast<uint8_t>(PredicatePurity::P2_TempWriteBarrier))) {
            ++seg_end;
        }
        if (prereq_masks && seg_end < 64u) {
            for (uint32_t i = pos; i < seg_end; ++i) {
                if ((prereq_masks[i] >> seg_end) != 0ULL) {
                    return false;
                }
            }
        }
        const uint32_t seg_len = seg_end - pos;
        if (seg_len == 1u) {
            out_order[pos] = pos;
        } else if (seg_len <= 12u) {
            uint64_t seg_samples[CorrelatedProfileRing::kRingSize]{};
            const uint32_t sc = (sample_count <= CorrelatedProfileRing::kRingSize) ? sample_count : CorrelatedProfileRing::kRingSize;
            const uint64_t seg_mask = (1ULL << seg_len) - 1ULL;
            for (uint32_t t = 0u; t < sc; ++t) {
                seg_samples[t] = (pass_masks[t] >> pos) & seg_mask;
            }
            uint32_t seg_prereq[12]{};
            for (uint32_t i = 0u; i < seg_len; ++i) {
                if (prereq_masks) {
                    seg_prereq[i] = static_cast<uint32_t>((prereq_masks[pos + i] >> pos) & seg_mask);
                }
            }
            uint32_t local_ord[12]{};
            if (!SolvePartialOrderConjunctionDP(seg_len, seg_samples, sc, weights + pos, seg_prereq, local_ord, kappa)) {
                return false;
            }
            for (uint32_t i = 0u; i < seg_len; ++i) out_order[pos + i] = pos + local_ord[i];
        } else {
            const uint64_t seg_mask = (seg_len == 64u) ? ~0ULL : ((1ULL << seg_len) - 1ULL);
            bool has_prereq = false;
            uint64_t seg_prereq[64]{};
            if (prereq_masks) {
                for (uint32_t i = 0u; i < seg_len; ++i) {
                    const uint64_t pm = (prereq_masks[pos + i] >> pos) & seg_mask & ~(1ULL << i);
                    seg_prereq[i] = pm;
                    if (pm != 0ULL) has_prereq = true;
                }
            }
            if (has_prereq) {
                uint32_t marg_fail[64]{};
                const uint32_t sc = (sample_count <= CorrelatedProfileRing::kRingSize) ? sample_count : CorrelatedProfileRing::kRingSize;
                for (uint32_t t = 0u; t < sc; ++t) {
                    const uint64_t fail_bits = ~(pass_masks[t] >> pos) & seg_mask;
                    for (uint32_t i = 0u; i < seg_len; ++i) {
                        if ((fail_bits & (1ULL << i)) != 0ULL) ++marg_fail[i];
                    }
                }
                uint64_t done_mask = 0ULL;
                uint32_t emitted = 0u;
                for (uint32_t step = 0u; step < seg_len; ++step) {
                    uint32_t best_i = seg_len;
                    uint64_t best_mf = 0ULL;
                    uint64_t best_w = 1ULL;
                    for (uint32_t i = 0u; i < seg_len; ++i) {
                        if ((done_mask & (1ULL << i)) != 0ULL) continue;
                        if ((done_mask & seg_prereq[i]) != seg_prereq[i]) continue;
                        const uint64_t wi = (weights[pos + i] == 0u) ? 1ULL : static_cast<uint64_t>(weights[pos + i]);
                        const uint64_t mf = static_cast<uint64_t>(marg_fail[i]);
                        if (best_i == seg_len) {
                            best_i = i;
                            best_mf = mf;
                            best_w = wi;
                        } else {
                            const uint64_t lhs = mf * best_w;
                            const uint64_t rhs = best_mf * wi;
                            if (lhs > rhs || (lhs == rhs && wi < best_w)) {
                                best_i = i;
                                best_mf = mf;
                                best_w = wi;
                            }
                        }
                    }
                    if (best_i == seg_len) return false;
                    out_order[pos + emitted] = pos + best_i;
                    done_mask |= (1ULL << best_i);
                    ++emitted;
                }
                if (emitted < seg_len) return false;
            } else if (sample_count > 0u && pass_masks) {
                uint32_t local_ord[64]{};
                uint64_t seg_samples[CorrelatedProfileRing::kRingSize]{};
                const uint32_t sc = (sample_count <= CorrelatedProfileRing::kRingSize) ? sample_count : CorrelatedProfileRing::kRingSize;
                for (uint32_t t = 0u; t < sc; ++t) seg_samples[t] = pass_masks[t] >> pos;
                if (!SolveGreedyConjunction4Approx(seg_len, seg_samples, sc, weights + pos, local_ord)) {
                    return false;
                }
                for (uint32_t i = 0u; i < seg_len; ++i) out_order[pos + i] = pos + local_ord[i];
            } else {
                for (uint32_t i = 0u; i < seg_len; ++i) out_order[pos + i] = pos + i;
            }
        }
        pos = seg_end;
    }
    return true;
}

} // namespace algo_core

namespace eng::algo {
using ::algo_core::CorrelatedProfileRing;
using ::algo_core::PredicatePurity;
using ::algo_core::SolveExactConjunctionDP;
using ::algo_core::SolvePartialOrderConjunctionDP;
using ::algo_core::ScheduleConjunctionWithPurityLattice;
using ::algo_core::SolveGreedyConjunction4Approx;
using ::algo_core::BoolExprOp;
using ::algo_core::BoolExprNode;
using ::algo_core::MonotoneBoolTree;
using ::algo_core::DecisionDagNode;
using ::algo_core::EvalDecisionDag;
using ::algo_core::SolveExactAdaptiveTreeDAG;
} // namespace eng::algo
