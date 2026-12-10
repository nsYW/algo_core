#pragma once

#include "fast_primitives.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <emmintrin.h>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace algo_core {

struct PgmRange {
    size_t lo     = 0u;
    size_t hi     = 0u; // Exclusive upper bound in [0, n]
    size_t approx = 0u;
};
static_assert(alignof(PgmRange) <= 8u);

namespace detail {

[[nodiscard]] inline uint32_t PgmCtz32(uint32_t x) noexcept {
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

[[nodiscard]] inline uint64_t PgmMul128(uint64_t a, uint64_t b, uint64_t& hi_out) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    return _umul128(a, b, &hi_out);
#elif defined(__SIZEOF_INT128__)
    const unsigned __int128 p = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    hi_out                    = static_cast<uint64_t>(p >> 64);
    return static_cast<uint64_t>(p);
#else
    const uint64_t a_lo = static_cast<uint32_t>(a);
    const uint64_t a_hi = a >> 32;
    const uint64_t b_lo = static_cast<uint32_t>(b);
    const uint64_t b_hi = b >> 32;
    const uint64_t p0   = a_lo * b_lo;
    const uint64_t p1   = a_lo * b_hi;
    const uint64_t p2   = a_hi * b_lo;
    const uint64_t p3   = a_hi * b_hi;
    const uint64_t mid  = (p0 >> 32) + static_cast<uint32_t>(p1) + static_cast<uint32_t>(p2);
    hi_out              = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    return (mid << 32) | static_cast<uint32_t>(p0);
#endif
}

// Exact signed 128-bit sign of (ax * by - ay * bx) with zero overflow across full int64 range.
// Returns -1 if < 0, 0 if == 0, +1 if > 0.
[[nodiscard]] inline int PgmCrossSign128(int64_t ax, int64_t ay, int64_t bx, int64_t by) noexcept {
    auto abs_u64 = [](int64_t v) noexcept -> uint64_t {
        return (v < 0) ? (0ULL - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
    };

    const bool p_neg = (ax != 0 && by != 0) && ((ax < 0) != (by < 0));
    const bool q_neg = (ay != 0 && bx != 0) && ((ay < 0) != (bx < 0));

    uint64_t p_hi = 0ULL;
    const uint64_t p_lo = PgmMul128(abs_u64(ax), abs_u64(by), p_hi);
    uint64_t q_hi = 0ULL;
    const uint64_t q_lo = PgmMul128(abs_u64(ay), abs_u64(bx), q_hi);

    const bool p_zero = (p_hi == 0ULL && p_lo == 0ULL);
    const bool q_zero = (q_hi == 0ULL && q_lo == 0ULL);
    if (p_zero && q_zero) return 0;

    if (!p_neg && q_neg) return 1;
    if (p_neg && !q_neg) return -1;

    int mag_cmp = 0;
    if (p_hi != q_hi) {
        mag_cmp = (p_hi > q_hi) ? 1 : -1;
    } else if (p_lo != q_lo) {
        mag_cmp = (p_lo > q_lo) ? 1 : -1;
    }
    return p_neg ? -mag_cmp : mag_cmp;
}

// Exact (dx * slope_q32) >> 32 using 128-bit multiply (zero overflow for any uint32 dx and Q32.32 slope).
[[nodiscard]] inline int64_t PgmEvalDeltaQ32(uint32_t dx, uint64_t slope_q32) noexcept {
    uint64_t hi = 0ULL;
    const uint64_t lo = PgmMul128(static_cast<uint64_t>(dx), slope_q32, hi);
    return static_cast<int64_t>((hi << 32) | (lo >> 32));
}

struct PgmPt {
    int64_t x = 0LL;
    int64_t y = 0LL;
};

struct PgmSegment {
    uint32_t first_key = 0u;
    uint32_t max_pos   = 0u; // s_end + 1: exact upper bound of lower_bound on [first_key, next.first_key)
    uint64_t slope_q32 = 0ULL; // Non-negative Q32.32 fixed-point slope
    int64_t  intercept = 0LL;  // Predicted index at first_key

    [[nodiscard]] inline int64_t Predict(uint32_t key) const noexcept {
        if (key <= first_key) return intercept;
        const int64_t raw = intercept + PgmEvalDeltaQ32(key - first_key, slope_q32);
        const int64_t cap = static_cast<int64_t>(max_pos);
        return (raw > cap) ? cap : raw;
    }
};
static_assert(sizeof(PgmSegment) == 24u);
static_assert(alignof(PgmSegment) <= 8u);

// Exact Q32.32 streaming O(N) optimal shrinking-cone PLA builder over a sorted uint32_t sequence.
// Guarantees that for every query key k, lower_bound(keys, keys+n, k) lies strictly inside
// [max(0, seg.Predict(k) - eps), min(n, seg.Predict(k) + eps + 2)].
inline void BuildPgmLevelQ32(const uint32_t* keys,
                             size_t n,
                             uint32_t eps,
                             std::vector<PgmSegment>& out_segs) {
    out_segs.clear();
    if (n == 0u || !keys) return;

    // Reserve 1 unit of headroom for Q32.32 quantization rounding so final error <= eps strictly.
    const int64_t eps_build = static_cast<int64_t>((eps > 1u) ? (eps - 1u) : 0u);

    std::vector<PgmPt> upper;
    std::vector<PgmPt> lower;
    upper.reserve(64u);
    lower.reserve(64u);
    size_t upper_start = 0u;
    size_t lower_start = 0u;

    PgmPt    rect[4]{};
    uint32_t seg_pts     = 0u;
    size_t   seg_start_i = 0u;
    size_t   seg_end_i   = 0u;

    auto emit_segment = [&](size_t s_begin, size_t s_end) {
        const uint32_t first_k = keys[s_begin];
        uint64_t       slope   = 0ULL;

        if (seg_pts >= 2u) {
            auto ray_slope_q32 = [](PgmPt a, PgmPt b) noexcept -> uint64_t {
                const int64_t dx = b.x - a.x;
                const int64_t dy = b.y - a.y;
                if (dx <= 0LL || dy <= 0LL) return 0ULL;
                const uint64_t udx = static_cast<uint64_t>(dx);
                const uint64_t udy = static_cast<uint64_t>(dy);
                // Compute floor((udy << 32) / udx) safely even if udy >= 2^31.
                const uint64_t q_int = udy / udx;
                const uint64_t rem   = udy % udx;
                return (q_int << 32) | ((rem << 32) / udx);
            };
            const uint64_t s_lo = ray_slope_q32(rect[0], rect[2]);
            const uint64_t s_hi = ray_slope_q32(rect[1], rect[3]);
            if (s_hi >= s_lo) {
                slope = s_lo + ((s_hi - s_lo) >> 1);
            } else {
                slope = s_lo;
            }
        }

        // Exact minimax intercept centering over [s_begin, s_end] (O(N) total across all segments).
        int64_t min_res = static_cast<int64_t>(s_begin);
        int64_t max_res = static_cast<int64_t>(s_begin);
        for (size_t idx = s_begin; idx <= s_end; ++idx) {
            const int64_t delta = PgmEvalDeltaQ32(keys[idx] - first_k, slope);
            const int64_t res   = static_cast<int64_t>(idx) - delta;
            if (idx == s_begin || res < min_res) min_res = res;
            if (idx == s_begin || res > max_res) max_res = res;
        }
        const int64_t intercept = min_res + ((max_res - min_res) >> 1);
        out_segs.push_back(PgmSegment{first_k, static_cast<uint32_t>(s_end + 1u), slope, intercept});
    };

    auto reset_cone = [&]() {
        upper.clear();
        lower.clear();
        upper_start = 0u;
        lower_start = 0u;
        seg_pts     = 0u;
    };

    size_t i = 0u;
    while (i < n) {
        const uint32_t k         = keys[i];
        const size_t   run_first = i;
        while (i + 1u < n && keys[i + 1u] == k) {
            ++i;
        }
        const size_t run_last = i;
        ++i;

        // Giant duplicate run (> 2 * eps_build): flush active segment and emit dedicated flat segment.
        if (static_cast<int64_t>(run_last - run_first) > 2LL * eps_build) {
            if (seg_pts > 0u) {
                emit_segment(seg_start_i, seg_end_i);
                reset_cone();
            }
            out_segs.push_back(PgmSegment{k, static_cast<uint32_t>(run_last + 1u), 0ULL, static_cast<int64_t>(run_first)});
            // Next distinct key (if any) starts a new segment with first_key = keys[run_last + 1],
            // and if keys[run_last + 1] > k + 1, emit a bridge segment at k + 1 pointing to run_last + 1.
            if (i < n && keys[i] > k + 1u) {
                out_segs.push_back(
                    PgmSegment{k + 1u, static_cast<uint32_t>(run_last + 1u), 0ULL, static_cast<int64_t>(run_last + 1u)});
            }
            continue;
        }

        const int64_t x  = static_cast<int64_t>(k);
        const PgmPt   p1 = {x, static_cast<int64_t>(run_last) - eps_build};
        const PgmPt   p2 = {x, static_cast<int64_t>(run_first) + eps_build};

        if (seg_pts == 0u) {
            rect[0]     = p2; // upper-left
            rect[1]     = p1; // lower-left
            seg_start_i = run_first;
            seg_end_i   = run_last;
            seg_pts     = 1u;
            continue;
        }

        if (seg_pts == 1u) {
            rect[2] = p1; // lower-right (min-slope ray: rect[0] -> rect[2])
            rect[3] = p2; // upper-right (max-slope ray: rect[1] -> rect[3])
            upper.push_back(rect[0]);
            upper.push_back(rect[3]);
            lower.push_back(rect[1]);
            lower.push_back(rect[2]);
            seg_end_i = run_last;
            seg_pts   = 2u;
            continue;
        }

        // Feasibility test against current min-slope (rect[0]->rect[2]) and max-slope (rect[1]->rect[3]).
        const int s_min_p2 = PgmCrossSign128(rect[2].x - rect[0].x, rect[2].y - rect[0].y,
                                             p2.x - rect[0].x, p2.y - rect[0].y);
        const int s_max_p1 = PgmCrossSign128(rect[3].x - rect[1].x, rect[3].y - rect[1].y,
                                             p1.x - rect[1].x, p1.y - rect[1].y);

        if (s_min_p2 < 0 || s_max_p1 > 0) {
            // Current cone cannot cover this bar: emit optimal segment and start new cone at this run.
            emit_segment(seg_start_i, seg_end_i);
            reset_cone();
            rect[0]     = p2;
            rect[1]     = p1;
            seg_start_i = run_first;
            seg_end_i   = run_last;
            seg_pts     = 1u;
            continue;
        }

        // Tighten min-slope ray if p1 lies strictly above rect[0] -> rect[2].
        if (PgmCrossSign128(rect[2].x - rect[0].x, rect[2].y - rect[0].y,
                            p1.x - rect[0].x, p1.y - rect[0].y) > 0) {
            while (upper_start + 1u < upper.size() &&
                   PgmCrossSign128(p1.x - upper[upper_start].x, p1.y - upper[upper_start].y,
                                   upper[upper_start + 1u].x - upper[upper_start].x,
                                   upper[upper_start + 1u].y - upper[upper_start].y) <= 0) {
                ++upper_start;
            }
            rect[0] = upper[upper_start];
            rect[2] = p1;

            while (lower.size() - lower_start >= 2u) {
                const PgmPt& a = lower[lower.size() - 2u];
                const PgmPt& b = lower[lower.size() - 1u];
                if (PgmCrossSign128(p1.x - a.x, p1.y - a.y, b.x - a.x, b.y - a.y) <= 0) {
                    lower.pop_back();
                } else {
                    break;
                }
            }
            lower.push_back(p1);
        }

        // Tighten max-slope ray if p2 lies strictly below rect[1] -> rect[3].
        if (PgmCrossSign128(rect[3].x - rect[1].x, rect[3].y - rect[1].y,
                            p2.x - rect[1].x, p2.y - rect[1].y) < 0) {
            while (lower_start + 1u < lower.size() &&
                   PgmCrossSign128(p2.x - lower[lower_start].x, p2.y - lower[lower_start].y,
                                   lower[lower_start + 1u].x - lower[lower_start].x,
                                   lower[lower_start + 1u].y - lower[lower_start].y) >= 0) {
                ++lower_start;
            }
            rect[1] = lower[lower_start];
            rect[3] = p2;

            while (upper.size() - upper_start >= 2u) {
                const PgmPt& a = upper[upper.size() - 2u];
                const PgmPt& b = upper[upper.size() - 1u];
                if (PgmCrossSign128(p2.x - a.x, p2.y - a.y, b.x - a.x, b.y - a.y) >= 0) {
                    upper.pop_back();
                } else {
                    break;
                }
            }
            upper.push_back(p2);
        }

        seg_end_i = run_last;
        ++seg_pts;
    }

    if (seg_pts > 0u) {
        emit_segment(seg_start_i, seg_end_i);
    }
}

} // namespace detail

// Multi-level Q32.32 integer PGM-Index over sorted uint32_t arrays.
template <uint32_t kEpsilon = 16u>
class PgmIndexU32 {
    static_assert(kEpsilon >= 2u && kEpsilon <= 1024u, "PgmIndexU32 kEpsilon must be in [2, 1024]");

public:
    static constexpr uint32_t kRecEpsilon = (kEpsilon < 8u) ? kEpsilon : 8u;

    PgmIndexU32() noexcept = default;

    void Clear() noexcept {
        n_ = 0u;
        levels_.clear();
    }

    [[nodiscard]] bool   Valid() const noexcept { return n_ > 0u && !levels_.empty(); }
    [[nodiscard]] size_t KeyCount() const noexcept { return n_; }
    [[nodiscard]] size_t LevelCount() const noexcept { return levels_.size(); }
    [[nodiscard]] size_t LeafSegmentCount() const noexcept { return levels_.empty() ? 0u : levels_[0].size(); }

    // Builds the recursive PGM-Index in O(N) time over sorted `keys[0..count-1]`.
    bool Build(const uint32_t* keys, size_t count) {
        Clear();
        if (count == 0u) return true;
        if (!keys) return false;
        for (size_t i = 1u; i < count; ++i) {
            if (keys[i] < keys[i - 1u]) return false; // Must be sorted ascending.
        }

        n_ = count;
        std::vector<detail::PgmSegment> lvl0;
        detail::BuildPgmLevelQ32(keys, count, kEpsilon, lvl0);
        levels_.push_back(std::move(lvl0));

        // Recursively index segment first_key arrays until the top level has <= 1 segment.
        std::vector<uint32_t> parent_keys;
        while (levels_.back().size() > 1u) {
            const auto& prev = levels_.back();
            parent_keys.resize(prev.size());
            for (size_t i = 0u; i < prev.size(); ++i) {
                parent_keys[i] = prev[i].first_key;
            }
            std::vector<detail::PgmSegment> next_lvl;
            detail::BuildPgmLevelQ32(parent_keys.data(), parent_keys.size(), kRecEpsilon, next_lvl);
            if (next_lvl.size() >= prev.size()) {
                // Safety guard: collapse to single root sentinel if level did not shrink.
                break;
            }
            levels_.push_back(std::move(next_lvl));
        }
        return true;
    }

    bool Build(const std::vector<uint32_t>& keys) {
        return Build(keys.empty() ? nullptr : keys.data(), keys.size());
    }

    // O(log_eps N) range search returning [lo, hi) guaranteed to contain lower_bound(key).
    [[nodiscard]] PgmRange SearchRange(uint32_t key) const noexcept {
        if (n_ == 0u || levels_.empty()) {
            return PgmRange{0u, 0u, 0u};
        }

        size_t lvl     = levels_.size() - 1u;
        size_t seg_idx = 0u;
        {
            const auto& top = levels_[lvl];
            if (top.size() > 1u) {
                seg_idx = FindSegmentInWindow(top.data(), 0u, top.size(), key);
            }
        }

        while (lvl > 0u) {
            const detail::PgmSegment& seg  = levels_[lvl][seg_idx];
            const auto&               next = levels_[lvl - 1u];
            const int64_t             pred = seg.Predict(key);
            const size_t              lo   = (pred > static_cast<int64_t>(kRecEpsilon + 1u))
                                                 ? static_cast<size_t>(pred - static_cast<int64_t>(kRecEpsilon + 1u))
                                                 : 0u;
            const size_t              hi_u = (pred < 0LL)
                                                 ? static_cast<size_t>(kRecEpsilon + 2u)
                                                 : (static_cast<size_t>(pred) + static_cast<size_t>(kRecEpsilon) + 2u);
            const size_t              hi   = (hi_u < next.size()) ? hi_u : next.size();
            seg_idx                        = FindSegmentInWindow(next.data(), lo, hi, key);
            --lvl;
        }

        const int64_t pred = levels_[0][seg_idx].Predict(key);
        const size_t  approx =
            (pred <= 0LL) ? 0u : ((static_cast<size_t>(pred) >= n_) ? (n_ - 1u) : static_cast<size_t>(pred));
        const size_t lo = (pred > static_cast<int64_t>(kEpsilon + 1u))
                              ? static_cast<size_t>(pred - static_cast<int64_t>(kEpsilon + 1u))
                              : 0u;
        const size_t hi_raw = (pred < 0LL)
                                  ? static_cast<size_t>(kEpsilon + 2u)
                                  : (static_cast<size_t>(pred) + static_cast<size_t>(kEpsilon) + 2u);
        const size_t hi     = (hi_raw < n_) ? hi_raw : n_;
        return PgmRange{lo, hi, approx};
    }

    [[nodiscard]] size_t LowerBound(const uint32_t* keys, size_t count, uint32_t key) const noexcept {
        if (!keys || count == 0u) return 0u;
        const PgmRange r = SearchRange(key);
        const size_t   lo = (r.lo < count) ? r.lo : count;
        const size_t   hi = (r.hi < count) ? r.hi : count;
        if (lo >= hi) return lo;
        return lo + eng::algo::BranchlessLowerBound(
                        keys + lo, hi - lo, key, [](uint32_t v) noexcept { return v; });
    }

private:
    // Returns index of last segment in [lo, hi) with first_key <= key (clamped to lo).
    [[nodiscard]] static inline size_t FindSegmentInWindow(const detail::PgmSegment* segs,
                                                           size_t lo,
                                                           size_t hi,
                                                           uint32_t key) noexcept {
        if (lo + 1u >= hi) return lo;
        // Branchless upper_bound on first_key in [lo, hi): first index with first_key > key.
        size_t base = lo;
        size_t len  = hi - lo;
        while (len > 1u) {
            const size_t half = len >> 1;
            base += (segs[base + half].first_key <= key) ? half : 0u;
            len -= half;
        }
        return base;
    }

    size_t                                       n_ = 0u;
    std::vector<std::vector<detail::PgmSegment>> levels_;
};
static_assert(alignof(PgmIndexU32<16u>) <= 8u);

// 16-way Implicit S-Tree (64-byte nodes of biased uint32_t separators, baseline SSE2 search).
class ImplicitSTree16U32 {
public:
    static constexpr uint32_t kFanout   = 16u;
    static constexpr uint32_t kSignBias = 0x80000000u;

    ImplicitSTree16U32() noexcept = default;

    void Clear() noexcept {
        n_          = 0u;
        num_blocks_ = 0u;
        level_offsets_.clear();
        level_node_counts_.clear();
        nodes_.clear();
    }

    [[nodiscard]] bool   Valid() const noexcept { return n_ > 0u; }
    [[nodiscard]] size_t KeyCount() const noexcept { return n_; }
    [[nodiscard]] size_t LevelCount() const noexcept { return level_offsets_.size(); }

    // Builds the 16-way S-Tree side-index over sorted `keys[0..count-1]` in O(N/16) space & time.
    bool Build(const uint32_t* keys, size_t count) {
        Clear();
        if (count == 0u) return true;
        if (!keys) return false;
        for (size_t i = 1u; i < count; ++i) {
            if (keys[i] < keys[i - 1u]) return false;
        }

        n_          = count;
        num_blocks_ = (count + kFanout - 1u) / kFanout;
        if (num_blocks_ <= 1u) {
            // Entire array fits in 1 leaf window [0, count).
            return true;
        }

        std::vector<uint32_t> cur_max(num_blocks_);
        for (size_t b = 0u; b < num_blocks_; ++b) {
            const size_t last = ((b + 1u) * kFanout < count) ? ((b + 1u) * kFanout - 1u) : (count - 1u);
            cur_max[b]        = keys[last];
        }

        std::vector<std::vector<uint32_t>> raw_levels;
        while (cur_max.size() > 1u) {
            const size_t num_nodes = (cur_max.size() + kFanout - 1u) / kFanout;
            std::vector<uint32_t> level_nodes(num_nodes * kFanout, 0xFFFFFFFFu ^ kSignBias);
            std::vector<uint32_t> next_max(num_nodes);

            for (size_t nd = 0u; nd < num_nodes; ++nd) {
                uint32_t nd_max = 0u;
                for (size_t c = 0u; c < kFanout; ++c) {
                    const size_t child_idx = nd * kFanout + c;
                    if (child_idx < cur_max.size()) {
                        const uint32_t sep                    = cur_max[child_idx];
                        level_nodes[nd * kFanout + c]         = sep ^ kSignBias;
                        nd_max                                = sep;
                    } else {
                        level_nodes[nd * kFanout + c] = 0xFFFFFFFFu ^ kSignBias;
                    }
                }
                next_max[nd] = nd_max;
            }
            raw_levels.push_back(std::move(level_nodes));
            cur_max = std::move(next_max);
        }

        size_t total_u32 = 0u;
        for (const auto& lv : raw_levels) total_u32 += lv.size();
        nodes_.reserve(total_u32);
        level_offsets_.reserve(raw_levels.size());
        level_node_counts_.reserve(raw_levels.size());

        for (size_t ri = raw_levels.size(); ri > 0u; --ri) {
            level_offsets_.push_back(nodes_.size());
            const auto& lv = raw_levels[ri - 1u];
            level_node_counts_.push_back(lv.size() / kFanout);
            nodes_.insert(nodes_.end(), lv.begin(), lv.end());
        }
        return true;
    }

    bool Build(const std::vector<uint32_t>& keys) {
        return Build(keys.empty() ? nullptr : keys.data(), keys.size());
    }

    // Returns exact leaf window [lo, hi) of width <= 16 guaranteed to contain lower_bound(key).
    [[nodiscard]] PgmRange SearchRange(uint32_t key) const noexcept {
        if (n_ == 0u) return PgmRange{0u, 0u, 0u};
        if (level_offsets_.empty()) {
            return PgmRange{0u, n_, 0u};
        }

        const __m128i qv        = _mm_set1_epi32(static_cast<int>(key ^ kSignBias));
        const uint32_t* const p = nodes_.data();
        size_t node_idx         = 0u;

        for (size_t lv = 0u; lv < level_offsets_.size(); ++lv) {
            if (node_idx >= level_node_counts_[lv]) {
                return PgmRange{n_, n_, n_};
            }
            const uint32_t* const nd = p + level_offsets_[lv] + node_idx * kFanout;
            const __m128i v0         = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nd + 0));
            const __m128i v1         = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nd + 4));
            const __m128i v2         = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nd + 8));
            const __m128i v3         = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nd + 12));

            // 100% baseline SSE2: pack 16 x 32-bit lt-masks into 16 x 8-bit masks -> 16-bit bitmask.
            const __m128i p01  = _mm_packs_epi32(_mm_cmplt_epi32(v0, qv), _mm_cmplt_epi32(v1, qv));
            const __m128i p23  = _mm_packs_epi32(_mm_cmplt_epi32(v2, qv), _mm_cmplt_epi32(v3, qv));
            const uint32_t msk = static_cast<uint32_t>(_mm_movemask_epi8(_mm_packs_epi16(p01, p23)));
            const uint32_t inv = (~msk) & 0xFFFFu;
            const size_t child = (inv == 0u) ? 15u : static_cast<size_t>(detail::PgmCtz32(inv));
            node_idx           = (node_idx << 4) + child;
        }

        const size_t lo = node_idx * kFanout;
        if (lo >= n_) {
            return PgmRange{n_, n_, n_};
        }
        const size_t hi = (lo + kFanout < n_) ? (lo + kFanout) : n_;
        return PgmRange{lo, hi, lo};
    }

    [[nodiscard]] size_t LowerBound(const uint32_t* keys, size_t count, uint32_t key) const noexcept {
        if (!keys || count == 0u) return 0u;
        const PgmRange r  = SearchRange(key);
        const size_t   lo = (r.lo < count) ? r.lo : count;
        const size_t   hi = (r.hi < count) ? r.hi : count;
        if (lo >= hi) return lo;
        return lo + eng::algo::BranchlessLowerBound(
                        keys + lo, hi - lo, key, [](uint32_t v) noexcept { return v; });
    }

private:
    size_t                n_          = 0u;
    size_t                num_blocks_ = 0u;
    std::vector<size_t>   level_offsets_;
    std::vector<size_t>   level_node_counts_;
    std::vector<uint32_t> nodes_;
};
static_assert(alignof(ImplicitSTree16U32) <= 8u);

} // namespace algo_core

namespace eng::algo {
using ::algo_core::PgmRange;
using ::algo_core::PgmIndexU32;
using ::algo_core::ImplicitSTree16U32;
} // namespace eng::algo
