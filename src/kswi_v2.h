#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace eng::algo {

namespace kswi_detail {

inline uint32_t Ctz64(uint64_t x) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t n = 0u;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

constexpr uint32_t Popcount64Swar(uint64_t x) noexcept {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0FULL * 0x0100000001ULL;
    return static_cast<uint32_t>((x * 0x0101010101010101ULL) >> 56);
}

} // namespace kswi_detail

class alignas(8) HierBitset {
public:
    static constexpr uint32_t kInvalidBit = 0xFFFFFFFFu;

    HierBitset() = default;
    explicit HierBitset(uint32_t num_bits) { Resize(num_bits); }

    // Dynamic growth preserves existing bits without clearing them.
    void Resize(uint32_t new_num_bits) {
        const uint32_t new_l1 = (new_num_bits == 0u) ? 0u : (((new_num_bits - 1u) >> 6) + 1u);
        const uint32_t new_l0 = (new_l1 == 0u) ? 0u : (((new_l1 - 1u) >> 6) + 1u);

        const uint32_t old_num_bits = num_bits_;
        l1_words_.resize(new_l1, 0ULL);
        l0_summary_.resize(new_l0, 0ULL);
        num_bits_ = new_num_bits;

        if (new_num_bits < old_num_bits) {
            // Clear tail bits beyond new_num_bits and rebuild affected L0 summary
            if (new_l1 > 0u) {
                const uint32_t rem = new_num_bits & 63u;
                if (rem != 0u) {
                    l1_words_[new_l1 - 1u] &= ((1ULL << rem) - 1ULL);
                }
            }
            RebuildL0Summary();
        }
        cardinality_ = -1;
    }

    void ClearAll() noexcept {
        if (!l1_words_.empty()) {
            std::memset(l1_words_.data(), 0, l1_words_.size() * sizeof(uint64_t));
        }
        if (!l0_summary_.empty()) {
            std::memset(l0_summary_.data(), 0, l0_summary_.size() * sizeof(uint64_t));
        }
        cardinality_ = 0;
    }

    void Set(uint32_t bit) noexcept {
        if (bit >= num_bits_) return;
        const uint32_t w = bit >> 6;
        const uint64_t m = 1ULL << (bit & 63u);
        if ((l1_words_[w] & m) == 0ULL) {
            l1_words_[w] |= m;
            l0_summary_[w >> 6] |= (1ULL << (w & 63u));
            if (cardinality_ >= 0) ++cardinality_;
        }
    }

    void Clear(uint32_t bit) noexcept {
        if (bit >= num_bits_) return;
        const uint32_t w = bit >> 6;
        const uint64_t m = 1ULL << (bit & 63u);
        if ((l1_words_[w] & m) != 0ULL) {
            l1_words_[w] &= ~m;
            if (l1_words_[w] == 0ULL) {
                l0_summary_[w >> 6] &= ~(1ULL << (w & 63u));
            }
            if (cardinality_ > 0) --cardinality_;
        }
    }

    [[nodiscard]] bool Test(uint32_t bit) const noexcept {
        if (bit >= num_bits_) return false;
        return ((l1_words_[bit >> 6] >> (bit & 63u)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] bool Empty() const noexcept {
        for (uint64_t g : l0_summary_) {
            if (g != 0ULL) return false;
        }
        return true;
    }

    [[nodiscard]] uint32_t FindFirstSet() const noexcept {
        const size_t l0_cnt = l0_summary_.size();
        for (size_t g = 0u; g < l0_cnt; ++g) {
            const uint64_t s = l0_summary_[g];
            if (s != 0ULL) {
                const uint32_t w_off = kswi_detail::Ctz64(s);
                const uint32_t w     = static_cast<uint32_t>(g << 6) | w_off;
                const uint32_t b     = kswi_detail::Ctz64(l1_words_[w]);
                return (w << 6) | b;
            }
        }
        return kInvalidBit;
    }

    [[nodiscard]] uint32_t FindNextSet(uint32_t from_bit) const noexcept {
        if (from_bit >= num_bits_) return kInvalidBit;
        const uint32_t start_w = from_bit >> 6;
        const uint32_t start_b = from_bit & 63u;

        const uint64_t first_word = l1_words_[start_w] & (~0ULL << start_b);
        if (first_word != 0ULL) {
            return (start_w << 6) | kswi_detail::Ctz64(first_word);
        }

        const uint32_t next_w = start_w + 1u;
        const uint32_t l1_cnt = static_cast<uint32_t>(l1_words_.size());
        if (next_w >= l1_cnt) return kInvalidBit;

        uint32_t g = next_w >> 6;
        uint64_t s = l0_summary_[g] & (~0ULL << (next_w & 63u));
        const uint32_t l0_cnt = static_cast<uint32_t>(l0_summary_.size());
        for (;;) {
            if (s != 0ULL) {
                const uint32_t w = (g << 6) | kswi_detail::Ctz64(s);
                return (w << 6) | kswi_detail::Ctz64(l1_words_[w]);
            }
            ++g;
            if (g >= l0_cnt) return kInvalidBit;
            s = l0_summary_[g];
        }
    }

    template <typename Fn>
    void ForEachSetBit(Fn&& fn) const {
        const uint32_t l0_cnt = static_cast<uint32_t>(l0_summary_.size());
        for (uint32_t g = 0u; g < l0_cnt; ++g) {
            uint64_t s = l0_summary_[g];
            while (s != 0ULL) {
                const uint32_t w_off = kswi_detail::Ctz64(s);
                s &= (s - 1ULL);
                const uint32_t w = (g << 6) | w_off;
                uint64_t bits    = l1_words_[w];
                while (bits != 0ULL) {
                    const uint32_t b = kswi_detail::Ctz64(bits);
                    bits &= (bits - 1ULL);
                    fn((w << 6) | b);
                }
            }
        }
    }

    [[nodiscard]] uint32_t Count() const noexcept {
        if (cardinality_ >= 0) {
            return static_cast<uint32_t>(cardinality_);
        }
        uint32_t total = 0u;
        const uint32_t l0_cnt = static_cast<uint32_t>(l0_summary_.size());
        for (uint32_t g = 0u; g < l0_cnt; ++g) {
            uint64_t s = l0_summary_[g];
            while (s != 0ULL) {
                const uint32_t w = (g << 6) | kswi_detail::Ctz64(s);
                s &= (s - 1ULL);
                total += kswi_detail::Popcount64Swar(l1_words_[w]);
            }
        }
        cardinality_ = static_cast<int32_t>(total);
        return total;
    }

    [[nodiscard]] uint32_t NumBits() const noexcept { return num_bits_; }
    [[nodiscard]] uint32_t L1WordCount() const noexcept { return static_cast<uint32_t>(l1_words_.size()); }
    [[nodiscard]] uint32_t L0WordCount() const noexcept { return static_cast<uint32_t>(l0_summary_.size()); }
    [[nodiscard]] const uint64_t* L1Data() const noexcept { return l1_words_.data(); }
    [[nodiscard]] const uint64_t* L0Data() const noexcept { return l0_summary_.data(); }

private:
    void RebuildL0Summary() noexcept {
        if (!l0_summary_.empty()) {
            std::memset(l0_summary_.data(), 0, l0_summary_.size() * sizeof(uint64_t));
        }
        const uint32_t l1_cnt = static_cast<uint32_t>(l1_words_.size());
        for (uint32_t w = 0u; w < l1_cnt; ++w) {
            if (l1_words_[w] != 0ULL) {
                l0_summary_[w >> 6] |= (1ULL << (w & 63u));
            }
        }
    }

    std::vector<uint64_t> l0_summary_;
    std::vector<uint64_t> l1_words_;
    uint32_t              num_bits_    = 0u;
    mutable int32_t       cardinality_ = 0;
};

class alignas(8) MultiPlaneBitMatrix {
public:
    static constexpr uint32_t kPlanes = 4u;

    MultiPlaneBitMatrix() = default;
    MultiPlaneBitMatrix(uint32_t rows, uint32_t cols) { Resize(rows, cols); }

    void Resize(uint32_t rows, uint32_t cols) {
        rows_ = rows;
        cols_ = cols;
        // Pad stride_words to multiple of 4 uint64_t (256-bit friendly) when non-empty
        const uint32_t raw_words = (cols == 0u) ? 0u : (((cols - 1u) >> 6) + 1u);
        stride_words_            = (raw_words == 0u) ? 0u : ((raw_words + 3u) & ~3u);
        l0_stride_words_         = (stride_words_ == 0u) ? 0u : (((stride_words_ - 1u) >> 6) + 1u);

        const size_t plane_words = static_cast<size_t>(rows_) * stride_words_;
        const size_t l0_words    = static_cast<size_t>(rows_) * l0_stride_words_;
        for (uint32_t p = 0u; p < kPlanes; ++p) {
            planes_[p].assign(plane_words, 0ULL);
            row_l0_[p].assign(l0_words, 0ULL);
        }
        row_epoch_.assign(rows_, 0ULL);
        global_rel_epoch_ = 1ULL;
        ++topology_epoch_;
    }

    // O(1) zero-memset global invalidation of all rows.
    void InvalidateAll() noexcept {
        ++global_rel_epoch_;
        if (global_rel_epoch_ == 0ULL) {
            if (!row_epoch_.empty()) {
                std::memset(row_epoch_.data(), 0, row_epoch_.size() * sizeof(uint64_t));
            }
            global_rel_epoch_ = 1ULL;
        }
    }

    void InvalidateRow(uint32_t row) noexcept {
        if (row < rows_) {
            row_epoch_[row] = 0ULL;
        }
    }

    // Clears row across all 4 planes and stamps it valid for current global_rel_epoch_.
    void ValidateRow(uint32_t row) noexcept {
        if (row >= rows_) return;
        const size_t p_off  = static_cast<size_t>(row) * stride_words_;
        const size_t l0_off = static_cast<size_t>(row) * l0_stride_words_;
        for (uint32_t p = 0u; p < kPlanes; ++p) {
            if (stride_words_ > 0u) {
                std::memset(&planes_[p][p_off], 0, stride_words_ * sizeof(uint64_t));
            }
            if (l0_stride_words_ > 0u) {
                std::memset(&row_l0_[p][l0_off], 0, l0_stride_words_ * sizeof(uint64_t));
            }
        }
        row_epoch_[row] = global_rel_epoch_;
    }

    [[nodiscard]] bool IsRowValid(uint32_t row) const noexcept {
        return row < rows_ && row_epoch_[row] == global_rel_epoch_;
    }

    // Validates row if stale, sets (plane, row, col); returns true on empty -> non-empty transition.
    bool Set(uint32_t plane, uint32_t row, uint32_t col) noexcept {
        if (plane >= kPlanes || row >= rows_ || col >= cols_) return false;
        if (row_epoch_[row] != global_rel_epoch_) {
            ValidateRow(row);
        }
        const bool was_any = RowAnyUnchecked(plane, row);
        const uint32_t w   = col >> 6;
        planes_[plane][static_cast<size_t>(row) * stride_words_ + w] |= (1ULL << (col & 63u));
        row_l0_[plane][static_cast<size_t>(row) * l0_stride_words_ + (w >> 6)] |= (1ULL << (w & 63u));
        return !was_any;
    }

    // Clears (plane, row, col). Returns true if row transitioned from non-empty -> empty.
    bool Clear(uint32_t plane, uint32_t row, uint32_t col) noexcept {
        if (plane >= kPlanes || row >= rows_ || col >= cols_) return false;
        if (row_epoch_[row] != global_rel_epoch_) {
            ValidateRow(row);
            return false;
        }
        const bool was_any = RowAnyUnchecked(plane, row);
        const uint32_t w   = col >> 6;
        uint64_t& word     = planes_[plane][static_cast<size_t>(row) * stride_words_ + w];
        word &= ~(1ULL << (col & 63u));
        if (word == 0ULL) {
            row_l0_[plane][static_cast<size_t>(row) * l0_stride_words_ + (w >> 6)] &= ~(1ULL << (w & 63u));
        }
        return was_any && !RowAnyUnchecked(plane, row);
    }

    // Fast single-bit lookup: returns -1 if out of bounds or row epoch stale, else 0 or 1.
    [[nodiscard]] int32_t QueryFast(uint32_t plane, uint32_t row, uint32_t col) const noexcept {
        if (plane >= kPlanes || row >= rows_ || col >= cols_ || row_epoch_[row] != global_rel_epoch_) {
            return -1;
        }
        const uint64_t word = planes_[plane][static_cast<size_t>(row) * stride_words_ + (col >> 6)];
        return static_cast<int32_t>((word >> (col & 63u)) & 1ULL);
    }

    // Existence predicate (exists b: R^(plane)[row, b] == 1): -1 if stale, 0 or 1 otherwise.
    [[nodiscard]] int32_t RowAny(uint32_t plane, uint32_t row) const noexcept {
        if (plane >= kPlanes || row >= rows_ || row_epoch_[row] != global_rel_epoch_) {
            return -1;
        }
        return RowAnyUnchecked(plane, row) ? 1 : 0;
    }

    // O(1) L0-filtered semi-join existence check between two rows across planes.
    // Returns -1 if either row is stale/out-of-bounds, 0 if disjoint, 1 if intersecting.
    [[nodiscard]] int32_t QueryRowAnd(uint32_t plane_a, uint32_t row_a,
                                      uint32_t plane_b, uint32_t row_b) const noexcept {
        if (plane_a >= kPlanes || plane_b >= kPlanes ||
            row_a >= rows_ || row_b >= rows_ ||
            row_epoch_[row_a] != global_rel_epoch_ ||
            row_epoch_[row_b] != global_rel_epoch_) {
            return -1;
        }
        const uint64_t* l0_a = &row_l0_[plane_a][static_cast<size_t>(row_a) * l0_stride_words_];
        const uint64_t* l0_b = &row_l0_[plane_b][static_cast<size_t>(row_b) * l0_stride_words_];
        const uint64_t* wa   = &planes_[plane_a][static_cast<size_t>(row_a) * stride_words_];
        const uint64_t* wb   = &planes_[plane_b][static_cast<size_t>(row_b) * stride_words_];

        for (uint32_t g = 0u; g < l0_stride_words_; ++g) {
            uint64_t common = l0_a[g] & l0_b[g];
            while (common != 0ULL) {
                const uint32_t w = (g << 6) | kswi_detail::Ctz64(common);
                common &= (common - 1ULL);
                if ((wa[w] & wb[w]) != 0ULL) {
                    return 1;
                }
            }
        }
        return 0;
    }

    // O(1) L0-filtered semi-join existence check between a matrix row and a HierBitset.
    // Returns -1 if row is stale/out-of-bounds, 0 if disjoint, 1 if intersecting.
    [[nodiscard]] int32_t QueryRowAnd(uint32_t plane, uint32_t row,
                                      const HierBitset& filter) const noexcept {
        if (plane >= kPlanes || row >= rows_ || row_epoch_[row] != global_rel_epoch_) {
            return -1;
        }
        const uint32_t l0_limit = (l0_stride_words_ < filter.L0WordCount())
                                      ? l0_stride_words_
                                      : filter.L0WordCount();
        const uint32_t l1_limit = (stride_words_ < filter.L1WordCount())
                                      ? stride_words_
                                      : filter.L1WordCount();
        const uint64_t* l0_r    = &row_l0_[plane][static_cast<size_t>(row) * l0_stride_words_];
        const uint64_t* l0_f    = filter.L0Data();
        const uint64_t* wr      = &planes_[plane][static_cast<size_t>(row) * stride_words_];
        const uint64_t* wf      = filter.L1Data();

        for (uint32_t g = 0u; g < l0_limit; ++g) {
            uint64_t common = l0_r[g] & l0_f[g];
            while (common != 0ULL) {
                const uint32_t w = (g << 6) | kswi_detail::Ctz64(common);
                common &= (common - 1ULL);
                if (w < l1_limit && (wr[w] & wf[w]) != 0ULL) {
                    return 1;
                }
            }
        }
        return 0;
    }

    // Materialize ascending column IDs of (row_a & row_b). Returns -1 if stale, else count.
    [[nodiscard]] int32_t QueryRowAndCollect(uint32_t plane_a, uint32_t row_a,
                                             uint32_t plane_b, uint32_t row_b,
                                             uint32_t* out_cols, uint32_t max_out) const noexcept {
        if (plane_a >= kPlanes || plane_b >= kPlanes ||
            row_a >= rows_ || row_b >= rows_ ||
            row_epoch_[row_a] != global_rel_epoch_ ||
            row_epoch_[row_b] != global_rel_epoch_) {
            return -1;
        }
        const uint64_t* l0_a = &row_l0_[plane_a][static_cast<size_t>(row_a) * l0_stride_words_];
        const uint64_t* l0_b = &row_l0_[plane_b][static_cast<size_t>(row_b) * l0_stride_words_];
        const uint64_t* wa   = &planes_[plane_a][static_cast<size_t>(row_a) * stride_words_];
        const uint64_t* wb   = &planes_[plane_b][static_cast<size_t>(row_b) * stride_words_];

        uint32_t emitted = 0u;
        for (uint32_t g = 0u; g < l0_stride_words_; ++g) {
            uint64_t common = l0_a[g] & l0_b[g];
            while (common != 0ULL) {
                const uint32_t w = (g << 6) | kswi_detail::Ctz64(common);
                common &= (common - 1ULL);
                uint64_t bits = wa[w] & wb[w];
                while (bits != 0ULL) {
                    const uint32_t b = kswi_detail::Ctz64(bits);
                    bits &= (bits - 1ULL);
                    if (emitted < max_out && out_cols != nullptr) {
                        out_cols[emitted] = (w << 6) | b;
                    }
                    ++emitted;
                }
            }
        }
        return static_cast<int32_t>(emitted);
    }

    // Materialize ascending column IDs of (row & filter). Returns -1 if stale, else count.
    [[nodiscard]] int32_t QueryRowAndCollect(uint32_t plane, uint32_t row,
                                             const HierBitset& filter,
                                             uint32_t* out_cols, uint32_t max_out) const noexcept {
        if (plane >= kPlanes || row >= rows_ || row_epoch_[row] != global_rel_epoch_) {
            return -1;
        }
        const uint32_t l0_limit = (l0_stride_words_ < filter.L0WordCount())
                                      ? l0_stride_words_
                                      : filter.L0WordCount();
        const uint32_t l1_limit = (stride_words_ < filter.L1WordCount())
                                      ? stride_words_
                                      : filter.L1WordCount();
        const uint64_t* l0_r    = &row_l0_[plane][static_cast<size_t>(row) * l0_stride_words_];
        const uint64_t* l0_f    = filter.L0Data();
        const uint64_t* wr      = &planes_[plane][static_cast<size_t>(row) * stride_words_];
        const uint64_t* wf      = filter.L1Data();

        uint32_t emitted = 0u;
        for (uint32_t g = 0u; g < l0_limit; ++g) {
            uint64_t common = l0_r[g] & l0_f[g];
            while (common != 0ULL) {
                const uint32_t w = (g << 6) | kswi_detail::Ctz64(common);
                common &= (common - 1ULL);
                if (w >= l1_limit) continue;
                uint64_t bits = wr[w] & wf[w];
                while (bits != 0ULL) {
                    const uint32_t b = kswi_detail::Ctz64(bits);
                    bits &= (bits - 1ULL);
                    if (emitted < max_out && out_cols != nullptr) {
                        out_cols[emitted] = (w << 6) | b;
                    }
                    ++emitted;
                }
            }
        }
        return static_cast<int32_t>(emitted);
    }

    [[nodiscard]] uint32_t Rows() const noexcept { return rows_; }
    [[nodiscard]] uint32_t Cols() const noexcept { return cols_; }
    [[nodiscard]] uint32_t StrideWords() const noexcept { return stride_words_; }
    [[nodiscard]] uint32_t L0StrideWords() const noexcept { return l0_stride_words_; }
    [[nodiscard]] uint64_t GlobalRelEpoch() const noexcept { return global_rel_epoch_; }
    [[nodiscard]] uint64_t TopologyEpoch() const noexcept { return topology_epoch_; }
    [[nodiscard]] uint64_t RowEpoch(uint32_t row) const noexcept {
        return (row < rows_) ? row_epoch_[row] : 0ULL;
    }

private:
    [[nodiscard]] bool RowAnyUnchecked(uint32_t plane, uint32_t row) const noexcept {
        const uint64_t* l0 = &row_l0_[plane][static_cast<size_t>(row) * l0_stride_words_];
        for (uint32_t g = 0u; g < l0_stride_words_; ++g) {
            if (l0[g] != 0ULL) return true;
        }
        return false;
    }

    std::vector<uint64_t> planes_[kPlanes];
    std::vector<uint64_t> row_l0_[kPlanes];
    std::vector<uint64_t> row_epoch_;
    uint64_t              global_rel_epoch_ = 1ULL;
    uint64_t              topology_epoch_   = 0ULL;
    uint32_t              rows_             = 0u;
    uint32_t              cols_             = 0u;
    uint32_t              stride_words_     = 0u;
    uint32_t              l0_stride_words_  = 0u;
};

class alignas(8) DynamicEpochCSR {
public:
    static constexpr uint8_t kOpAdd            = 0u;
    static constexpr uint8_t kOpDel            = 1u;
    static constexpr uint8_t kFlagHyperlane    = 1u << 0;
    static constexpr uint8_t kFlagWormhole     = 1u << 1;
    static constexpr uint8_t kFlagGateway      = 1u << 2;
    static constexpr uint8_t kFlagTombstone    = 1u << 7;

    struct alignas(8) DeltaEdge {
        uint32_t u     = 0u;
        uint32_t v     = 0u;
        uint8_t  flags = 0u;
        uint8_t  op    = kOpAdd;
        uint16_t pad   = 0u;
        uint64_t epoch = 0ULL;
    };
    static_assert(sizeof(DeltaEdge) == 24u && alignof(DeltaEdge) == 8u,
                  "DeltaEdge must be 24 bytes with 8-byte alignment");

    struct BaseEdge {
        uint32_t u     = 0u;
        uint32_t v     = 0u;
        uint8_t  flags = kFlagHyperlane;
        uint8_t  pad[3]{};
    };
    static_assert(sizeof(BaseEdge) == 12u && alignof(BaseEdge) == 4u,
                  "BaseEdge must be 12 bytes with 4-byte alignment");

    DynamicEpochCSR() = default;

    void SetCompactThreshold(uint32_t thresh) noexcept {
        compact_thresh_ = (thresh == 0u) ? 64u : thresh;
    }

    // Build sorted immutable base CSR from directed edges (deduplicating (u,v)).
    void BuildBase(uint32_t num_nodes, const std::vector<BaseEdge>& edges) {
        num_nodes_ = num_nodes;
        row_ptr_.assign(static_cast<size_t>(num_nodes_) + 1u, 0u);
        col_idx_.clear();
        edge_flags_.clear();
        delta_buf_.clear();

        const size_t bit_words = (num_nodes_ == 0u) ? 0u : (((num_nodes_ - 1u) >> 6) + 1u);
        has_delta_bits_.assign(bit_words, 0ULL);
        ts_flags_.assign(num_nodes_, 0u);
        ts_epoch_ = 1u;
        ++topology_epoch_;

        std::vector<BaseEdge> sorted;
        sorted.reserve(edges.size());
        for (const auto& e : edges) {
            if (e.u < num_nodes_ && e.v < num_nodes_) {
                sorted.push_back(e);
            }
        }
        std::stable_sort(sorted.begin(), sorted.end(), [](const BaseEdge& a, const BaseEdge& b) noexcept {
            if (a.u != b.u) return a.u < b.u;
            return a.v < b.v;
        });

        std::vector<BaseEdge> unique_edges;
        unique_edges.reserve(sorted.size());
        for (const auto& e : sorted) {
            if (!unique_edges.empty() && unique_edges.back().u == e.u && unique_edges.back().v == e.v) {
                unique_edges.back().flags = e.flags;
            } else {
                unique_edges.push_back(e);
            }
        }

        for (const auto& e : unique_edges) {
            ++row_ptr_[static_cast<size_t>(e.u) + 1u];
        }
        for (uint32_t u = 0u; u < num_nodes_; ++u) {
            row_ptr_[static_cast<size_t>(u) + 1u] += row_ptr_[u];
        }

        col_idx_.resize(unique_edges.size());
        edge_flags_.resize(unique_edges.size());
        std::vector<uint32_t> write_pos = row_ptr_;
        for (const auto& e : unique_edges) {
            const uint32_t pos = write_pos[e.u]++;
            col_idx_[pos]      = e.v;
            edge_flags_[pos]   = static_cast<uint8_t>(e.flags & ~kFlagTombstone);
        }
    }

    // Grow node capacity dynamically without touching existing base CSR edges.
    void EnsureNodeCount(uint32_t new_num_nodes) {
        if (new_num_nodes <= num_nodes_) return;
        const uint32_t total_edges = row_ptr_.empty() ? 0u : row_ptr_.back();
        row_ptr_.resize(static_cast<size_t>(new_num_nodes) + 1u, total_edges);
        const size_t bit_words = (((new_num_nodes - 1u) >> 6) + 1u);
        has_delta_bits_.resize(bit_words, 0ULL);
        ts_flags_.resize(new_num_nodes, 0u);
        num_nodes_ = new_num_nodes;
        ++topology_epoch_;
    }

    // O(1) epoch-stamped edge insertion into delta overlay.
    void AddEdge(uint32_t u, uint32_t v, uint8_t flags = kFlagHyperlane, bool auto_compact = true) {
        if (u >= num_nodes_ || v >= num_nodes_) {
            EnsureNodeCount(((u > v) ? u : v) + 1u);
        }
        ++topology_epoch_;
        delta_buf_.push_back(DeltaEdge{
            u, v, static_cast<uint8_t>(flags & ~kFlagTombstone), kOpAdd, 0u, topology_epoch_
        });
        has_delta_bits_[u >> 6] |= (1ULL << (u & 63u));
        if (auto_compact && delta_buf_.size() >= compact_thresh_) {
            Compact();
        }
    }

    // O(1) epoch-stamped edge removal into delta overlay.
    void RemoveEdge(uint32_t u, uint32_t v, bool auto_compact = true) {
        if (u >= num_nodes_ || v >= num_nodes_) return;
        ++topology_epoch_;
        delta_buf_.push_back(DeltaEdge{u, v, kFlagTombstone, kOpDel, 0u, topology_epoch_});
        has_delta_bits_[u >> 6] |= (1ULL << (u & 63u));
        if (auto_compact && delta_buf_.size() >= compact_thresh_) {
            Compact();
        }
    }

    [[nodiscard]] bool HasDelta(uint32_t u) const noexcept {
        if (u >= num_nodes_) return false;
        return ((has_delta_bits_[u >> 6] >> (u & 63u)) & 1ULL) != 0ULL;
    }

    // Deterministic strictly ascending neighbor iteration.
    // Fast path (HasDelta(u) == false): zero-copy direct slice scan of base CSR.
    // Fn signature: void(uint32_t v, uint8_t flags)
    template <typename Fn>
    void ForEachNeighbor(uint32_t u, Fn&& fn) const {
        if (u >= num_nodes_) return;
        const uint32_t beg = row_ptr_[u];
        const uint32_t end = row_ptr_[static_cast<size_t>(u) + 1u];

        if (!HasDelta(u)) {
            for (uint32_t e = beg; e < end; ++e) {
                if ((edge_flags_[e] & kFlagTombstone) == 0u) {
                    fn(col_idx_[e], edge_flags_[e]);
                }
            }
            return;
        }

        // Collect deltas for u, keeping highest-epoch op per distinct v in ascending v order.
        std::vector<DeltaEdge> local;
        for (const auto& d : delta_buf_) {
            if (d.u == u) {
                local.push_back(d);
            }
        }
        std::sort(local.begin(), local.end(), [](const DeltaEdge& a, const DeltaEdge& b) noexcept {
            if (a.v != b.v) return a.v < b.v;
            return a.epoch < b.epoch;
        });

        size_t collapsed = 0u;
        for (size_t i = 0u; i < local.size(); ++i) {
            if (collapsed > 0u && local[collapsed - 1u].v == local[i].v) {
                local[collapsed - 1u] = local[i]; // higher epoch overwrites earlier op
            } else {
                local[collapsed++] = local[i];
            }
        }
        local.resize(collapsed);

        uint32_t bi = beg;
        size_t   di = 0u;
        while (bi < end && di < local.size()) {
            const uint32_t bv = col_idx_[bi];
            const uint32_t dv = local[di].v;
            if (bv < dv) {
                if ((edge_flags_[bi] & kFlagTombstone) == 0u) {
                    fn(bv, edge_flags_[bi]);
                }
                ++bi;
            } else if (dv < bv) {
                if (local[di].op == kOpAdd) {
                    fn(dv, local[di].flags);
                }
                ++di;
            } else {
                // Delta overrides base edge
                if (local[di].op == kOpAdd) {
                    fn(dv, local[di].flags);
                }
                ++bi;
                ++di;
            }
        }
        while (bi < end) {
            if ((edge_flags_[bi] & kFlagTombstone) == 0u) {
                fn(col_idx_[bi], edge_flags_[bi]);
            }
            ++bi;
        }
        while (di < local.size()) {
            if (local[di].op == kOpAdd) {
                fn(local[di].v, local[di].flags);
            }
            ++di;
        }
    }

    // Deterministic compaction of all pending DeltaEdges into the immutable base CSR.
    void Compact() {
        if (delta_buf_.empty()) return;

        std::vector<uint32_t> new_row_ptr(static_cast<size_t>(num_nodes_) + 1u, 0u);
        std::vector<uint32_t> new_col_idx;
        std::vector<uint8_t>  new_edge_flags;
        new_col_idx.reserve(col_idx_.size() + delta_buf_.size());
        new_edge_flags.reserve(edge_flags_.size() + delta_buf_.size());

        for (uint32_t u = 0u; u < num_nodes_; ++u) {
            new_row_ptr[u] = static_cast<uint32_t>(new_col_idx.size());
            ForEachNeighbor(u, [&](uint32_t v, uint8_t f) {
                new_col_idx.push_back(v);
                new_edge_flags.push_back(f);
            });
        }
        new_row_ptr[num_nodes_] = static_cast<uint32_t>(new_col_idx.size());

        row_ptr_.swap(new_row_ptr);
        col_idx_.swap(new_col_idx);
        edge_flags_.swap(new_edge_flags);
        delta_buf_.clear();
        if (!has_delta_bits_.empty()) {
            std::memset(has_delta_bits_.data(), 0, has_delta_bits_.size() * sizeof(uint64_t));
        }
    }

    // O(1)-clear timestamp visit flags for BFS/DFS traversals
    void BeginVisitEpoch() noexcept {
        ++ts_epoch_;
        if (ts_epoch_ == 0u) {
            if (!ts_flags_.empty()) {
                std::memset(ts_flags_.data(), 0, ts_flags_.size() * sizeof(uint32_t));
            }
            ts_epoch_ = 1u;
        }
    }

    void MarkVisited(uint32_t u) noexcept {
        if (u < num_nodes_) ts_flags_[u] = ts_epoch_;
    }

    [[nodiscard]] bool IsVisited(uint32_t u) const noexcept {
        return u < num_nodes_ && ts_flags_[u] == ts_epoch_;
    }

    [[nodiscard]] uint32_t NumNodes() const noexcept { return num_nodes_; }
    [[nodiscard]] uint32_t BaseEdgeCount() const noexcept { return static_cast<uint32_t>(col_idx_.size()); }
    [[nodiscard]] uint32_t DeltaCount() const noexcept { return static_cast<uint32_t>(delta_buf_.size()); }
    [[nodiscard]] uint64_t TopologyEpoch() const noexcept { return topology_epoch_; }

private:
    uint64_t               topology_epoch_ = 1ULL;
    uint32_t               num_nodes_      = 0u;
    uint32_t               compact_thresh_ = 64u;
    uint32_t               ts_epoch_       = 1u;
    std::vector<uint32_t>  row_ptr_;
    std::vector<uint32_t>  col_idx_;
    std::vector<uint8_t>   edge_flags_;
    std::vector<DeltaEdge> delta_buf_;
    std::vector<uint64_t>  has_delta_bits_;
    std::vector<uint32_t>  ts_flags_;
};

static constexpr uint32_t kKswiInvalidSlot = 0xFFFFFFFFu;
static constexpr uint16_t kKswiInvalidWit  = 0xFFFFu;

struct alignas(8) KswiRuleBlockStateV2 {
    static constexpr uint8_t kTierL0Global   = 0u;
    static constexpr uint8_t kTierL1Region16 = 1u;
    static constexpr uint8_t kTierL2Tile64   = 2u;

    static constexpr uint8_t kFlagSleepBool  = 1u << 0;
    static constexpr uint8_t kFlagSleepNum   = 1u << 1;
    static constexpr uint8_t kFlagDegraded   = 1u << 2;
    static constexpr uint8_t kFlagRelBridge  = 1u << 3;

    uint64_t fired_mask        = 0ULL;             // +0  (8 B): fired 64-entity bitmask
    uint64_t hot_mask          = 0ULL;             // +8  (8 B): 2x hysteresis peeled outliers H
    int64_t  bulk_slack        = 0LL;              // +16 (8 B): masked minimax slack s of B \ H
    uint32_t cur_epoch         = 1u;               // +24 (4 B): monotone lazy alarm epoch
    uint32_t rule_id           = 0u;               // +28 (4 B)
    uint32_t tile_id           = 0u;               // +32 (4 B): L0=0 / L1=region_id / L2=tile_id
    uint32_t hot_list_slot     = kKswiInvalidSlot; // +36 (4 B): O(1) hot-peel table slot
    int16_t  dom_cond          = -1;               // +40 (2 B): >=0 dominant single cond; -1 multi
    uint16_t bool_witness_a    = kKswiInvalidWit;  // +42 (2 B): primary SAT watched literal
    uint16_t bool_witness_b    = kKswiInvalidWit;  // +44 (2 B): secondary SAT watched literal
    uint8_t  tier              = kTierL0Global;    // +46 (1 B): 0=L0, 1=L1 16-Tile, 2=L2 64-Tile
    uint8_t  flags             = 0u;               // +47 (1 B): kFlag*
    uint64_t last_alarm_clock  = 0ULL;             // +48 (8 B): drift clock at horizon arming
    uint32_t watcher_list_head = kKswiInvalidSlot; // +56 (4 B): intrusive arena watcher list head
    uint16_t bloom_group_id    = 0u;               // +60 (2 B): high-cardinality bloom group ID
    uint16_t split_child_cnt   = 0u;               // +62 (2 B): L0/L1 lazy split child count

    // Check whether the kinetic drift clock is still strictly inside the safe slack horizon.
    [[nodiscard]] bool IsKineticSafe(uint64_t current_drift_clock) const noexcept {
        if ((flags & kFlagDegraded) != 0u || (flags & kFlagSleepNum) == 0u || bulk_slack <= 0LL) {
            return false;
        }
        if (current_drift_clock < last_alarm_clock) {
            return false;
        }
        const uint64_t elapsed = current_drift_clock - last_alarm_clock;
        return elapsed < static_cast<uint64_t>(bulk_slack);
    }

    // Arm a new kinetic sleep horizon for the bulk set B \ H.
    void ArmKineticHorizon(int64_t new_bulk_slack, uint64_t current_drift_clock,
                           int16_t dominant_cond = -1) noexcept {
        bulk_slack       = new_bulk_slack;
        last_alarm_clock = current_drift_clock;
        dom_cond         = dominant_cond;
        ++cur_epoch;
        if (new_bulk_slack > 0LL && (flags & kFlagDegraded) == 0u) {
            flags |= kFlagSleepNum;
        } else {
            flags &= static_cast<uint8_t>(~kFlagSleepNum);
        }
    }

    [[nodiscard]] bool CanLazySplit() const noexcept {
        return tier < kTierL2Tile64;
    }

    // Compute child count for next 3-level lazy split step:
    //   L0 Global       -> L1 16-Tile Regions (ceil(total_tiles / 16))
    //   L1 16-Tile Reg  -> L2 64-Entity Tiles (up to 16 tiles in this region)
    [[nodiscard]] uint16_t ComputeSplitChildCount(uint32_t total_tiles) const noexcept {
        if (tier == kTierL0Global) {
            const uint32_t regions = (total_tiles + 15u) >> 4;
            return static_cast<uint16_t>((regions > 0xFFFFu) ? 0xFFFFu : regions);
        }
        if (tier == kTierL1Region16) {
            const uint32_t first_tile = tile_id << 4;
            if (first_tile >= total_tiles) return 0u;
            const uint32_t rem = total_tiles - first_tile;
            return static_cast<uint16_t>((rem > 16u) ? 16u : rem);
        }
        return 0u;
    }

    // Record lazy split transition from L0 -> L1 or L1 -> L2, returning child tier.
    bool BeginLazySplit(uint32_t total_tiles, uint8_t& out_child_tier, uint16_t& out_child_cnt) noexcept {
        if (!CanLazySplit()) {
            out_child_tier = tier;
            out_child_cnt  = 0u;
            return false;
        }
        out_child_tier  = static_cast<uint8_t>(tier + 1u);
        out_child_cnt   = ComputeSplitChildCount(total_tiles);
        split_child_cnt = out_child_cnt;
        flags &= static_cast<uint8_t>(~kFlagSleepNum);
        ++cur_epoch;
        return out_child_cnt > 0u;
    }
};
static_assert(sizeof(KswiRuleBlockStateV2) == 64u && alignof(KswiRuleBlockStateV2) == 8u,
              "KswiRuleBlockStateV2 must be 64 bytes with 8-byte alignment");

} // namespace eng::algo
