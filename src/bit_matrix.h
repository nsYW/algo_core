#pragma once
// -----------------------------------------------------------------------------
// algo_core: BitMatrix — compact L1-resident N x M bitset matrix with epoch stamping.
// Ideal for country diplomacy matrices (IsAtWar/HasAccess) and per-empire passability.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace eng::algo {

class BitMatrix {
public:
    BitMatrix() = default;

    BitMatrix(size_t rows, size_t cols) { Resize(rows, cols); }

    void Resize(size_t rows, size_t cols) {
        const size_t wpr = (cols == 0u) ? 0u : (((cols - 1u) >> 6) + 1u);
        if (rows > 0u && wpr > (std::numeric_limits<size_t>::max)() / rows) {
            throw std::length_error("BitMatrix::Resize dimensions overflow");
        }
        words_.assign(rows * wpr, 0ULL);
        rows_          = rows;
        cols_          = cols;
        words_per_row_ = wpr;
    }

    void ClearAll() noexcept {
        if (!words_.empty()) {
            std::memset(words_.data(), 0, words_.size() * sizeof(uint64_t));
        }
    }

    void ClearRow(size_t row) noexcept {
        if (row < rows_ && words_per_row_ > 0u) {
            std::memset(&words_[row * words_per_row_], 0, words_per_row_ * sizeof(uint64_t));
        }
    }

    void Set(size_t row, size_t col) noexcept {
        if (row < rows_ && col < cols_) {
            words_[row * words_per_row_ + (col >> 6)] |= (1ULL << (col & 63u));
        }
    }

    void Clear(size_t row, size_t col) noexcept {
        if (row < rows_ && col < cols_) {
            words_[row * words_per_row_ + (col >> 6)] &= ~(1ULL << (col & 63u));
        }
    }

    void SetSymmetric(size_t a, size_t b) noexcept {
        Set(a, b);
        Set(b, a);
    }

    void ClearSymmetric(size_t a, size_t b) noexcept {
        Clear(a, b);
        Clear(b, a);
    }

    [[nodiscard]] bool Test(size_t row, size_t col) const noexcept {
        if (row >= rows_ || col >= cols_) return false;
        return ((words_[row * words_per_row_ + (col >> 6)] >> (col & 63u)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] bool TestUnchecked(size_t row, size_t col) const noexcept {
        return ((words_[row * words_per_row_ + (col >> 6)] >> (col & 63u)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] const uint64_t* RowWords(size_t row) const noexcept {
        return (row < rows_ && words_per_row_ > 0u) ? &words_[row * words_per_row_] : nullptr;
    }

    [[nodiscard]] uint64_t* RowWords(size_t row) noexcept {
        return (row < rows_ && words_per_row_ > 0u) ? &words_[row * words_per_row_] : nullptr;
    }

    [[nodiscard]] size_t Rows() const noexcept { return rows_; }
    [[nodiscard]] size_t Cols() const noexcept { return cols_; }
    [[nodiscard]] size_t WordsPerRow() const noexcept { return words_per_row_; }
    [[nodiscard]] size_t ByteSize() const noexcept { return words_.size() * sizeof(uint64_t); }

    void SetEpoch(uint64_t epoch) noexcept { epoch_ = epoch; }
    [[nodiscard]] uint64_t Epoch() const noexcept { return epoch_; }

private:
    size_t                rows_          = 0;
    size_t                cols_          = 0;
    size_t                words_per_row_ = 0;
    uint64_t              epoch_         = 0;
    std::vector<uint64_t> words_;
};

} // namespace eng::algo
