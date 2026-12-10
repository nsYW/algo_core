#pragma once

#include "interval_bound_pruner.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace algo_core {

template <typename ScoreT = int64_t, typename IdT = uint32_t>
class TopKBoundPruner {
    static_assert(std::is_arithmetic_v<ScoreT>, "ScoreT must be an arithmetic type");
    static_assert(std::is_integral_v<IdT>, "IdT must be an integral type");

public:
    struct Entry {
        ScoreT score{};
        IdT    id{};
    };

    explicit TopKBoundPruner(size_t k = 1u) : k_(k) {
        if (k_ > 0u) heap_.reserve(k_);
    }

    void Reset(size_t new_k) {
        k_ = new_k;
        heap_.clear();
        if (k_ > heap_.capacity()) heap_.reserve(k_);
    }

    void Clear() noexcept {
        heap_.clear();
    }

    [[nodiscard]] __forceinline size_t CapacityK() const noexcept { return k_; }
    [[nodiscard]] __forceinline size_t Size() const noexcept { return heap_.size(); }
    [[nodiscard]] __forceinline bool HasThreshold() const noexcept { return k_ > 0u && heap_.size() >= k_; }

    [[nodiscard]] __forceinline ScoreT Threshold() const noexcept {
        if (!HasThreshold()) return (std::numeric_limits<ScoreT>::lowest)();
        return heap_[0].score;
    }

    [[nodiscard]] __forceinline IdT ThresholdId() const noexcept {
        if (!HasThreshold()) return (std::numeric_limits<IdT>::max)();
        return heap_[0].id;
    }

    // Prunes only when cheap_score + max_remaining_bonus < tau_k strictly (smaller id wins ties).
    [[nodiscard]] __forceinline bool CanPrune(ScoreT cheap_score,
                                              ScoreT max_remaining_bonus) const noexcept {
        if (k_ == 0u) return true;
        if (heap_.size() < k_) return false;
        return CompareSumToThreshold(cheap_score, max_remaining_bonus, heap_[0].score) < 0;
    }

    // Also prunes ties when cheap_score + max_remaining_bonus == tau_k and id >= heap_[0].id.
    [[nodiscard]] __forceinline bool CanPrune(IdT id,
                                              ScoreT cheap_score,
                                              ScoreT max_remaining_bonus) const noexcept {
        if (k_ == 0u) return true;
        if (heap_.size() < k_) return false;
        const int cmp = CompareSumToThreshold(cheap_score, max_remaining_bonus, heap_[0].score);
        if (cmp < 0) return true;
        if (cmp == 0) return id >= heap_[0].id;
        return false;
    }

    // Inserts an exact evaluated candidate. Returns true if it entered the top-K set.
    bool InsertExact(IdT id, ScoreT exact_score) {
        if (k_ == 0u) return false;
        if constexpr (std::is_floating_point_v<ScoreT>) {
            if (std::isnan(exact_score)) return false;
        }
        const Entry cand{exact_score, id};
        if (heap_.size() < k_) {
            heap_.push_back(cand);
            SiftUp(heap_.size() - 1u);
            return true;
        }
        if (IsBetter(cand, heap_[0])) {
            heap_[0] = cand;
            SiftDown(0u);
            return true;
        }
        return false;
    }

    template <typename ExactScoreFn>
    bool TryEvaluate(IdT id,
                     ScoreT cheap_score,
                     ScoreT max_remaining_bonus,
                     ExactScoreFn&& exact_score_fn) {
        if (CanPrune(id, cheap_score, max_remaining_bonus)) {
            return false;
        }
        return InsertExact(id, static_cast<ScoreT>(exact_score_fn()));
    }

    // Returns top-K entries sorted deterministically: descending score, ascending id on ties.
    void ExtractSorted(std::vector<Entry>& out) const {
        out = heap_;
        std::sort(out.begin(), out.end(), [](const Entry& a, const Entry& b) noexcept {
            return IsBetter(a, b);
        });
    }

    [[nodiscard]] std::vector<Entry> ExtractSorted() const {
        std::vector<Entry> out;
        ExtractSorted(out);
        return out;
    }

private:
    // Strict weak ordering: true iff a ranks strictly higher than b in top-K.
    [[nodiscard]] static __forceinline bool IsBetter(const Entry& a, const Entry& b) noexcept {
        if (a.score != b.score) return a.score > b.score;
        return a.id < b.id;
    }

    // Min-heap ordering: root is the WORST entry currently in top-K.
    [[nodiscard]] static __forceinline bool IsWorse(const Entry& a, const Entry& b) noexcept {
        return IsBetter(b, a);
    }

    // Returns -1 if (a + b) < tau, 0 if (a + b) == tau, +1 if (a + b) > tau (or indeterminate/NaN).
    [[nodiscard]] static __forceinline int CompareSumToThreshold(ScoreT a,
                                                                 ScoreT b,
                                                                 ScoreT tau) noexcept {
        if constexpr (std::is_integral_v<ScoreT> && std::is_signed_v<ScoreT>) {
            const ::algo::WideInt128 sum = ::algo::WideInt128::Add(static_cast<int64_t>(a),
                                                                   static_cast<int64_t>(b));
            const ::algo::WideInt128 t   = ::algo::WideInt128::FromInt64(static_cast<int64_t>(tau));
            if (sum < t) return -1;
            if (sum == t) return 0;
            return 1;
        } else if constexpr (std::is_integral_v<ScoreT> && std::is_unsigned_v<ScoreT>) {
            const uint64_t ua = static_cast<uint64_t>(a);
            const uint64_t ub = static_cast<uint64_t>(b);
            const uint64_t ut = static_cast<uint64_t>(tau);
            const uint64_t s  = ua + ub;
            if (s < ua) return 1; // 64-bit carry => sum > UINT64_MAX >= ut
            if (s < ut) return -1;
            if (s == ut) return 0;
            return 1;
        } else {
            if (std::isnan(a) || std::isnan(b) || std::isnan(tau)) return 1; // Fail-safe: never prune
            const double sum = static_cast<double>(a) + static_cast<double>(b);
            const double t   = static_cast<double>(tau);
            if (std::isnan(sum)) return 1;
            if (sum < t) return -1;
            if (sum == t) return 0;
            return 1;
        }
    }

    void SiftUp(size_t idx) noexcept {
        while (idx > 0u) {
            const size_t parent = (idx - 1u) >> 1;
            if (IsWorse(heap_[idx], heap_[parent])) {
                std::swap(heap_[idx], heap_[parent]);
                idx = parent;
            } else {
                break;
            }
        }
    }

    void SiftDown(size_t idx) noexcept {
        const size_t n = heap_.size();
        for (;;) {
            const size_t left  = (idx << 1) + 1u;
            const size_t right = left + 1u;
            size_t worst = idx;
            if (left < n && IsWorse(heap_[left], heap_[worst])) {
                worst = left;
            }
            if (right < n && IsWorse(heap_[right], heap_[worst])) {
                worst = right;
            }
            if (worst == idx) break;
            std::swap(heap_[idx], heap_[worst]);
            idx = worst;
        }
    }

    size_t             k_ = 1u;
    std::vector<Entry> heap_;
};

} // namespace algo_core

namespace eng::algo {
using ::algo_core::TopKBoundPruner;
} // namespace eng::algo
