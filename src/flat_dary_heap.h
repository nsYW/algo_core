#pragma once
#include "algo_bit_ops.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace eng::algo {

template<class Entry, auto Higher, typename Index = size_t>
struct RightTieBinaryHeap {
    static ALGO_CORE_FORCEINLINE void SiftUpSwap(Entry* data, Index pos) noexcept {
        while (pos > 0) {
            const Index parent = (pos - 1) >> 1;
            if (Higher(data[parent], data[pos])) break;
            const Entry tmp = data[parent];
            data[parent] = data[pos];
            data[pos] = tmp;
            pos = parent;
        }
    }

    static ALGO_CORE_FORCEINLINE void PushSwap(std::vector<Entry>& h, Entry item) {
        const Index pos = static_cast<Index>(h.size());
        h.push_back(std::move(item));
        SiftUpSwap(h.data(), pos);
    }

    static ALGO_CORE_FORCEINLINE void PushHole(std::vector<Entry>& h, const Entry& item) {
        Index pos = static_cast<Index>(h.size());
        h.push_back(item);
        Entry* const data = h.data();
        while (pos > 0) {
            const Index parent = (pos - 1) >> 1;
            if (Higher(data[parent], item)) break;
            data[pos] = data[parent];
            pos = parent;
        }
        data[pos] = item;
    }

private:
    template<bool Swap>
    static ALGO_CORE_FORCEINLINE void Promote(Entry* data, Index pos, Index child) noexcept {
        if constexpr (Swap) {
            const Entry tmp = data[pos];
            data[pos] = data[child];
            data[child] = tmp;
        } else {
            data[pos] = data[child];
        }
    }

    template<bool Swap>
    static ALGO_CORE_FORCEINLINE void SiftDown(Entry* data, Index size, const Entry& tail) noexcept {
        Index pos = 0;
        for (;;) {
            const Index left = (pos << 1) + 1;
            if (left >= size) break;
            const Index right = left + 1;
            const Entry& current = Swap ? data[pos] : tail;
            if (right < size) {
                if (Higher(current, data[left]) && Higher(current, data[right])) break;
                const Index best = Higher(data[left], data[right]) ? left : right;
                Promote<Swap>(data, pos, best);
                pos = best;
            } else {
                if (!Higher(current, data[left])) {
                    Promote<Swap>(data, pos, left);
                    pos = left;
                }
                break;
            }
        }
        if constexpr (!Swap) data[pos] = tail;
    }

public:
    static ALGO_CORE_FORCEINLINE void SiftDownHole(Entry* data, Index size, const Entry& tail) noexcept {
        SiftDown<false>(data, size, tail);
    }

    [[nodiscard]] static ALGO_CORE_FORCEINLINE Entry PopSwap(std::vector<Entry>& h) noexcept {
        Entry* const data = h.data();
        const Entry top = data[0];
        const Index last = static_cast<Index>(h.size()) - 1;
        if (last <= 0) {
            h.clear();
            return top;
        }
        data[0] = data[last];
        h.pop_back();
        SiftDown<true>(data, last, data[0]);
        return top;
    }

    [[nodiscard]] static ALGO_CORE_FORCEINLINE Entry PopHole(std::vector<Entry>& h) noexcept {
        Entry* const data = h.data();
        const Entry top = data[0];
        const Index last = static_cast<Index>(h.size()) - 1;
        if (last == 0) {
            h.pop_back();
            return top;
        }
        const Entry tail = data[last];
        h.pop_back();
        SiftDownHole(data, last, tail);
        return top;
    }
};

template <typename KeyT, typename ValT, size_t D = 4>
class FlatDaryHeap {
    static_assert(D >= 2 && D <= 16, "FlatDaryHeap arity D must be in [2, 16]");

public:
    struct Entry {
        KeyT key{};
        ValT val{};
    };

    FlatDaryHeap() = default;
    explicit FlatDaryHeap(size_t reserve_cap) { data_.reserve(reserve_cap); }

    void Reserve(size_t cap) { data_.reserve(cap); }
    void Clear() noexcept { data_.clear(); }
    [[nodiscard]] bool Empty() const noexcept { return data_.empty(); }
    [[nodiscard]] size_t Size() const noexcept { return data_.size(); }
    [[nodiscard]] const Entry& Top() const noexcept { return data_[0]; }

    void Push(KeyT key, ValT val) {
        size_t idx = data_.size();
        data_.push_back(Entry{std::move(key), std::move(val)});
        if (idx == 0u) return;
        size_t parent = (idx - 1u) / D;
        if (!(data_[idx].key < data_[parent].key)) return;
        Entry item = std::move(data_[idx]);
        do {
            data_[idx] = std::move(data_[parent]);
            idx = parent;
            if (idx == 0u) break;
            parent = (idx - 1u) / D;
        } while (item.key < data_[parent].key);
        data_[idx] = std::move(item);
    }

    Entry Pop() noexcept(std::is_nothrow_move_constructible_v<Entry> &&
                         std::is_nothrow_move_assignable_v<Entry> &&
                         std::is_nothrow_default_constructible_v<Entry>) {
        if (data_.empty()) return Entry{};
        Entry out = std::move(data_[0]);
        const size_t n = data_.size() - 1u;
        if (n == 0u) {
            data_.pop_back();
            return out;
        }
        Entry last = std::move(data_[n]);
        data_.pop_back();

        size_t idx = 0u;
        for (;;) {
            const size_t first_child = idx * D + 1u;
            if (first_child >= n) break;

            size_t best = first_child;
            const size_t end_child = (first_child + D < n) ? (first_child + D) : n;
            for (size_t c = first_child + 1u; c < end_child; ++c) {
                if (data_[c].key < data_[best].key) {
                    best = c;
                }
            }
            if (!(data_[best].key < last.key)) break;
            data_[idx] = std::move(data_[best]);
            idx = best;
        }
        data_[idx] = std::move(last);
        return out;
    }

private:
    std::vector<Entry> data_;
};

template <typename T>
class EpochArray {
public:
    EpochArray() = default;
    explicit EpochArray(size_t n) { Resize(n); }

    void Resize(size_t n) {
        epochs_.assign(n, 0u);
        values_.resize(n);
        cur_epoch_ = 1u;
    }

    [[nodiscard]] size_t Size() const noexcept { return values_.size(); }

    void BeginEpoch() noexcept {
        ++cur_epoch_;
        if (cur_epoch_ == 0u) {
            if (!epochs_.empty()) {
                std::memset(epochs_.data(), 0, epochs_.size() * sizeof(uint32_t));
            }
            cur_epoch_ = 1u;
        }
    }

    [[nodiscard]] bool Has(size_t idx) const noexcept {
        return idx < epochs_.size() && epochs_[idx] == cur_epoch_;
    }

    [[nodiscard]] const T& GetOr(size_t idx, const T& fallback) const noexcept {
        return Has(idx) ? values_[idx] : fallback;
    }

    [[nodiscard]] const T& GetUnchecked(size_t idx) const noexcept {
        return values_[idx];
    }

    void Set(size_t idx, const T& val) noexcept {
        if (idx < epochs_.size()) {
            epochs_[idx] = cur_epoch_;
            values_[idx] = val;
        }
    }

    bool RelaxMin(size_t idx, const T& cand) noexcept {
        if (idx >= epochs_.size()) return false;
        if (epochs_[idx] != cur_epoch_ || cand < values_[idx]) {
            epochs_[idx] = cur_epoch_;
            values_[idx] = cand;
            return true;
        }
        return false;
    }

    [[nodiscard]] uint32_t CurrentEpoch() const noexcept { return cur_epoch_; }

private:
    std::vector<uint32_t> epochs_;
    std::vector<T>        values_;
    uint32_t              cur_epoch_ = 1u;
};

template <typename KeyT, typename IdT = uint32_t>
class Indexed4AryHeap {
public:
    struct Entry {
        KeyT key{};
        IdT  id{};
    };

    Indexed4AryHeap() = default;
    explicit Indexed4AryHeap(size_t max_id) { ResizeIndex(max_id); }

    void ResizeIndex(size_t max_id) {
        if (pos_.size() < max_id) {
            pos_.resize(max_id, 0u);
            epochs_.resize(max_id, 0u);
        }
    }

    void ReserveHeap(size_t cap) { data_.reserve(cap); }

    void BeginEpoch() noexcept {
        data_.clear();
        ++cur_epoch_;
        if (cur_epoch_ == 0u) {
            if (!epochs_.empty()) {
                std::memset(epochs_.data(), 0, epochs_.size() * sizeof(uint32_t));
            }
            cur_epoch_ = 1u;
        }
    }

    [[nodiscard]] bool Empty() const noexcept { return data_.empty(); }
    [[nodiscard]] size_t Size() const noexcept { return data_.size(); }
    [[nodiscard]] const Entry& Top() const noexcept { return data_[0]; }

    [[nodiscard]] bool Contains(IdT id) const noexcept {
        const size_t uid = static_cast<size_t>(id);
        return uid < epochs_.size() && epochs_[uid] == cur_epoch_ && pos_[uid] != kNotInHeap;
    }

    bool PushOrDecrease(IdT id, KeyT key) {
        const size_t uid = static_cast<size_t>(id);
        if (uid >= epochs_.size()) {
            ResizeIndex(uid + 64u);
        }
        if (epochs_[uid] == cur_epoch_ && pos_[uid] != kNotInHeap) {
            const uint32_t p = pos_[uid];
            if (!(key < data_[p].key)) return false;
            data_[p].key = key;
            SiftUp(p);
            return true;
        }
        const uint32_t idx = static_cast<uint32_t>(data_.size());
        data_.push_back(Entry{key, id});
        epochs_[uid] = cur_epoch_;
        pos_[uid]    = idx;
        SiftUp(idx);
        return true;
    }

    Entry Pop() noexcept {
        if (data_.empty()) return Entry{};
        Entry out = data_[0];
        pos_[static_cast<size_t>(out.id)] = kNotInHeap;
        const uint32_t n = static_cast<uint32_t>(data_.size() - 1u);
        if (n == 0u) {
            data_.pop_back();
            return out;
        }
        Entry last = data_[n];
        data_.pop_back();

        uint32_t idx = 0u;
        for (;;) {
            const uint32_t first_child = idx * 4u + 1u;
            if (first_child >= n) break;

            uint32_t best = first_child;
            const uint32_t end_child = (first_child + 4u < n) ? (first_child + 4u) : n;
            for (uint32_t c = first_child + 1u; c < end_child; ++c) {
                if (data_[c].key < data_[best].key) {
                    best = c;
                }
            }
            if (!(data_[best].key < last.key)) break;
            data_[idx] = data_[best];
            pos_[static_cast<size_t>(data_[idx].id)] = idx;
            idx = best;
        }
        data_[idx] = last;
        pos_[static_cast<size_t>(last.id)] = idx;
        return out;
    }

private:
    static constexpr uint32_t kNotInHeap = 0xFFFFFFFFu;

    void SiftUp(uint32_t idx) noexcept {
        if (idx == 0u) return;
        uint32_t parent = (idx - 1u) >> 2;
        if (!(data_[idx].key < data_[parent].key)) return;
        Entry item = data_[idx];
        do {
            data_[idx] = data_[parent];
            pos_[static_cast<size_t>(data_[idx].id)] = idx;
            idx = parent;
            if (idx == 0u) break;
            parent = (idx - 1u) >> 2;
        } while (item.key < data_[parent].key);
        data_[idx] = item;
        pos_[static_cast<size_t>(item.id)] = idx;
    }

    std::vector<Entry>    data_;
    std::vector<uint32_t> pos_;
    std::vector<uint32_t> epochs_;
    uint32_t              cur_epoch_ = 1u;
};

}
