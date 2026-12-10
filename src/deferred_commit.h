#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace eng::algo {

template <typename OpT>
struct KeyedOp {
    uint64_t order_key = 0;
    OpT      op{};
};

template <typename OpT>
class DeterministicCommitBuffer {
public:
    void ConfigureShards(uint32_t num_shards) {
        shards_.resize(num_shards);
        for (auto& s : shards_) s.ops.clear();
    }

    void ReservePerShard(size_t per_shard_cap) {
        for (auto& s : shards_) s.ops.reserve(per_shard_cap);
        const size_t total_cap = per_shard_cap * shards_.size();
        merged_.reserve(total_cap);
        scratch_.reserve(total_cap);
    }

    void Reset() noexcept {
        for (auto& s : shards_) s.ops.clear();
        merged_.clear();
        scratch_.clear();
    }

    void Push(uint32_t shard_idx, uint64_t order_key, const OpT& op) {
        if (shard_idx >= shards_.size()) return;
        shards_[shard_idx].ops.push_back(KeyedOp<OpT>{order_key, op});
    }

    void Push(uint32_t shard_idx, uint64_t order_key, OpT&& op) {
        if (shard_idx >= shards_.size()) return;
        shards_[shard_idx].ops.push_back(KeyedOp<OpT>{order_key, std::move(op)});
    }

    template <typename CommitFn>
    size_t CommitInOrder(CommitFn&& commit_fn) {
        const size_t total = GatherShards();
        if (total == 0) return 0;
        SortMergedStable();
        for (const auto& item : merged_) {
            commit_fn(item.op);
        }
        return total;
    }

    template <typename CommitFn>
    size_t Flush(CommitFn&& commit_fn) {
        return CommitInOrder(std::forward<CommitFn>(commit_fn));
    }

    template <typename CommitFn>
    size_t CommitUniqueKeysInOrder(CommitFn&& commit_fn) {
        const size_t total = GatherShards();
        if (total == 0) return 0;
        SortMergedStable();
        for (const auto& item : merged_) {
            commit_fn(item.op);
        }
        return total;
    }

private:
    struct alignas(128) AlignedShard {
        std::vector<KeyedOp<OpT>> ops;
    };

    void SortMergedStable() {
        const size_t n = merged_.size();
        if (n <= 1u) return;
        if (n <= 64u || n > 0xFFFFFFFFu) {
            std::stable_sort(merged_.begin(), merged_.end(),
                             [](const KeyedOp<OpT>& a, const KeyedOp<OpT>& b) {
                                 return a.order_key < b.order_key;
                             });
            return;
        }

        // Single-pass 8-byte histogram (8 KB on stack, fits in L1D) with automatic skip
        // of constant byte lanes for strictly stable O(N) LSD radix sort on uint64_t keys.
        uint32_t hist[8][256]{};
        for (size_t i = 0u; i < n; ++i) {
            const uint64_t k = merged_[i].order_key;
            ++hist[0][static_cast<uint32_t>(k & 0xFFULL)];
            ++hist[1][static_cast<uint32_t>((k >> 8) & 0xFFULL)];
            ++hist[2][static_cast<uint32_t>((k >> 16) & 0xFFULL)];
            ++hist[3][static_cast<uint32_t>((k >> 24) & 0xFFULL)];
            ++hist[4][static_cast<uint32_t>((k >> 32) & 0xFFULL)];
            ++hist[5][static_cast<uint32_t>((k >> 40) & 0xFFULL)];
            ++hist[6][static_cast<uint32_t>((k >> 48) & 0xFFULL)];
            ++hist[7][static_cast<uint32_t>((k >> 56) & 0xFFULL)];
        }

        const uint64_t first_key = merged_[0].order_key;
        const uint32_t n32       = static_cast<uint32_t>(n);

        // Count active (non-constant) passes before touching scratch_
        uint32_t active_mask = 0u;
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t fb = static_cast<uint32_t>((first_key >> (p * 8u)) & 0xFFULL);
            if (hist[p][fb] != n32) {
                active_mask |= (1u << p);
            }
        }
        if (active_mask == 0u) return; // All keys identical; preserve exact arrival order.

        scratch_.resize(n);
        std::vector<KeyedOp<OpT>>* src = &merged_;
        std::vector<KeyedOp<OpT>>* dst = &scratch_;

        for (uint32_t p = 0u; p < 8u; ++p) {
            if ((active_mask & (1u << p)) == 0u) continue;
            uint32_t* const bucket_off = hist[p];
            uint32_t sum = 0u;
            for (uint32_t b = 0u; b < 256u; ++b) {
                const uint32_t c = bucket_off[b];
                bucket_off[b] = sum;
                sum += c;
            }
            const unsigned shift = p * 8u;
            KeyedOp<OpT>* const src_ptr = src->data();
            KeyedOp<OpT>* const dst_ptr = dst->data();
            for (size_t i = 0u; i < n; ++i) {
                const uint32_t b = static_cast<uint32_t>((src_ptr[i].order_key >> shift) & 0xFFULL);
                dst_ptr[bucket_off[b]++] = std::move(src_ptr[i]);
            }
            std::swap(src, dst);
        }

        if (src != &merged_) {
            merged_.swap(scratch_);
        }
        scratch_.clear(); // Keep capacity warm for next tick while releasing moved-from ops.
    }

    size_t GatherShards() {
        size_t total = 0;
        for (const auto& s : shards_) total += s.ops.size();
        if (total == 0) return 0;
        merged_.clear();
        if (merged_.capacity() < total) merged_.reserve(total);
        for (auto& s : shards_) {
            for (auto& item : s.ops) {
                merged_.push_back(std::move(item));
            }
            s.ops.clear();
        }
        return total;
    }

    std::vector<AlignedShard> shards_;
    std::vector<KeyedOp<OpT>> merged_;
    std::vector<KeyedOp<OpT>> scratch_;
};

}
