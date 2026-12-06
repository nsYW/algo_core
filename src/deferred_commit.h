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
        merged_.reserve(per_shard_cap * shards_.size());
    }

    void Reset() noexcept {
        for (auto& s : shards_) s.ops.clear();
        merged_.clear();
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
        std::stable_sort(merged_.begin(), merged_.end(),
                         [](const KeyedOp<OpT>& a, const KeyedOp<OpT>& b) {
                             return a.order_key < b.order_key;
                         });
        for (const auto& item : merged_) {
            commit_fn(item.op);
        }
        return total;
    }

    template <typename CommitFn>
    size_t CommitUniqueKeysInOrder(CommitFn&& commit_fn) {
        const size_t total = GatherShards();
        if (total == 0) return 0;
        std::sort(merged_.begin(), merged_.end(),
                  [](const KeyedOp<OpT>& a, const KeyedOp<OpT>& b) {
                      return a.order_key < b.order_key;
                  });
        for (const auto& item : merged_) {
            commit_fn(item.op);
        }
        return total;
    }

private:
    struct alignas(128) AlignedShard {
        std::vector<KeyedOp<OpT>> ops;
    };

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
};

}
