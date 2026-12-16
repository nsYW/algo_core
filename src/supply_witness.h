#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace eng::algo {

// O(1) generation-stamped flat array for TLS memoization & witness deduplication.
template <typename T>
class FlatGenMemo {
public:
    static constexpr uint32_t kMaxEntries = 262144u;

    bool Reset(uint32_t max_id_exclusive) noexcept {
        if (max_id_exclusive == 0u || max_id_exclusive > kMaxEntries) return false;
        if (stamps_.size() < max_id_exclusive) {
            uint32_t cap = 4096u;
            while (cap < max_id_exclusive && cap < kMaxEntries) cap <<= 1;
            if (cap < max_id_exclusive) cap = max_id_exclusive;
            try {
                stamps_.assign(cap, 0u);
                vals_.resize(cap);
            } catch (...) {
                stamps_.clear();
                vals_.clear();
                gen_ = 0u;
                return false;
            }
            gen_ = 1u;
            return true;
        }
        ++gen_;
        if (gen_ == 0u) {
            std::memset(stamps_.data(), 0, stamps_.size() * sizeof(uint32_t));
            gen_ = 1u;
        }
        return true;
    }

    [[nodiscard]] bool TryGet(uint32_t id, T& out) const noexcept {
        if (gen_ == 0u || id >= stamps_.size()) return false;
        if (stamps_[id] != gen_) return false;
        out = vals_[id];
        return true;
    }

    bool Put(uint32_t id, const T& val) noexcept {
        if (gen_ == 0u || id >= stamps_.size()) return false;
        stamps_[id] = gen_;
        vals_[id]   = val;
        return true;
    }

    // Marks `id` in current generation; returns true if this is the first mark in current gen.
    [[nodiscard]] bool MarkOnce(uint32_t id) noexcept {
        if (gen_ == 0u || id >= stamps_.size()) return false;
        if (stamps_[id] == gen_) return false;
        stamps_[id] = gen_;
        return true;
    }

    [[nodiscard]] uint32_t Capacity() const noexcept {
        return static_cast<uint32_t>(stamps_.size());
    }

private:
    std::vector<uint32_t> stamps_;
    std::vector<T>        vals_;
    uint32_t              gen_ = 0u;
};

} // namespace eng::algo
