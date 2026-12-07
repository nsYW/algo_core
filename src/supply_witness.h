#pragma once
// -----------------------------------------------------------------------------
// algo_core: Reusable P-WCH / J-ZMC / K-SWI / BitMatrix data structures
//   - FlatGenMemo<T>        : O(1) generation-stamped TLS flat memo table
//   - JZmcModifierShadow<N> : 512B presence bitset + flat clamped value shadow
//   - FlagContainerIndex    : K-SWI 256-bit bloom + tiny open-addressed index
//   - BitMatrix512          : 32KB L1-resident 512x512 boolean reachability matrix
// -----------------------------------------------------------------------------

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

// J-ZMC Presence Bitset + Flat Clamped Value Shadow for sorted (id -> int64_t) modifier tables.
// Misses reject in a single L1/L2 cache line load; hits return the exact pre-clamped value in O(1).
template <uint32_t MaxIds = 4096u>
struct alignas(64) JZmcModifierShadow {
    static_assert((MaxIds % 64u) == 0u, "MaxIds must be a multiple of 64");
    static constexpr uint32_t kWords = MaxIds / 64u;

    const void* saved_data  = nullptr;
    int32_t     saved_size  = -1;
    uint32_t    max_id_seen = 0u;
    uint64_t    saved_epoch = 0u;
    uint64_t    presence[kWords]{};
    int64_t     vals[MaxIds]{};

    void Invalidate() noexcept {
        saved_data  = nullptr;
        saved_size  = -1;
        saved_epoch = 0u;
    }

    void BeginPublish() noexcept {
        saved_data  = nullptr;
        saved_size  = -1;
        max_id_seen = 0u;
        std::memset(presence, 0, sizeof(presence));
    }

    void SetEntry(uint32_t id, int64_t clamped_val) noexcept {
        if (id >= MaxIds) return;
        presence[id >> 6] |= (1ull << (id & 63u));
        vals[id] = clamped_val;
        if (id > max_id_seen) max_id_seen = id;
    }

    void CommitPublish(const void* data_ptr, int32_t size, uint64_t epoch) noexcept {
        saved_data  = data_ptr;
        saved_size  = size;
        saved_epoch = epoch;
    }

    [[nodiscard]] bool TryQuery(const void* data_ptr,
                                int32_t size,
                                uint64_t cur_epoch,
                                uint32_t id,
                                int64_t& out_val) const noexcept {
        if (id >= MaxIds || saved_size != size || saved_data != data_ptr || saved_epoch != cur_epoch || cur_epoch == 0u) {
            return false;
        }
        if ((presence[id >> 6] & (1ull << (id & 63u))) == 0ull) {
            out_val = 0;
            return true;
        }
        out_val = vals[id];
        return true;
    }
};

// K-SWI Dirty-Epoch 256-bit Bloom + Tiny Open-Addressed Index for linear flag arrays.
// Validates (container_ptr, data_ptr, count, epoch) before use; guarantees 0 false positives
// and 0 false negatives whenever every mutator bumps `epoch`.
class FlagContainerIndex {
public:
    static constexpr uint32_t kMinCap = 32u;
    static constexpr uint32_t kMaxCap = 65536u;

    struct Slot {
        uint32_t key = 0u;
        int32_t  idx = -1;
        uint32_t gen = 0u;
    };

    void Invalidate() noexcept {
        container_ = nullptr;
        data_      = nullptr;
        count_     = -1;
        epoch_     = 0u;
        bloom_[0] = bloom_[1] = bloom_[2] = bloom_[3] = 0ull;
    }

    [[nodiscard]] bool Matches(const void* container,
                               const void* data,
                               int32_t count,
                               uint64_t epoch) const noexcept {
        return epoch != 0u && epoch_ == epoch &&
               container_ == container && data_ == data && count_ == count;
    }

    // Rebuilds index from a strided array where each record has `uint32_t key` at `key_offset`.
    bool Build(const void* container,
               const uint8_t* data,
               int32_t count,
               size_t stride,
               size_t key_offset,
               uint64_t epoch) noexcept {
        if (!container || !data || count <= 0 || epoch == 0u) {
            Invalidate();
            return false;
        }
        uint32_t need = kMinCap;
        const uint64_t target = static_cast<uint64_t>(count) * 2ull + 4ull;
        while (need < kMaxCap && static_cast<uint64_t>(need) < target) need <<= 1;
        if (static_cast<uint64_t>(need) < target) {
            Invalidate();
            return false;
        }
        if (slots_.size() < need) {
            try {
                slots_.assign(need, Slot{});
            } catch (...) {
                slots_.clear();
                gen_ = 0u;
                Invalidate();
                return false;
            }
            mask_ = need - 1u;
            gen_  = 1u;
        } else {
            mask_ = static_cast<uint32_t>(slots_.size()) - 1u;
            ++gen_;
            if (gen_ == 0u) {
                for (auto& s : slots_) s.gen = 0u;
                gen_ = 1u;
            }
        }

        bloom_[0] = bloom_[1] = bloom_[2] = bloom_[3] = 0ull;
        for (int32_t i = 0; i < count; ++i) {
            uint32_t k = 0u;
            std::memcpy(&k, data + static_cast<size_t>(i) * stride + key_offset, 4u);
            const uint32_t h = Hash32(k);
            bloom_[(h >> 6) & 3u]  |= (1ull << (h & 63u));
            bloom_[(h >> 14) & 3u] |= (1ull << ((h >> 8) & 63u));

            uint32_t pos = h & mask_;
            bool placed = false;
            for (uint32_t p = 0u; p <= mask_; ++p) {
                Slot& s = slots_[pos];
                if (s.gen != gen_) {
                    s.key = k;
                    s.idx = i;
                    s.gen = gen_;
                    placed = true;
                    break;
                }
                if (s.key == k) {
                    placed = true; // preserve first index
                    break;
                }
                pos = (pos + 1u) & mask_;
            }
            if (!placed) {
                Invalidate();
                return false;
            }
        }

        container_ = container;
        data_      = data;
        count_     = count;
        epoch_     = epoch;
        return true;
    }

    // Returns first matching index in [0, count), or -1 if definitely absent.
    [[nodiscard]] int32_t Find(uint32_t key) const noexcept {
        if (slots_.empty() || gen_ == 0u || count_ <= 0) return -1;
        const uint32_t h = Hash32(key);
        if ((bloom_[(h >> 6) & 3u] & (1ull << (h & 63u))) == 0ull ||
            (bloom_[(h >> 14) & 3u] & (1ull << ((h >> 8) & 63u))) == 0ull) {
            return -1;
        }
        uint32_t pos = h & mask_;
        for (uint32_t p = 0u; p <= mask_; ++p) {
            const Slot& s = slots_[pos];
            if (s.gen != gen_) return -1;
            if (s.key == key) return s.idx;
            pos = (pos + 1u) & mask_;
        }
        return -1;
    }

private:
    static uint32_t Hash32(uint32_t x) noexcept {
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        x *= 0x846CA68Bu;
        x ^= x >> 16;
        return x;
    }

    const void*       container_ = nullptr;
    const void*       data_      = nullptr;
    int32_t           count_     = -1;
    uint64_t          epoch_     = 0u;
    uint64_t          bloom_[4]{};
    std::vector<Slot> slots_;
    uint32_t          mask_      = 0u;
    uint32_t          gen_       = 0u;
};

// Compact 32 KB L1-resident 512x512 boolean reachability/eligibility matrix.
struct alignas(64) BitMatrix512 {
    static constexpr uint32_t kDim   = 512u;
    static constexpr uint32_t kWords = kDim / 64u; // 8 words = 64B per row (1 cache line!)

    uint64_t rows[kDim][kWords]{};

    void Clear() noexcept {
        std::memset(rows, 0, sizeof(rows));
    }

    void ClearRow(uint32_t r) noexcept {
        if (r < kDim) std::memset(rows[r], 0, sizeof(rows[r]));
    }

    void Set(uint32_t r, uint32_t c) noexcept {
        if (r < kDim && c < kDim) {
            rows[r][c >> 6] |= (1ull << (c & 63u));
        }
    }

    [[nodiscard]] bool Test(uint32_t r, uint32_t c) const noexcept {
        if (r >= kDim || c >= kDim) return false;
        return (rows[r][c >> 6] & (1ull << (c & 63u))) != 0ull;
    }
};

} // namespace eng::algo
