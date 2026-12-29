#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace eng::algo {

struct IndexKey80 {
    uint64_t lo = 0;
    uint16_t hi = 0;

    bool operator==(const IndexKey80& other) const noexcept {
        return lo == other.lo && hi == other.hi;
    }

    __forceinline uint32_t Hash() const noexcept {
        uint64_t x = lo ^ (static_cast<uint64_t>(hi) * 0x9E3779B97F4A7C15ULL);
        x ^= x >> 33;
        x *= 0xFF51AFD7ED558CCDULL;
        x ^= x >> 33;
        return static_cast<uint32_t>(x);
    }
};

enum class IndexLookupState : uint8_t {
    NotFound       = 0,
    Unique         = 1,
    MultiDuplicate = 2,
};

template<class Entry>
struct IndexLookupResult {
    IndexLookupState state = IndexLookupState::NotFound;
    Entry*           ptr   = nullptr;
};

template<class Entry, class Projection>
class DuplicateKeyIndex80 {
public:
    struct Slot {
        uint64_t    key_lo    = 0;
        Entry*      ptr       = nullptr;
        uint16_t    key_hi    = 0;
        uint8_t     state     = 0;
        uint8_t     pad[5]{};
    };

    void Invalidate() noexcept {
        owner_        = nullptr;
        seq_          = 0;
        synced_data_  = nullptr;
        synced_count_ = -1;
    }

    __forceinline bool IsSynced(const void* owner, uint64_t seq,
                                Entry* const* data, int32_t count) const noexcept {
        return owner_ == owner && seq_ == seq &&
               synced_data_ == data && synced_count_ == count;
    }

    __forceinline void UpdateSync(Entry* const* data, int32_t count) noexcept {
        synced_data_  = data;
        synced_count_ = count;
    }

    void Rebuild(const void* owner, uint64_t seq, Entry* const* data, int32_t count) {
        const size_t min_cap = (count > 0) ? (static_cast<size_t>(count) * 2u) : 64u;
        size_t cap = 128u;
        while (cap < min_cap) cap <<= 1;

        if (slots_.size() < cap) {
            slots_.assign(cap, Slot{});
        } else {
            if (slots_.size() > 8192u && cap <= 512u) {
                slots_.assign(cap, Slot{});
            } else {
                std::memset(slots_.data(), 0, slots_.size() * sizeof(Slot));
            }
        }
        mask_     = static_cast<uint32_t>(slots_.size() - 1u);
        occupied_ = 0;

        if (data && count > 0) {
            for (int32_t i = 0; i < count; ++i) {
                Entry* e = data[i];
                IndexKey80 key;
                if (!e || !Projection::Project(*e, key)) continue;
                InsertReserved(key, e);
            }
        }

        owner_        = owner;
        seq_          = seq;
        synced_data_  = data;
        synced_count_ = count;
    }

    __forceinline IndexLookupResult<Entry> Find(const IndexKey80& key) const noexcept {
        if (slots_.empty()) return {};
        uint32_t idx = key.Hash() & mask_;
        for (;;) {
            const Slot& s = slots_[idx];
            if (s.state == 0u) return {};
            if (s.key_lo == key.lo && s.key_hi == key.hi) {
                if (s.state == 1u) {
                    return {IndexLookupState::Unique, s.ptr};
                }
                return {IndexLookupState::MultiDuplicate, nullptr};
            }
            idx = (idx + 1u) & mask_;
        }
    }

    void InsertUnique(const IndexKey80& key, Entry* ptr) {
        EnsureCapacityForInsert();
        InsertReserved(key, ptr);
    }

    bool Erase(const IndexKey80& key) noexcept {
        if (slots_.empty()) return false;
        uint32_t idx = key.Hash() & mask_;
        for (;;) {
            const Slot& s = slots_[idx];
            if (s.state == 0u) return false;
            if (s.key_lo == key.lo && s.key_hi == key.hi) {
                break;
            }
            idx = (idx + 1u) & mask_;
        }

        --occupied_;
        uint32_t hole = idx;
        uint32_t cur  = (hole + 1u) & mask_;
        for (;;) {
            Slot& cs = slots_[cur];
            if (cs.state == 0u) {
                slots_[hole] = Slot{};
                return true;
            }
            const IndexKey80 ck{cs.key_lo, cs.key_hi};
            const uint32_t home = ck.Hash() & mask_;
            const uint32_t dist_cur  = (cur - home) & mask_;
            const uint32_t dist_hole = (hole - home) & mask_;
            if (dist_hole < dist_cur) {
                slots_[hole] = cs;
                hole = cur;
            }
            cur = (cur + 1u) & mask_;
        }
    }

    size_t Size() const noexcept { return occupied_; }

private:
    void EnsureCapacityForInsert() {
        if (slots_.empty()) {
            slots_.assign(128u, Slot{});
            mask_ = 127u;
            return;
        }
        if ((occupied_ + 1u) * 5u > slots_.size() * 3u) {
            Grow(slots_.size() * 2u);
        }
    }

    void Grow(size_t new_cap) {
        std::vector<Slot> old = std::move(slots_);
        slots_.assign(new_cap, Slot{});
        mask_     = static_cast<uint32_t>(new_cap - 1u);
        occupied_ = 0;
        for (const Slot& os : old) {
            if (os.state == 0u) continue;
            const IndexKey80 k{os.key_lo, os.key_hi};
            uint32_t idx = k.Hash() & mask_;
            while (slots_[idx].state != 0u) {
                idx = (idx + 1u) & mask_;
            }
            slots_[idx] = os;
            ++occupied_;
        }
    }

    void InsertReserved(const IndexKey80& key, Entry* ptr) noexcept {
        uint32_t idx = key.Hash() & mask_;
        for (;;) {
            Slot& s = slots_[idx];
            if (s.state == 0u) {
                s.key_lo    = key.lo;
                s.key_hi    = key.hi;
                s.ptr       = ptr;
                s.state     = 1u;
                ++occupied_;
                return;
            }
            if (s.key_lo == key.lo && s.key_hi == key.hi) {
                s.ptr   = nullptr;
                s.state = 2u;
                return;
            }
            idx = (idx + 1u) & mask_;
        }
    }

    std::vector<Slot>  slots_;
    uint32_t           mask_         = 0;
    size_t             occupied_     = 0;
    const void*        owner_        = nullptr;
    uint64_t           seq_          = 0;
    Entry* const*      synced_data_  = nullptr;
    int32_t            synced_count_ = -1;
};

}
