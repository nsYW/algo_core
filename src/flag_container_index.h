#pragma once

#include "kswi_bitset.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <vector>

namespace eng::algo {

template<uint32_t Fixed, uint32_t Dynamic>
struct FrequentFlagIndex {
    static_assert(Fixed <= 255 && Dynamic <= 128 && Fixed + Dynamic <= 255);
    static constexpr uint32_t kFixedAtoms  = Fixed;
    static constexpr uint32_t kMaxDynAtoms = Dynamic;
    static constexpr uint32_t kHashSize    = 128u;
    static constexpr uint32_t kHashMask    = kHashSize - 1u;

    uint32_t keys[kHashSize]{};
    uint8_t  atom_ids[kHashSize]{};
    uint32_t count = 0u;

    static constexpr uint32_t PackKey(uint8_t kind, uint16_t fid) noexcept {
        return (static_cast<uint32_t>(kind) << 16) | static_cast<uint32_t>(fid);
    }

    static constexpr uint32_t HashKey(uint32_t key) noexcept {
        return ((key * 2654435761u) >> 25) & kHashMask;
    }

    void Clear() noexcept {
        std::memset(keys, 0, sizeof(keys));
        std::memset(atom_ids, 0xFF, sizeof(atom_ids));
        count = 0u;
    }

    uint8_t InsertKey(uint32_t key) noexcept {
        if (count >= kMaxDynAtoms || key == 0u) return 0xFFu;
        const uint32_t h = HashKey(key);
        for (uint32_t p = 0u; p < kHashSize; ++p) {
            const uint32_t slot = (h + p) & kHashMask;
            if (keys[slot] == key) return atom_ids[slot];
            if (keys[slot] == 0u) {
                const uint8_t aid = static_cast<uint8_t>(kFixedAtoms + count++);
                keys[slot] = key;
                atom_ids[slot] = aid;
                return aid;
            }
        }
        return 0xFFu;
    }

    __forceinline uint8_t Find(uint8_t kind, uint16_t fid) const noexcept {
        if (count == 0u || fid == 0xFFFFu || kind == 0u) return 0xFFu;
        const uint32_t key = PackKey(kind, fid);
        const uint32_t h = HashKey(key);
        for (uint32_t p = 0u; p < kHashSize; ++p) {
            const uint32_t slot = (h + p) & kHashMask;
            const uint32_t k = keys[slot];
            if (k == key) return atom_ids[slot];
            if (k == 0u) return 0xFFu;
        }
        return 0xFFu;
    }

    void Build(std::vector<uint32_t>& raw_keys) {
        Clear();
        if (raw_keys.empty()) return;
        std::sort(raw_keys.begin(), raw_keys.end());
        struct KeyFreq {
            uint32_t key;
            uint32_t freq;
        };
        std::vector<KeyFreq> counts;
        counts.reserve(raw_keys.size());
        for (size_t i = 0u; i < raw_keys.size(); ) {
            size_t j = i + 1u;
            while (j < raw_keys.size() && raw_keys[j] == raw_keys[i]) ++j;
            counts.push_back(KeyFreq{raw_keys[i], static_cast<uint32_t>(j - i)});
            i = j;
        }
        std::sort(counts.begin(), counts.end(), [](const KeyFreq& a, const KeyFreq& b) noexcept {
            if (a.freq != b.freq) return a.freq > b.freq;
            return a.key < b.key;
        });
        const size_t lim = (counts.size() < kMaxDynAtoms) ? counts.size() : kMaxDynAtoms;
        for (size_t i = 0u; i < lim; ++i) {
            (void)InsertKey(counts[i].key);
        }
    }
};

__forceinline void PointerBloom256Indices(const void* ptr, uint32_t& b0, uint32_t& b1, uint32_t& b2) noexcept {
    uint64_t x = reinterpret_cast<uintptr_t>(ptr) >> 4;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    b0 = static_cast<uint32_t>(x & 255u);
    b1 = static_cast<uint32_t>((x >> 8) & 255u);
    b2 = static_cast<uint32_t>((x >> 16) & 255u);
}

struct FlagHashEntry {
    uint32_t flag_id;
    int32_t  index;
};

struct FlagBloom256 {
    uint64_t w[4]{};

    void Clear() noexcept { w[0] = w[1] = w[2] = w[3] = 0ULL; }

    __forceinline void SetBit(uint32_t bit) noexcept {
        if (bit < 256u) w[bit >> 6] |= (1ULL << (bit & 63u));
    }

    __forceinline bool TestBit(uint32_t bit) const noexcept {
        return (bit < 256u) && ((w[bit >> 6] & (1ULL << (bit & 63u))) != 0ULL);
    }

    __forceinline void BloomInsert(uint64_t h) noexcept {
        SetBit(static_cast<uint32_t>(h & 255ULL));
        SetBit(static_cast<uint32_t>((h >> 8) & 255ULL));
    }

    __forceinline bool BloomMayContain(uint64_t h) const noexcept {
        return TestBit(static_cast<uint32_t>(h & 255ULL)) &&
               TestBit(static_cast<uint32_t>((h >> 8) & 255ULL));
    }
};

struct FlagContainerSlot {
    uintptr_t                  container_ptr = 0u;
    const uint8_t*             data_ptr      = nullptr;
    int32_t                    count         = 0;
    uint64_t                   epoch         = 0u;
    uint32_t                   mask          = 0u;
    FlagBloom256               bloom{};
    std::vector<FlagHashEntry> table;
};

static_assert(alignof(FlagContainerSlot) <= 16u, "FlagContainerSlot must stay <= 16B aligned for TLS safety");

template <uint32_t NumSlots = 16u>
struct FlagContainerTlsCache {
    static_assert((NumSlots & (NumSlots - 1u)) == 0u && NumSlots > 0u,
                  "FlagContainerTlsCache NumSlots must be a power of two");
    static constexpr uint32_t kNumSlots = NumSlots;

    FlagContainerSlot slots[kNumSlots]{};
    uint32_t          next_victim  = 0u;
    uint64_t          local_hits   = 0u;
    uint64_t          local_misses = 0u;
};

inline __forceinline uint64_t MixFlagId64(uint32_t id) noexcept {
    uint64_t x = static_cast<uint64_t>(id) * 0x9E3779B97F4A7C15ULL;
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 27);
    return x;
}

template <size_t EntryStride = 0x30u, size_t IdOffset = 0x08u>
inline __forceinline const uint8_t* FlagLinearScan(const uint8_t* data,
                                                   int32_t count,
                                                   uint32_t flag_id) noexcept {
    if (!data || count <= 0) return nullptr;
    const uint8_t* p = data + IdOffset;
    for (int32_t i = 0; i < count; ++i) {
        if (*reinterpret_cast<const uint32_t*>(p) == flag_id) {
            return data + static_cast<size_t>(i) * EntryStride;
        }
        p += EntryStride;
    }
    return nullptr;
}

template <size_t EntryStride = 0x30u, size_t IdOffset = 0x08u>
inline bool RebuildFlagSlot(FlagContainerSlot& slot,
                            uintptr_t container_ptr,
                            const uint8_t* data,
                            int32_t count,
                            uint64_t epoch) {
    if (count < 0 || (count > 0 && !data) || static_cast<uint64_t>(count) * 2ULL + 1ULL > 65536ULL) {
        slot.container_ptr = 0u;
        slot.data_ptr      = nullptr;
        slot.count         = 0;
        slot.epoch         = 0u;
        slot.mask          = 0u;
        slot.bloom.Clear();
        slot.table.clear();
        return false;
    }

    uint32_t cap = 64u;
    const uint32_t min_cap = static_cast<uint32_t>(count) * 2u + 1u;
    while (cap < min_cap) {
        cap <<= 1u;
    }
    slot.table.assign(cap, FlagHashEntry{0u, -1});
    slot.bloom.Clear();
    slot.mask          = cap - 1u;
    slot.container_ptr = container_ptr;
    slot.data_ptr      = data;
    slot.count         = count;
    slot.epoch         = epoch;

    const uint32_t mask = slot.mask;
    FlagHashEntry* const tbl = slot.table.data();
    const uint8_t* p = data + IdOffset;
    for (int32_t i = 0; i < count; ++i) {
        const uint32_t fid = *reinterpret_cast<const uint32_t*>(p);
        p += EntryStride;
        const uint64_t h = MixFlagId64(fid);
        slot.bloom.BloomInsert(h);
        uint32_t pos = static_cast<uint32_t>(h) & mask;
        bool placed = false;
        for (uint32_t step = 0u; step < cap; ++step) {
            if (tbl[pos].index < 0) {
                tbl[pos].flag_id = fid;
                tbl[pos].index   = i;
                placed = true;
                break;
            }
            if (tbl[pos].flag_id == fid) {
                placed = true;
                break;
            }
            pos = (pos + 1u) & mask;
        }
        if (!placed) {
            slot.container_ptr = 0u;
            slot.data_ptr      = nullptr;
            slot.count         = 0;
            slot.epoch         = 0u;
            slot.mask          = 0u;
            slot.bloom.Clear();
            slot.table.clear();
            return false;
        }
    }
    return true;
}

template <size_t EntryStride = 0x30u, size_t IdOffset = 0x08u>
inline __forceinline const uint8_t* ProbeFlagSlot(const FlagContainerSlot& slot,
                                                  const uint8_t* data,
                                                  int32_t count,
                                                  uint32_t flag_id) noexcept {
    if (!data || count <= 0) return nullptr;
    const uint32_t cap = static_cast<uint32_t>(slot.table.size());
    const uint32_t mask = slot.mask;
    if (cap == 0u || (mask + 1u) > cap) {
        return FlagLinearScan<EntryStride, IdOffset>(data, count, flag_id);
    }
    const uint64_t h = MixFlagId64(flag_id);
    if (!slot.bloom.BloomMayContain(h)) {
        return nullptr;
    }
    const FlagHashEntry* const tbl = slot.table.data();
    uint32_t pos = static_cast<uint32_t>(h) & mask;
    for (uint32_t step = 0u; step <= mask; ++step) {
        if (tbl[pos].index < 0) {
            return nullptr;
        }
        if (tbl[pos].flag_id == flag_id) {
            const int32_t idx = tbl[pos].index;
            if (idx >= 0 && idx < count) {
                const uint8_t* const entry = data + static_cast<size_t>(idx) * EntryStride;
                if (*reinterpret_cast<const uint32_t*>(entry + IdOffset) == flag_id) {
                    return entry;
                }
            }
            return FlagLinearScan<EntryStride, IdOffset>(data, count, flag_id);
        }
        pos = (pos + 1u) & mask;
    }
    return FlagLinearScan<EntryStride, IdOffset>(data, count, flag_id);
}

}
