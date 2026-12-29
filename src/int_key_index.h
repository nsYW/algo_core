#pragma once

#include "simd_key_scan.h"
#include <cstring>
#include <malloc.h>

namespace eng::algo {

ALGO_CORE_FORCEINLINE uint64_t MixU32To64(uint32_t k) noexcept {
    uint64_t h = static_cast<uint64_t>(k) * 0x9E3779B97F4A7C15ULL;
    h ^= (h >> 33u);
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= (h >> 33u);
    return h;
}

struct Bloom3x256 {
    static constexpr uint32_t kWords = 12u;

    static ALGO_CORE_FORCEINLINE void Insert(uint64_t bl[kWords], uint32_t k) noexcept {
        const uint64_t h  = MixU32To64(k);
        const uint32_t b0 = static_cast<uint32_t>(h) & 255u;
        const uint32_t b1 = static_cast<uint32_t>(h >> 8u) & 255u;
        const uint32_t b2 = static_cast<uint32_t>(h >> 16u) & 255u;
        bl[0u + (b0 >> 6u)] |= (1ULL << (b0 & 63u));
        bl[4u + (b1 >> 6u)] |= (1ULL << (b1 & 63u));
        bl[8u + (b2 >> 6u)] |= (1ULL << (b2 & 63u));
    }

    static ALGO_CORE_FORCEINLINE bool MayContain(const uint64_t bl[kWords], uint32_t k) noexcept {
        const uint64_t h  = MixU32To64(k);
        const uint32_t b0 = static_cast<uint32_t>(h) & 255u;
        const uint32_t b1 = static_cast<uint32_t>(h >> 8u) & 255u;
        const uint32_t b2 = static_cast<uint32_t>(h >> 16u) & 255u;
        return (((bl[0u + (b0 >> 6u)] >> (b0 & 63u)) &
                 (bl[4u + (b1 >> 6u)] >> (b1 & 63u)) &
                 (bl[8u + (b2 >> 6u)] >> (b2 & 63u)) & 1ULL) != 0ULL);
    }
};

template <int64_t Stride, size_t DistanceOffset, size_t KeyOffset>
ALGO_CORE_FORCEINLINE const uint8_t* RobinHoodFindU32(const uint8_t* buckets,
                                                      int32_t mask,
                                                      uint8_t max_dist,
                                                      uint32_t key) noexcept {
    static_assert(Stride > 0 && DistanceOffset < static_cast<size_t>(Stride) &&
                  KeyOffset + sizeof(key) <= static_cast<size_t>(Stride));
    if (!buckets) return nullptr;
    const int64_t end_idx = static_cast<int64_t>(static_cast<int32_t>(max_dist) + 1 + mask);
    if (mask <= 0) {
        return buckets + end_idx * Stride;
    }

    uint32_t h = (0x811C9DC5u ^ (key & 0xFFu)) * 0x01000193u;
    h = (h ^ ((key >> 8u)  & 0xFFu)) * 0x01000193u;
    h = (h ^ ((key >> 16u) & 0xFFu)) * 0x01000193u;
    h = (h ^ ((key >> 24u) & 0xFFu)) * 0x01000193u;

    const int64_t slot_idx = static_cast<int64_t>(static_cast<int32_t>(h)) & static_cast<int64_t>(mask);
    const uint8_t* cur = buckets + slot_idx * Stride;
    _mm_prefetch(reinterpret_cast<const char*>(cur + Stride), _MM_HINT_T0);

    uint8_t psl = 1u;
    while (cur[DistanceOffset] != 0xFFu && static_cast<int8_t>(cur[DistanceOffset]) >= static_cast<int8_t>(psl)) {
        if (*reinterpret_cast<const uint32_t*>(cur + KeyOffset) == key) {
            return cur;
        }
        cur += Stride;
        ++psl;
        if (psl >= 0x7Fu) break;
    }

    return buckets + end_idx * Stride;
}

template <uint32_t MaxId>
class SparseFirstIndex {
    static_assert(MaxId > 0u);
    uint32_t*      gen          = nullptr;
    int16_t*       pos          = nullptr;
    uint32_t       cur_gen      = 0u;
    const int32_t* built_keys   = nullptr;
    int32_t        built_count  = 0;
    int32_t        built_k0     = 0;
    int32_t        built_kmid   = 0;
    int32_t        built_klast  = 0;
    uint32_t       built_ver    = 0u;
    uint32_t       built_epoch  = 0u;
    const int32_t* prev_keys    = nullptr;
    int32_t        prev_count   = 0;
    uint32_t       prev_ver     = 0u;

public:
    SparseFirstIndex() noexcept = default;
    ~SparseFirstIndex() noexcept {
        if (gen) { _aligned_free(gen); gen = nullptr; }
        if (pos) { _aligned_free(pos); pos = nullptr; }
    }
    SparseFirstIndex(const SparseFirstIndex&) = delete;
    SparseFirstIndex& operator=(const SparseFirstIndex&) = delete;

    [[nodiscard]] ALGO_CORE_FORCEINLINE bool TryFind(const int32_t* keys, int32_t count,
                                                       int32_t id, uint32_t ver, uint32_t epoch,
                                                       bool has_avx2, int32_t& result) noexcept {
        const bool hit = built_keys == keys && built_count == count &&
                         built_ver == ver && built_epoch == epoch &&
                         keys[0] == built_k0 && keys[count >> 1] == built_kmid && keys[count - 1] == built_klast;
        if (!hit) {
            if (prev_keys != keys || prev_count != count || prev_ver != ver) {
                prev_keys = keys;
                prev_count = count;
                prev_ver = ver;
                return false;
            }
            if (!Build(keys, count, ver, epoch)) return false;
        }
        const uint32_t uid = static_cast<uint32_t>(id);
        if (uid < MaxId)
            result = gen[uid] == cur_gen ? static_cast<int32_t>(pos[uid]) : -1;
        else
            result = FindInt32KeySimd(keys, count, id, has_avx2);
        return true;
    }

private:
    __declspec(noinline) bool Build(const int32_t* keys, int32_t count, uint32_t ver, uint32_t epoch) noexcept {
        if (!gen) {
            void* p = _aligned_malloc(sizeof(uint32_t) * MaxId, 64u);
            if (!p) return false;
            std::memset(p, 0, sizeof(uint32_t) * MaxId);
            gen = static_cast<uint32_t*>(p);
        }
        if (!pos) {
            void* p = _aligned_malloc(sizeof(int16_t) * MaxId, 64u);
            if (!p) return false;
            pos = static_cast<int16_t*>(p);
        }
        uint32_t g = ++cur_gen;
        if (g == 0u) {
            std::memset(gen, 0, sizeof(uint32_t) * MaxId);
            g = 1u;
            cur_gen = 1u;
        }
        uint32_t* gen_arr = gen;
        int16_t*  pos_arr = pos;
        for (int32_t i = 0; i < count; ++i) {
            const uint32_t k = static_cast<uint32_t>(keys[i]);
            if (k < MaxId && gen_arr[k] != g) {
                gen_arr[k] = g;
                pos_arr[k] = static_cast<int16_t>(i);
            }
        }
        built_keys  = keys;
        built_count = count;
        built_k0    = keys[0];
        built_kmid  = keys[count >> 1];
        built_klast = keys[count - 1];
        built_ver   = ver;
        built_epoch = epoch;
        return true;
    }
};

}
