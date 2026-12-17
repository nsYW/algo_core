#pragma once

#include "var_simd_avx2.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace eng::algo {

template <size_t Stride = 16>
[[nodiscard]] inline size_t LowerBoundStrideU32Branchless(const void* base,
                                                          size_t count,
                                                          uint32_t key) noexcept {
    static_assert(Stride >= 4 && (Stride % 4) == 0, "Stride must be a multiple of 4 bytes");
    if (!base || count == 0u) return 0u;
    const auto* bytes = static_cast<const uint8_t*>(base);
    size_t lo  = 0u;
    size_t len = count;
    while (len > 1u) {
        const size_t half = len >> 1;
        uint32_t mid_key = 0u;
        std::memcpy(&mid_key, bytes + (lo + half) * Stride, sizeof(uint32_t));
        lo  = (mid_key < key) ? (lo + half) : lo;
        len -= half;
    }
    uint32_t final_key = 0u;
    std::memcpy(&final_key, bytes + lo * Stride, sizeof(uint32_t));
    return lo + static_cast<size_t>(final_key < key);
}

template <size_t Stride = 16>
[[nodiscard]] inline int32_t FindSortedStrideU32Branchless(const void* base,
                                                           size_t count,
                                                           uint32_t key) noexcept {
    const size_t idx = LowerBoundStrideU32Branchless<Stride>(base, count, key);
    if (idx < count) {
        uint32_t found = 0u;
        std::memcpy(&found, static_cast<const uint8_t*>(base) + idx * Stride, sizeof(uint32_t));
        if (found == key) return static_cast<int32_t>(idx);
    }
    return -1;
}

[[nodiscard]] inline int32_t FindSortedStride16U32Dispatch(const void* records,
                                                           int32_t count,
                                                           uint32_t needle) noexcept {
    if (::algo::bitset_simd::HasVarSimdAvx2()) {
        return ::algo::bitset_simd::FindSortedStride16U32Avx2(records, count, needle);
    }
    return ::algo::bitset_simd::FindSortedStride16U32Scalar(records, count, needle);
}

[[nodiscard]] inline int32_t CompactPtrArrayExcluding(void** data,
                                                      int32_t count,
                                                      void** remove_buf,
                                                      size_t remove_count) noexcept {
    if (!data || count <= 0 || !remove_buf || remove_count == 0u) return count;
    int32_t w = 0;
    if (remove_count == 1u) {
        void* const target = remove_buf[0];
        for (int32_t i = 0; i < count; ++i) {
            void* const cur = data[i];
            if (cur != target) data[w++] = cur;
        }
        return w;
    }
    std::sort(remove_buf, remove_buf + remove_count);
    void** const uniq_end = std::unique(remove_buf, remove_buf + remove_count);
    void* const lo = remove_buf[0];
    void* const hi = *(uniq_end - 1);
    for (int32_t i = 0; i < count; ++i) {
        void* const cur = data[i];
        if (cur >= lo && cur <= hi && std::binary_search(remove_buf, uniq_end, cur)) {
            continue;
        }
        data[w++] = cur;
    }
    return w;
}

}
