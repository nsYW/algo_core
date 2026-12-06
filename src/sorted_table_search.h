#pragma once
// -----------------------------------------------------------------------------
// algo_core: Branchless cmov & SIMD-assisted sorted flat-table search primitives.
// Targets Clausewitz 16-byte-stride { uint32_t key, ... } flat maps.
// -----------------------------------------------------------------------------

#include "var_simd_avx2.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace eng::algo {

// Branchless lower_bound on a sorted array of Stride-byte records whose first 4 bytes are uint32_t key.
// Returns index in [0, count] of first element with entry.key >= key.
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
        // Compiles to cmp + cmovb/cmovae on x86-64 (zero branch mispredictions).
        lo  = (mid_key < key) ? (lo + half) : lo;
        len -= half;
    }
    uint32_t final_key = 0u;
    std::memcpy(&final_key, bytes + lo * Stride, sizeof(uint32_t));
    return lo + static_cast<size_t>(final_key < key);
}

// Exact-match lookup returning index in [0, count) or -1 if absent.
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

// Runtime-dispatched exact-match lookup on sorted 16-byte-stride { uint32_t key, ... } table.
// Uses branchless binary search + zero-gather AVX2 narrowing when AVX2 is available, scalar otherwise.
[[nodiscard]] inline int32_t FindSortedStride16U32Dispatch(const void* records,
                                                           int32_t count,
                                                           uint32_t needle) noexcept {
    if (::algo::bitset_simd::HasVarSimdAvx2()) {
        return ::algo::bitset_simd::FindSortedStride16U32Avx2(records, count, needle);
    }
    return ::algo::bitset_simd::FindSortedStride16U32Scalar(records, count, needle);
}

} // namespace eng::algo
