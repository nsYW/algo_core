#pragma once

#include "fast_primitives.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

#ifndef ALGO_CORE_FORCEINLINE
#if defined(_MSC_VER)
#define ALGO_CORE_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define ALGO_CORE_FORCEINLINE inline __attribute__((always_inline))
#else
#define ALGO_CORE_FORCEINLINE inline
#endif
#endif

namespace algo {

using ::eng::algo::ExactISqrt32;
using ::eng::algo::ExactISqrt64;

[[nodiscard]] ALGO_CORE_FORCEINLINE int64_t FixedDiv100kExact(int64_t num) noexcept {
    constexpr int64_t kMul = 0x29F16B11C6D1E109LL;
    constexpr int kShift = 14;
#if defined(_MSC_VER) && defined(_M_X64)
    const int64_t hi = __mulh(num, kMul);
    const int64_t s  = hi >> kShift;
    return s + static_cast<int64_t>(static_cast<uint64_t>(s) >> 63);
#elif defined(__SIZEOF_INT128__)
    const __int128 prod = static_cast<__int128>(num) * static_cast<__int128>(kMul);
    const int64_t hi = static_cast<int64_t>(prod >> 64);
    const int64_t s  = hi >> kShift;
    return s + static_cast<int64_t>(static_cast<uint64_t>(s) >> 63);
#else
    return num / 100000LL;
#endif
}

[[nodiscard]] ALGO_CORE_FORCEINLINE int64_t FixedDiv1000Exact64(int64_t num) noexcept {
    constexpr int64_t kMul = 0x20C49BA5E353F7CFLL;
    constexpr int kShift = 7;
#if defined(_MSC_VER) && defined(_M_X64)
    const int64_t hi = __mulh(num, kMul);
    const int64_t s  = hi >> kShift;
    return s + static_cast<int64_t>(static_cast<uint64_t>(s) >> 63);
#elif defined(__SIZEOF_INT128__)
    const __int128 prod = static_cast<__int128>(num) * static_cast<__int128>(kMul);
    const int64_t hi = static_cast<int64_t>(prod >> 64);
    const int64_t s  = hi >> kShift;
    return s + static_cast<int64_t>(static_cast<uint64_t>(s) >> 63);
#else
    return num / 1000LL;
#endif
}

[[nodiscard]] ALGO_CORE_FORCEINLINE int32_t FixedDiv1000Exact32(int32_t num) noexcept {
    constexpr int64_t kMul = 0x10624DD3LL;
    constexpr int kShift = 6;
    const int64_t prod = static_cast<int64_t>(num) * kMul;
    const int32_t s = static_cast<int32_t>(prod >> (32 + kShift));
    return s + static_cast<int32_t>(static_cast<uint32_t>(s) >> 31);
}

[[nodiscard]] ALGO_CORE_FORCEINLINE int32_t SimdFindInt32_SSE2(
    const int32_t* data, int32_t n, int32_t target) noexcept {
    if (!data || n <= 0) {
        return -1;
    }
    int32_t i = 0;
    if (n >= 4) {
        const __m128i needle = _mm_set1_epi32(target);
        for (; i + 8 <= n; i += 8) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i + 4));
            const int m0 = _mm_movemask_epi8(_mm_cmpeq_epi32(v0, needle));
            if (m0 != 0) {
#if defined(_MSC_VER)
                unsigned long bit = 0;
                _BitScanForward(&bit, static_cast<unsigned long>(m0));
                return i + static_cast<int32_t>(bit >> 2);
#else
                return i + static_cast<int32_t>(std::countr_zero(static_cast<unsigned int>(m0)) >> 2);
#endif
            }
            const int m1 = _mm_movemask_epi8(_mm_cmpeq_epi32(v1, needle));
            if (m1 != 0) {
#if defined(_MSC_VER)
                unsigned long bit = 0;
                _BitScanForward(&bit, static_cast<unsigned long>(m1));
                return i + 4 + static_cast<int32_t>(bit >> 2);
#else
                return i + 4 + static_cast<int32_t>(std::countr_zero(static_cast<unsigned int>(m1)) >> 2);
#endif
            }
        }
        if (i + 4 <= n) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i));
            const int m0 = _mm_movemask_epi8(_mm_cmpeq_epi32(v0, needle));
            if (m0 != 0) {
#if defined(_MSC_VER)
                unsigned long bit = 0;
                _BitScanForward(&bit, static_cast<unsigned long>(m0));
                return i + static_cast<int32_t>(bit >> 2);
#else
                return i + static_cast<int32_t>(std::countr_zero(static_cast<unsigned int>(m0)) >> 2);
#endif
            }
            i += 4;
        }
    }
    for (; i < n; ++i) {
        if (data[i] == target) {
            return i;
        }
    }
    return -1;
}

[[nodiscard]] ALGO_CORE_FORCEINLINE bool SimdAnyOf3Int32_SSE2(
    const int32_t* data, int32_t n, int32_t a, int32_t b, int32_t c) noexcept {
    if (!data || n <= 0) {
        return false;
    }
    int32_t i = 0;
    if (n >= 4) {
        const __m128i va = _mm_set1_epi32(a);
        const __m128i vb = _mm_set1_epi32(b);
        const __m128i vc = _mm_set1_epi32(c);
        for (; i + 4 <= n; i += 4) {
            const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i));
            const __m128i m = _mm_or_si128(
                _mm_or_si128(_mm_cmpeq_epi32(x, va), _mm_cmpeq_epi32(x, vb)),
                _mm_cmpeq_epi32(x, vc));
            if (_mm_movemask_epi8(m) != 0) {
                return true;
            }
        }
    }
    for (; i < n; ++i) {
        const int32_t x = data[i];
        if (x == a || x == b || x == c) {
            return true;
        }
    }
    return false;
}

// Branchless lower_bound on sorted strided records with int32_t key at byte offset `key_off`.
[[nodiscard]] ALGO_CORE_FORCEINLINE int32_t LowerBoundStridedInt32(
    const uint8_t* base, int32_t count, size_t stride, size_t key_off, int32_t key) noexcept {
    if (!base || count <= 0) {
        return 0;
    }
    const uint8_t* const key_base = base + key_off;
    size_t lo  = 0u;
    size_t len = static_cast<size_t>(count);
    while (len > 1u) {
        const size_t half = len >> 1;
        int32_t mid_key = 0;
        std::memcpy(&mid_key, key_base + (lo + half) * stride, sizeof(int32_t));
        lo  = (mid_key < key) ? (lo + half) : lo;
        len -= half;
    }
    int32_t final_key = 0;
    std::memcpy(&final_key, key_base + lo * stride, sizeof(int32_t));
    return static_cast<int32_t>(lo + static_cast<size_t>(final_key < key));
}

} // namespace algo

namespace eng::algo {
using ::algo::FixedDiv100kExact;
using ::algo::FixedDiv1000Exact64;
using ::algo::FixedDiv1000Exact32;
using ::algo::SimdFindInt32_SSE2;
using ::algo::SimdAnyOf3Int32_SSE2;
using ::algo::LowerBoundStridedInt32;
} // namespace eng::algo
