#pragma once
// -----------------------------------------------------------------------------
// algo_core: Bit-exact fixed-point division, exact integer sqrt, baseline SSE2
// int32 array scanners, and branchless strided lower_bound.
// Strictly header-only C++20, Win7-safe, baseline x86-64 / SSE2 safe,
// 100% deterministic, zero AVX2 requirement.
// -----------------------------------------------------------------------------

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

// 100% bit-exact floor(sqrt(x)) for all uint32_t / uint64_t (re-exported from fast_primitives.h).
using ::eng::algo::ExactISqrt32;
using ::eng::algo::ExactISqrt64;

// -----------------------------------------------------------------------------
// FixedDiv100kExact(int64_t num)
// 100% bit-exact 0-IDIV signed division by 100000 across the full int64_t range
// [INT64_MIN, INT64_MAX], matching `num / 100000LL` bit-for-bit.
// Granlund-Montgomery signed magic: M = 0x29F16B11C6D1E109, shift = 14, add = 0.
// -----------------------------------------------------------------------------
[[nodiscard]] ALGO_CORE_FORCEINLINE int64_t FixedDiv100kExact(int64_t num) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    const int64_t hi = __mulh(num, 0x29F16B11C6D1E109LL);
    const int64_t s  = hi >> 14;
    return s + static_cast<int64_t>(static_cast<uint64_t>(s) >> 63);
#elif defined(__SIZEOF_INT128__)
    const __int128 prod = static_cast<__int128>(num) * static_cast<__int128>(0x29F16B11C6D1E109LL);
    const int64_t hi = static_cast<int64_t>(prod >> 64);
    const int64_t s  = hi >> 14;
    return s + static_cast<int64_t>(static_cast<uint64_t>(s) >> 63);
#else
    return num / 100000LL;
#endif
}

// -----------------------------------------------------------------------------
// SimdFindInt32_SSE2(data, n, target)
// 8-wide unrolled unaligned SSE2 linear scan for int32_t.
// Returns the first matching index in [0, n), or -1 if absent.
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// SimdAnyOf3Int32_SSE2(data, n, a, b, c)
// Single-pass 4-wide unaligned SSE2 membership check for 3 int32_t keys at once.
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// LowerBoundStridedInt32(base, count, stride, key_off, key)
// Branchless CMOV lower_bound over sorted strided structs holding a signed
// int32_t key at byte offset `key_off` within each `stride`-byte element.
// Returns index in [0, count] of the first element with elem.key >= key
// (or 0 if !base || count <= 0).
// -----------------------------------------------------------------------------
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
using ::algo::SimdFindInt32_SSE2;
using ::algo::SimdAnyOf3Int32_SSE2;
using ::algo::LowerBoundStridedInt32;
} // namespace eng::algo
