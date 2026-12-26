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

[[nodiscard]] ALGO_CORE_FORCEINLINE uint32_t Pack4Int64PosSse2(const int64_t* p, const __m128i zero) noexcept {
    const __m128i a   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i b   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
    const __m128i los = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), _MM_SHUFFLE(2, 0, 2, 0)));
    const __m128i his = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), _MM_SHUFFLE(3, 1, 3, 1)));
    const __m128i gt_hi  = _mm_cmpgt_epi32(his, zero);
    const __m128i eq_hi  = _mm_cmpeq_epi32(his, zero);
    const __m128i eq_lo  = _mm_cmpeq_epi32(los, zero);
    const __m128i pos_lo = _mm_andnot_si128(eq_lo, eq_hi);
    const __m128i pos    = _mm_or_si128(gt_hi, pos_lo);
    return static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(pos)));
}

ALGO_CORE_FORCEINLINE void PackPositiveInt64RowSse2(uint64_t* dst_row, const int64_t* values,
                                                   uint32_t lim, __m128i zero) noexcept {
    uint32_t c = 0u;
    uint32_t w = 0u;
    for (; c + 64u <= lim; c += 64u, ++w) {
        const int64_t* const p = values + c;
        uint64_t word = 0ULL;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p +  0u, zero)) <<  0u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p +  4u, zero)) <<  4u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p +  8u, zero)) <<  8u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 12u, zero)) << 12u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 16u, zero)) << 16u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 20u, zero)) << 20u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 24u, zero)) << 24u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 28u, zero)) << 28u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 32u, zero)) << 32u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 36u, zero)) << 36u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 40u, zero)) << 40u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 44u, zero)) << 44u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 48u, zero)) << 48u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 52u, zero)) << 52u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 56u, zero)) << 56u;
        word |= static_cast<uint64_t>(Pack4Int64PosSse2(p + 60u, zero)) << 60u;
        dst_row[w] = word;
    }
    if (c < lim) {
        uint64_t word = 0ULL;
        uint32_t shift = 0u;
        for (; c + 4u <= lim; c += 4u, shift += 4u) {
            word |= static_cast<uint64_t>(Pack4Int64PosSse2(values + c, zero)) << shift;
        }
        for (; c < lim; ++c, ++shift) {
            if (values[c] > 0LL) {
                word |= (1ULL << shift);
            }
        }
        dst_row[w] = word;
    }
}

[[nodiscard]] ALGO_CORE_FORCEINLINE uint64_t Transpose8x8Bits(uint64_t x) noexcept {
    uint64_t t = (x ^ (x >> 7u)) & 0x00AA00AA00AA00AAULL;
    x = x ^ t ^ (t << 7u);
    t = (x ^ (x >> 14u)) & 0x0000CCCC0000CCCCULL;
    x = x ^ t ^ (t << 14u);
    t = (x ^ (x >> 28u)) & 0x00000000F0F0F0F0ULL;
    x = x ^ t ^ (t << 28u);
    return x;
}

// Input rows are zero-padded to a multiple of eight. Destination starts cleared.
ALGO_CORE_FORCEINLINE void TransposeBitMatrixWithAny(const uint64_t* row_major, uint64_t* dst,
                                                    uint8_t* any, uint32_t n, uint32_t words) noexcept {
    const size_t row_bytes = static_cast<size_t>(words) * 8u;
    const uint32_t num_bytes = (n + 7u) >> 3u;
    const auto* const rm_bytes  = reinterpret_cast<const uint8_t*>(row_major);
    auto* const       dst_bytes = reinterpret_cast<uint8_t*>(dst);

    for (uint32_t cb = 0u; cb < num_bytes; ++cb) {
        const uint32_t c0 = cb << 3u;
        const uint32_t c_rem = n - c0;
        const uint32_t c_cnt = (c_rem < 8u) ? c_rem : 8u;
        uint64_t any_acc = 0ULL;

        for (uint32_t ob = 0u; ob < num_bytes; ++ob) {
            const size_t base_off = static_cast<size_t>(ob << 3u) * row_bytes + cb;
            const uint64_t x =
                (static_cast<uint64_t>(rm_bytes[base_off + 0u * row_bytes]) <<  0u) |
                (static_cast<uint64_t>(rm_bytes[base_off + 1u * row_bytes]) <<  8u) |
                (static_cast<uint64_t>(rm_bytes[base_off + 2u * row_bytes]) << 16u) |
                (static_cast<uint64_t>(rm_bytes[base_off + 3u * row_bytes]) << 24u) |
                (static_cast<uint64_t>(rm_bytes[base_off + 4u * row_bytes]) << 32u) |
                (static_cast<uint64_t>(rm_bytes[base_off + 5u * row_bytes]) << 40u) |
                (static_cast<uint64_t>(rm_bytes[base_off + 6u * row_bytes]) << 48u) |
                (static_cast<uint64_t>(rm_bytes[base_off + 7u * row_bytes]) << 56u);
            if (x == 0ULL) continue;

            const uint64_t y = Transpose8x8Bits(x);
            any_acc |= y;

            uint8_t* const d0 = dst_bytes + static_cast<size_t>(c0) * row_bytes + ob;
            if (c_cnt == 8u) {
                d0[0u * row_bytes] = static_cast<uint8_t>(y >>  0u);
                d0[1u * row_bytes] = static_cast<uint8_t>(y >>  8u);
                d0[2u * row_bytes] = static_cast<uint8_t>(y >> 16u);
                d0[3u * row_bytes] = static_cast<uint8_t>(y >> 24u);
                d0[4u * row_bytes] = static_cast<uint8_t>(y >> 32u);
                d0[5u * row_bytes] = static_cast<uint8_t>(y >> 40u);
                d0[6u * row_bytes] = static_cast<uint8_t>(y >> 48u);
                d0[7u * row_bytes] = static_cast<uint8_t>(y >> 56u);
            } else {
                for (uint32_t j = 0u; j < c_cnt; ++j) {
                    d0[static_cast<size_t>(j) * row_bytes] = static_cast<uint8_t>(y >> (j * 8u));
                }
            }
        }

        for (uint32_t j = 0u; j < c_cnt; ++j) {
            any[c0 + j] = (((any_acc >> (j * 8u)) & 0xFFULL) != 0ULL) ? 1u : 0u;
        }
    }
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

}

namespace eng::algo {
// Preserve truncation towards zero, splitting the larger signed operand first.
[[nodiscard]] ALGO_CORE_FORCEINLINE int64_t Mul1e5Split(int64_t a, int64_t b) noexcept {
    constexpr uint64_t kHalfBias = 0x00000000B504F333ULL;
    constexpr uint64_t kRangeMax = 0x000000016A09E666ULL;
    if ((static_cast<uint64_t>(a) + kHalfBias) <= kRangeMax &&
        (static_cast<uint64_t>(b) + kHalfBias) <= kRangeMax) {
        return (a * b) / 100000LL;
    }
    const int64_t hi = (b < a) ? a : b;
    const int64_t lo = (b > a) ? a : b;
    const int64_t q  = hi / 100000LL;
    const int64_t rem = hi - q * 100000LL;
    return q * lo + (rem * lo) / 100000LL;
}

[[nodiscard]] ALGO_CORE_FORCEINLINE int32_t Floor1e5ToInt32(int64_t sum) noexcept {
    int64_t q = sum / 100000LL;
    if (sum - q * 100000LL != 0LL && sum < 0LL) --q;
    return static_cast<int32_t>(q);
}

using ::algo::FixedDiv100kExact;
using ::algo::Pack4Int64PosSse2;
using ::algo::PackPositiveInt64RowSse2;
using ::algo::Transpose8x8Bits;
using ::algo::TransposeBitMatrixWithAny;
using ::algo::FixedDiv1000Exact64;
using ::algo::FixedDiv1000Exact32;
using ::algo::SimdFindInt32_SSE2;
using ::algo::SimdAnyOf3Int32_SSE2;
using ::algo::LowerBoundStridedInt32;
}
