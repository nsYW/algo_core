#pragma once

#include "fast_primitives.h"
#include "fixed_point.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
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

[[nodiscard]] ALGO_CORE_FORCEINLINE int64_t AddWrap64(int64_t a, int64_t b) noexcept {
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}

enum class Mul1e5Policy { Plain, Identity, IdentityMagic };

template<Mul1e5Policy Policy = Mul1e5Policy::Plain>
[[nodiscard]] ALGO_CORE_FORCEINLINE int64_t Mul1e5Wrapped(int64_t a, int64_t b) noexcept {
    if constexpr (Policy == Mul1e5Policy::Identity) {
        if (a == 100000LL &&
            static_cast<uint64_t>(b) + 92233720368547ULL <= 184467440737094ULL) {
            return b;
        }
    } else if constexpr (Policy == Mul1e5Policy::IdentityMagic) {
        if (a == 100000LL && b >= -92233720368547LL && b <= 92233720368547LL) {
            return b;
        }
    }
    const int64_t prod = static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
    if constexpr (Policy == Mul1e5Policy::IdentityMagic) {
        return FixedDiv100kExact(prod);
    } else {
        return prod / 100000LL;
    }
}

[[nodiscard]] ALGO_CORE_FORCEINLINE bool High64AllZeroSse2(const uint8_t* data, int32_t n) noexcept {
    if (n <= 0) {
        return true;
    }
    if (*reinterpret_cast<const int64_t*>(data + 8) != 0LL) {
        return false;
    }
    if (n == 1) {
        return true;
    }
    int32_t i = 1;
    const __m128i zero = _mm_setzero_si128();
    for (; i + 1 < n; i += 2) {
        const __m128i e0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + static_cast<size_t>(i) * 16u));
        const __m128i e1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + static_cast<size_t>(i + 1) * 16u));
        const __m128i amts = _mm_unpackhi_epi64(e0, e1);
        const __m128i eq = _mm_cmpeq_epi32(amts, zero);
        if (_mm_movemask_epi8(eq) != 0xFFFF) {
            return false;
        }
    }
    if (i < n) {
        if (*reinterpret_cast<const int64_t*>(data + static_cast<size_t>(i) * 16u + 8u) != 0LL) {
            return false;
        }
    }
    return true;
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
        for (; i <= n - 8; i += 8) {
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
        if (i <= n - 4) {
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
        for (; i <= n - 4; i += 4) {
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
[[nodiscard]] inline int64_t FastIsqrt64Exact(int64_t x) noexcept {
    if (x <= 1LL) return x;
    const uint64_t n = static_cast<uint64_t>(x);
    const __m128d d = _mm_set_sd(static_cast<double>(n));
    uint64_t r = static_cast<uint64_t>(_mm_cvtsd_f64(_mm_sqrt_sd(d, d)));
    if (r > 3037000499ULL) r = 3037000499ULL;
    while (r * r > n) --r;
    while ((r + 1ULL) * (r + 1ULL) <= n) ++r;
    return static_cast<int64_t>(r);
}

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

[[nodiscard]] ALGO_CORE_FORCEINLINE int64_t Mul1e5Exact(int64_t a, int64_t b) noexcept {
    if (b == 0LL || a == 0LL) return 0LL;
    return Mul1e5Split(a, b);
}

[[nodiscard]] ALGO_CORE_FORCEINLINE int32_t Floor1e5ToInt32(int64_t sum) noexcept {
    int64_t q = sum / 100000LL;
    if (sum - q * 100000LL != 0LL && sum < 0LL) --q;
    return static_cast<int32_t>(q);
}

namespace vector_detail {
template <bool Subtract>
ALGO_CORE_FORCEINLINE void AccumulateI64(int64_t* dst, const int64_t* src, int32_t count) noexcept {
    int32_t i = 0;
    for (; count - i >= 4; i += 4) {
        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 2));
        const __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),     Subtract ? _mm_sub_epi64(d0, s0) : _mm_add_epi64(d0, s0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 2), Subtract ? _mm_sub_epi64(d1, s1) : _mm_add_epi64(d1, s1));
    }
    if (count - i >= 2) {
        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), Subtract ? _mm_sub_epi64(d0, s0) : _mm_add_epi64(d0, s0));
        i += 2;
    }
    if (i < count) {
        const auto d = static_cast<uint64_t>(dst[i]);
        const auto s = static_cast<uint64_t>(src[i]);
        dst[i] = static_cast<int64_t>(Subtract ? d - s : d + s);
    }
}
}

ALGO_CORE_FORCEINLINE void AddI64Sse2(int64_t* dst, const int64_t* src, int32_t count) noexcept {
    vector_detail::AccumulateI64<false>(dst, src, count);
}

ALGO_CORE_FORCEINLINE void SubI64Sse2(int64_t* dst, const int64_t* src, int32_t count) noexcept {
    vector_detail::AccumulateI64<true>(dst, src, count);
}

ALGO_CORE_FORCEINLINE void FusedAddSubI64Sse2(int64_t* dst,
                                      const int64_t* inc,
                                      const int64_t* dec,
                                      int32_t count) noexcept {
    int32_t i = 0;
    for (; count - i >= 4; i += 4) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i i0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(inc + i));
        const __m128i u0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dec + i));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 2));
        const __m128i i1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(inc + i + 2));
        const __m128i u1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dec + i + 2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),     _mm_sub_epi64(_mm_add_epi64(b0, i0), u0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 2), _mm_sub_epi64(_mm_add_epi64(b1, i1), u1));
    }
    if (count - i >= 2) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i i0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(inc + i));
        const __m128i u0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dec + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_sub_epi64(_mm_add_epi64(b0, i0), u0));
        i += 2;
    }
    if (i < count) {
        const auto sum = static_cast<uint64_t>(dst[i]) + static_cast<uint64_t>(inc[i]);
        dst[i] = static_cast<int64_t>(sum - static_cast<uint64_t>(dec[i]));
    }
}

ALGO_CORE_FORCEINLINE void MaskClearI64Sse2(int64_t* dst, const int64_t* mask, int32_t count) noexcept {
    const __m128i v_zero = _mm_setzero_si128();
    int32_t k = 0;
    for (; count - k >= 2; k += 2) {
        const __m128i vm  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask + k));
        const __m128i eq32 = _mm_cmpeq_epi32(vm, v_zero);
        const __m128i eq64 = _mm_and_si128(eq32, _mm_shuffle_epi32(eq32, 0xB1));
        const __m128i vd  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + k));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k), _mm_and_si128(vd, eq64));
    }
    if (k < count && mask[k] != 0LL) dst[k] = 0LL;
}

struct MagicDivS64 {
    int64_t  divisor = 0;
    uint64_t abs_d   = 0;
    uint64_t magic   = 0;
    uint8_t  shift   = 0;
    uint8_t  add_ind = 0;
};

inline void BuildMagicDivS64(int64_t d, MagicDivS64& out) noexcept {
    out = MagicDivS64{};
    out.divisor = d;
    if (d == 0) return;

    const uint64_t ad = (d < 0) ? (0ULL - static_cast<uint64_t>(d)) : static_cast<uint64_t>(d);
    out.abs_d = ad;
    if (ad == 1ULL) {
        out.magic   = 0ULL;
        out.shift   = 0u;
        out.add_ind = 0u;
        return;
    }
    if ((ad & (ad - 1ULL)) == 0ULL) {
#if defined(_MSC_VER) && defined(_M_X64)
        unsigned long tz = 0;
        _BitScanForward64(&tz, ad);
#else
        const auto tz = std::countr_zero(ad);
#endif
        out.magic   = 0ULL;
        out.shift   = static_cast<uint8_t>(tz);
        out.add_ind = 0u;
        return;
    }

    const eng::fixed::SignedDivMagic sm = eng::fixed::ComputeSignedDivMagic64(ad);
    out.magic   = sm.magic;
    out.shift   = sm.shift;
    out.add_ind = sm.add_num ? 1u : 0u;
}

[[nodiscard]] inline int64_t ApplyMagicDivS64(int64_t n, const MagicDivS64& m) noexcept {
    if (m.magic == 0ULL) {
        const uint64_t un = (n < 0) ? (0ULL - static_cast<uint64_t>(n)) : static_cast<uint64_t>(n);
        const uint64_t q  = un >> m.shift;
        const bool neg    = ((n ^ m.divisor) < 0);
        return neg ? static_cast<int64_t>(0ULL - q) : static_cast<int64_t>(q);
    }
#if !defined(__SIZEOF_INT128__) && !(defined(_MSC_VER) && defined(_M_X64))
    return n / m.divisor;
#else
#if defined(_MSC_VER) && defined(_M_X64)
    int64_t q = __mulh(n, static_cast<int64_t>(m.magic));
#else
    int64_t q = static_cast<int64_t>((static_cast<__int128>(n) * static_cast<int64_t>(m.magic)) >> 64);
#endif
    if (m.add_ind) {
        q = static_cast<int64_t>(static_cast<uint64_t>(q) + static_cast<uint64_t>(n));
    }
    q >>= m.shift;
    q += static_cast<int64_t>(static_cast<uint64_t>(q) >> 63u);
    return (m.divisor < 0) ? static_cast<int64_t>(0ULL - static_cast<uint64_t>(q)) : q;
#endif
}

using ::algo::FixedDiv100kExact;
using ::algo::Mul1e5Policy;
using ::algo::Mul1e5Wrapped;
using ::algo::AddWrap64;
using ::algo::High64AllZeroSse2;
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
