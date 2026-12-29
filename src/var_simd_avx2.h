#pragma once
#include <cstddef>
#include <cstdint>
#include <emmintrin.h>

namespace algo::bitset_simd {

bool HasVarSimdAvx2();

bool ScanU16ArrayAvx2(const uint16_t* beg, const uint16_t* end, uint16_t needle);
bool ScanU16ArrayScalar(const uint16_t* beg, const uint16_t* end, uint16_t needle);

__forceinline bool SimdScanU16Array(const uint16_t* beg, const uint16_t* end, uint16_t value) {
    if (!beg || !end || beg >= end) return false;
    ptrdiff_t n = end - beg;
    if (n >= 16 && HasVarSimdAvx2()) {
        return ScanU16ArrayAvx2(beg, end, value);
    }
    if (n >= 8) {
        __m128i needle = _mm_set1_epi16(static_cast<short>(value));
        const uint16_t* last = end - 8;
        for (auto* p = beg; p < last; p += 8) {
            __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            if (_mm_movemask_epi8(_mm_cmpeq_epi16(v, needle)) != 0) return true;
        }
        const auto tail = _mm_loadu_si128(reinterpret_cast<const __m128i*>(last));
        return _mm_movemask_epi8(_mm_cmpeq_epi16(tail, needle)) != 0;
    }
    if (n >= 4) {
        // Use both low halves so no zero-filled lane can match a zero ID.
        const auto a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(beg));
        const auto b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(end - 4));
        return _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_unpacklo_epi64(a, b),
                                 _mm_set1_epi16(static_cast<short>(value)))) != 0;
    }
    if (n == 1) return beg[0] == value;
    return (beg[0] == value) | (beg[1] == value) | (end[-1] == value);
}

__forceinline bool SimdScanU64Flat(const uintptr_t* arr, uint32_t cnt, uintptr_t needle) noexcept {
    const __m128i vneedle = _mm_set1_epi64x(static_cast<long long>(needle));
    uint32_t i = 0u;
    for (; i + 4u <= cnt; i += 4u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i + 2u));
        const __m128i eq0 = _mm_cmpeq_epi32(v0, vneedle);
        const __m128i eq1 = _mm_cmpeq_epi32(v1, vneedle);
        const int m0 = _mm_movemask_ps(_mm_castsi128_ps(eq0));
        const int m1 = _mm_movemask_ps(_mm_castsi128_ps(eq1));
        if (((m0 & 0x3) == 0x3) || ((m0 & 0xC) == 0xC) ||
            ((m1 & 0x3) == 0x3) || ((m1 & 0xC) == 0xC)) {
            return true;
        }
    }
    for (; i < cnt; ++i) {
        if (arr[i] == needle) return true;
    }
    return false;
}

bool BitsetHasAll256Avx2(const uint64_t state4[4], const uint64_t req4[4]);
bool BitsetHasAll256Scalar(const uint64_t state4[4], const uint64_t req4[4]);

uint32_t QueryBitset256SoaBatchAvx2(const uint64_t state4[4],
                                    const uint64_t* reqs_packed4,
                                    const uint32_t* item_ids,
                                    size_t count,
                                    uint32_t* out_matched_ids);
uint32_t QueryBitset256SoaBatchScalar(const uint64_t state4[4],
                                      const uint64_t* reqs_packed4,
                                      const uint32_t* item_ids,
                                      size_t count,
                                      uint32_t* out_matched_ids);

int32_t FindPairI32KeyAvx2(const int32_t* pairs, int32_t count, int32_t needle);
int32_t FindPairI32KeyScalar(const int32_t* pairs, int32_t count, int32_t needle);

__forceinline int32_t FindPairI32KeyFast(const int32_t* pairs, int32_t count, int32_t needle, bool has_avx2) {
    if (count <= 8 || !has_avx2) {
        for (int32_t i = 0; i < count; ++i) {
            if (pairs[static_cast<size_t>(i) * 2u] == needle) return i;
        }
        return -1;
    }
    return FindPairI32KeyAvx2(pairs, count, needle);
}

int32_t FindStride16U32KeyAvx2(const void* records, int32_t count, uint32_t needle);
int32_t FindStride16U32KeyScalar(const void* records, int32_t count, uint32_t needle);

int32_t FindSortedStride16U32Avx2(const void* records, int32_t count, uint32_t needle);
int32_t FindSortedStride16U32Scalar(const void* records, int32_t count, uint32_t needle);

int32_t ExtractNonSentinelPairIndicesAvx2(const int32_t* pairs, int32_t count, int32_t sentinel, int32_t* out_idx);
int32_t ExtractNonSentinelPairIndicesScalar(const int32_t* pairs, int32_t count, int32_t sentinel, int32_t* out_idx);

uint32_t Mt19937NextClausewitzAvx2(int32_t state[624], int32_t* idx);
uint32_t Mt19937NextClausewitzScalar(int32_t state[624], int32_t* idx);

}

namespace eng::algo {
namespace bitset_simd = ::algo::bitset_simd;
}
