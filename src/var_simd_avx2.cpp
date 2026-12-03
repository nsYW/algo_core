#if !defined(__AVX2__)
#error "var_simd_avx2.cpp MUST be compiled with /arch:AVX2"
#endif

#include "var_simd_avx2.h"
#include <immintrin.h>

namespace eu4_var_simd {

bool ScanU16ArrayAvx2(const uint16_t* beg, const uint16_t* end, uint16_t needle) {
    if (!beg || beg >= end) return false;
    ptrdiff_t n = end - beg;
    const uint16_t* p = beg;

    if (n >= 16) {
        const __m256i v_needle = _mm256_set1_epi16(static_cast<short>(needle));
        const uint16_t* vec_end = beg + (n & ~ptrdiff_t(15));
        for (; p < vec_end; p += 16) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi16(v, v_needle)) != 0) {
                return true;
            }
        }
    }
    if (end - p >= 8) {
        const __m128i v_needle128 = _mm_set1_epi16(static_cast<short>(needle));
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        if (_mm_movemask_epi8(_mm_cmpeq_epi16(v, v_needle128)) != 0) {
            return true;
        }
        p += 8;
    }
    for (; p < end; ++p) {
        if (*p == needle) return true;
    }
    return false;
}

bool BitsetHasAll256Avx2(const uint64_t state4[4], const uint64_t req4[4]) {
    __m256i st  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(state4));
    __m256i req = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(req4));
    __m256i missing = _mm256_andnot_si256(st, req);
    return _mm256_testz_si256(missing, missing) != 0;
}

int32_t FindPairI32KeyAvx2(const int32_t* pairs, int32_t count, int32_t needle) {
    if (!pairs || count <= 0) return -1;
    const __m256i v_needle = _mm256_set1_epi32(needle);
    int32_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pairs + static_cast<size_t>(i) * 2u));
        const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_needle)))) & 0x55u;
        if (m0 != 0u) {
            return i + static_cast<int32_t>(_tzcnt_u32(m0) >> 1);
        }
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pairs + static_cast<size_t>(i + 4) * 2u));
        const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_needle)))) & 0x55u;
        if (m1 != 0u) {
            return i + 4 + static_cast<int32_t>(_tzcnt_u32(m1) >> 1);
        }
    }
    if (i + 4 <= count) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pairs + static_cast<size_t>(i) * 2u));
        const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_needle)))) & 0x55u;
        if (m0 != 0u) {
            return i + static_cast<int32_t>(_tzcnt_u32(m0) >> 1);
        }
        i += 4;
    }
    for (; i < count; ++i) {
        if (pairs[static_cast<size_t>(i) * 2u] == needle) return i;
    }
    return -1;
}

int32_t ExtractNonSentinelPairIndicesAvx2(const int32_t* pairs, int32_t count, int32_t sentinel, int32_t* out_idx) {
    if (!pairs || !out_idx || count <= 0) return 0;
    const __m256i v_sent = _mm256_set1_epi32(sentinel);
    int32_t n = 0;
    int32_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pairs + static_cast<size_t>(i) * 2u));
        uint32_t ne0 = (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_sent)))) & 0x55u) ^ 0x55u;
        while (ne0 != 0u) {
            out_idx[n++] = i + static_cast<int32_t>(_tzcnt_u32(ne0) >> 1);
            ne0 &= (ne0 - 1u);
        }
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pairs + static_cast<size_t>(i + 4) * 2u));
        uint32_t ne1 = (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_sent)))) & 0x55u) ^ 0x55u;
        while (ne1 != 0u) {
            out_idx[n++] = i + 4 + static_cast<int32_t>(_tzcnt_u32(ne1) >> 1);
            ne1 &= (ne1 - 1u);
        }
    }
    for (; i + 4 <= count; i += 4) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pairs + static_cast<size_t>(i) * 2u));
        uint32_t ne0 = (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_sent)))) & 0x55u) ^ 0x55u;
        while (ne0 != 0u) {
            out_idx[n++] = i + static_cast<int32_t>(_tzcnt_u32(ne0) >> 1);
            ne0 &= (ne0 - 1u);
        }
    }
    for (; i < count; ++i) {
        if (pairs[static_cast<size_t>(i) * 2u] != sentinel) {
            out_idx[n++] = i;
        }
    }
    return n;
}

uint32_t Mt19937NextClausewitzAvx2(int32_t state[624], int32_t* idx) {
    int32_t cur_idx = *idx;
    if (cur_idx == 0) {
        const __m256i v_hi   = _mm256_set1_epi32(static_cast<int32_t>(0x80000000u));
        const __m256i v_lo   = _mm256_set1_epi32(0x7FFFFFFF);
        const __m256i v_odd  = _mm256_set1_epi32(static_cast<int32_t>(0x80000001u));
        const __m256i v_one  = _mm256_set1_epi32(1);
        const __m256i v_mat  = _mm256_set1_epi32(static_cast<int32_t>(0x9908B0DFu));

        auto twist8 = [&](int32_t* dst, const int32_t* cur_p, const int32_t* nxt_p, const int32_t* m_p) {
            const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur_p));
            const __m256i n = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nxt_p));
            const __m256i m = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m_p));
            const __m256i y = _mm256_or_si256(_mm256_and_si256(c, v_hi), _mm256_and_si256(n, v_lo));
            const __m256i shifted = _mm256_srai_epi32(y, 1);
            const __m256i cond = _mm256_cmpeq_epi32(_mm256_and_si256(y, v_odd), v_one);
            const __m256i v = _mm256_xor_si256(_mm256_xor_si256(shifted, m), _mm256_and_si256(cond, v_mat));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v);
        };

        int32_t i = 0;
        for (; i + 8 <= 227; i += 8) {
            twist8(state + i, state + i, state + i + 1, state + i + 397);
        }
        for (; i < 227; ++i) {
            const int32_t y = (state[i] & static_cast<int32_t>(0x80000000u)) | (state[i + 1] & 0x7FFFFFFF);
            int32_t v = (y >> 1) ^ state[i + 397];
            if ((y & static_cast<int32_t>(0x80000001u)) == 1) v ^= static_cast<int32_t>(0x9908B0DFu);
            state[i] = v;
        }
        for (; i + 8 <= 623; i += 8) {
            twist8(state + i, state + i, state + i + 1, state + i - 227);
        }
        for (; i < 623; ++i) {
            const int32_t y = (state[i] & static_cast<int32_t>(0x80000000u)) | (state[i + 1] & 0x7FFFFFFF);
            int32_t v = (y >> 1) ^ state[i - 227];
            if ((y & static_cast<int32_t>(0x80000001u)) == 1) v ^= static_cast<int32_t>(0x9908B0DFu);
            state[i] = v;
        }
        {
            const int32_t y = (state[623] & static_cast<int32_t>(0x80000000u)) | (state[0] & 0x7FFFFFFF);
            int32_t v = (y >> 1) ^ state[396];
            if ((y & static_cast<int32_t>(0x80000001u)) == 1) v ^= static_cast<int32_t>(0x9908B0DFu);
            state[623] = v;
        }
    }
    int32_t y = state[cur_idx];
    y ^= (y >> 11);
    y ^= static_cast<int32_t>((static_cast<uint32_t>(y) & 0xFF3A58ADu) << 7);
    y ^= static_cast<int32_t>((static_cast<uint32_t>(y) & 0xFFFFDF8Cu) << 15);
    y ^= (y >> 18);
    int32_t next_idx = cur_idx + 1;
    if (next_idx >= 624) next_idx %= 624;
    *idx = next_idx;
    return static_cast<uint32_t>(y);
}

}
