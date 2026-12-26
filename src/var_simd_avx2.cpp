#if !defined(__AVX2__)
#error "var_simd_avx2.cpp MUST be compiled with /arch:AVX2"
#endif

#include "var_simd_avx2.h"
#include <cstring>
#include <immintrin.h>

namespace algo::bitset_simd {

bool ScanU16ArrayAvx2(const uint16_t* beg, const uint16_t* end, uint16_t needle) {
    if (!beg || !end || beg >= end) return false;
    ptrdiff_t n = end - beg;
    // The last full vector ends exactly at end. Previously compared lanes
    // may be inspected twice, which is harmless for a membership test.
    if (n >= 16) {
        const auto key = _mm256_set1_epi16(static_cast<short>(needle));
        const uint16_t* last = end - 16;
        for (auto* p = beg; p < last; p += 16) {
            auto values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi16(values, key))) return true;
        }
        auto tail = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(last));
        return _mm256_movemask_epi8(_mm256_cmpeq_epi16(tail, key)) != 0;
    }
    if (n >= 8) {
        const auto key = _mm_set1_epi16(static_cast<short>(needle));
        auto head = _mm_loadu_si128(reinterpret_cast<const __m128i*>(beg));
        auto tail = _mm_loadu_si128(reinterpret_cast<const __m128i*>(end - 8));
        return _mm_movemask_epi8(_mm_or_si128(
            _mm_cmpeq_epi16(head, key), _mm_cmpeq_epi16(tail, key))) != 0;
    }
    if (n >= 4) {
        // Use both low halves so no zero-filled lane can match a zero ID.
        const auto a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(beg));
        const auto b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(end - 4));
        return _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_unpacklo_epi64(a, b),
                                 _mm_set1_epi16(static_cast<short>(needle)))) != 0;
    }
    if (n == 1) return beg[0] == needle;
    return (beg[0] == needle) | (beg[1] == needle) | (end[-1] == needle);
}

bool BitsetHasAll256Avx2(const uint64_t state4[4], const uint64_t req4[4]) {
    if (!state4 || !req4) return false;
    __m256i st  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(state4));
    __m256i req = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(req4));
    __m256i missing = _mm256_andnot_si256(st, req);
    return _mm256_testz_si256(missing, missing) != 0;
}

template <bool HasOut, bool HasIds>
static inline uint32_t QueryBitset256SoaBatchAvx2Impl(const uint64_t state4[4],
                                                      const uint64_t* reqs_packed4,
                                                      const uint32_t* item_ids,
                                                      size_t count,
                                                      uint32_t* out_matched_ids) noexcept {
    const __m256i st = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(state4));
    uint32_t matched = 0u;
    size_t i = 0u;
    const size_t vec_end = count & ~size_t(3u);

    auto write_hit = [&](size_t idx) noexcept {
        if constexpr (HasIds) {
            out_matched_ids[matched++] = item_ids[idx];
        } else {
            out_matched_ids[matched++] = static_cast<uint32_t>(idx);
        }
    };

    for (; i < vec_end; i += 4u) {
        const uint64_t* p = reqs_packed4 + i * 4u;
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0u));
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4u));
        const __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8u));
        const __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 12u));
        const __m256i m0 = _mm256_andnot_si256(st, r0);
        const __m256i m1 = _mm256_andnot_si256(st, r1);
        const __m256i m2 = _mm256_andnot_si256(st, r2);
        const __m256i m3 = _mm256_andnot_si256(st, r3);
        const uint32_t h0 = static_cast<uint32_t>(_mm256_testz_si256(m0, m0) != 0);
        const uint32_t h1 = static_cast<uint32_t>(_mm256_testz_si256(m1, m1) != 0);
        const uint32_t h2 = static_cast<uint32_t>(_mm256_testz_si256(m2, m2) != 0);
        const uint32_t h3 = static_cast<uint32_t>(_mm256_testz_si256(m3, m3) != 0);
        if constexpr (HasOut) {
            const uint32_t m = h0 | (h1 << 1) | (h2 << 2) | (h3 << 3);
            if (m != 0u) {
                if (m & 1u) write_hit(i + 0u);
                if (m & 2u) write_hit(i + 1u);
                if (m & 4u) write_hit(i + 2u);
                if (m & 8u) write_hit(i + 3u);
            }
        } else {
            matched += (h0 + h1) + (h2 + h3);
        }
    }
    for (; i < count; ++i) {
        const __m256i req = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(reqs_packed4 + i * 4u));
        const __m256i missing = _mm256_andnot_si256(st, req);
        if (_mm256_testz_si256(missing, missing) != 0) {
            if constexpr (HasOut) {
                write_hit(i);
            } else {
                ++matched;
            }
        }
    }
    return matched;
}

uint32_t QueryBitset256SoaBatchAvx2(const uint64_t state4[4],
                                    const uint64_t* reqs_packed4,
                                    const uint32_t* item_ids,
                                    size_t count,
                                    uint32_t* out_matched_ids) {
    if (!state4 || !reqs_packed4 || count == 0u) return 0u;
    if (!out_matched_ids) {
        return QueryBitset256SoaBatchAvx2Impl<false, false>(state4, reqs_packed4, nullptr, count, nullptr);
    }
    if (item_ids) {
        return QueryBitset256SoaBatchAvx2Impl<true, true>(state4, reqs_packed4, item_ids, count, out_matched_ids);
    }
    return QueryBitset256SoaBatchAvx2Impl<true, false>(state4, reqs_packed4, nullptr, count, out_matched_ids);
}

int32_t FindPairI32KeyAvx2(const int32_t* pairs, int32_t count, int32_t needle) {
    if (!pairs || count <= 0) return -1;
    const __m256i v_needle = _mm256_set1_epi32(needle);
    int32_t i = 0;
    for (; count - i >= 8; i += 8) {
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
    if (count - i >= 4) {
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

static inline int32_t FindStride16U32KeyAvx2Impl(const uint8_t* base, int32_t count, uint32_t needle) {
    const __m256i v_needle = _mm256_set1_epi32(static_cast<int32_t>(needle));
    int32_t i = 0;
    for (; i <= count - 8; i += 8) {
        const float* p = reinterpret_cast<const float*>(base + static_cast<size_t>(i) * 16u);
        const __m256 v0 = _mm256_loadu_ps(p + 0);
        const __m256 v1 = _mm256_loadu_ps(p + 8);
        const __m256 v2 = _mm256_loadu_ps(p + 16);
        const __m256 v3 = _mm256_loadu_ps(p + 24);
        const __m256 s01 = _mm256_shuffle_ps(v0, v1, 0x88);
        const __m256 s23 = _mm256_shuffle_ps(v2, v3, 0x88);
        const __m256 packed = _mm256_shuffle_ps(s01, s23, 0x88);
        const __m256i cmp = _mm256_cmpeq_epi32(_mm256_castps_si256(packed), v_needle);
        const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(cmp)));
        if (mask != 0u) {
            const uint32_t even_m = mask & 0x0Fu;
            const uint32_t odd_m  = mask >> 4;
            const uint32_t even_o = even_m ? (_tzcnt_u32(even_m) << 1) : 8u;
            const uint32_t odd_o  = odd_m  ? ((_tzcnt_u32(odd_m) << 1) + 1u) : 8u;
            return i + static_cast<int32_t>(even_o < odd_o ? even_o : odd_o);
        }
    }
    if (i <= count - 4) {
        const float* p = reinterpret_cast<const float*>(base + static_cast<size_t>(i) * 16u);
        const __m256 v0 = _mm256_loadu_ps(p + 0);
        const __m256 v1 = _mm256_loadu_ps(p + 8);
        const __m256 s01 = _mm256_shuffle_ps(v0, v1, 0x88);
        const __m256i cmp = _mm256_cmpeq_epi32(_mm256_castps_si256(s01), v_needle);
        const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(cmp))) & 0x55u;
        if (mask != 0u) {
            const uint32_t even_m = mask & 0x05u;
            const uint32_t odd_m  = (mask >> 4) & 0x05u;
            const uint32_t even_o = even_m ? _tzcnt_u32(even_m) : 4u;
            const uint32_t odd_o  = odd_m  ? (_tzcnt_u32(odd_m) + 1u) : 4u;
            return i + static_cast<int32_t>(even_o < odd_o ? even_o : odd_o);
        }
        i += 4;
    }
    for (; i < count; ++i) {
        uint32_t k = 0u;
        std::memcpy(&k, base + static_cast<size_t>(i) * 16u, sizeof(uint32_t));
        if (k == needle) {
            return i;
        }
    }
    return -1;
}

int32_t FindStride16U32KeyAvx2(const void* records, int32_t count, uint32_t needle) {
    if (!records || count <= 0) return -1;
    return FindStride16U32KeyAvx2Impl(static_cast<const uint8_t*>(records), count, needle);
}

int32_t FindSortedStride16U32Avx2(const void* records, int32_t count, uint32_t needle) {
    if (!records || count <= 0) return -1;
    const auto* base = static_cast<const uint8_t*>(records);
    if (count <= 16) {
        return FindStride16U32KeyAvx2Impl(base, count, needle);
    }
    size_t lo = 0u;
    size_t len = static_cast<size_t>(count);
    while (len > 15u) {
        const size_t half = len >> 1;
        uint32_t mid_key = 0u;
        std::memcpy(&mid_key, base + (lo + half) * 16u, sizeof(uint32_t));
        lo = (mid_key < needle) ? (lo + half) : lo;
        len -= half;
    }
    const size_t total = static_cast<size_t>(count);
    const size_t rem = (lo + len < total) ? (len + 1u) : len;
    const int32_t rel = FindStride16U32KeyAvx2Impl(base + lo * 16u, static_cast<int32_t>(rem), needle);
    return (rel >= 0) ? (static_cast<int32_t>(lo) + rel) : -1;
}

int32_t ExtractNonSentinelPairIndicesAvx2(const int32_t* pairs, int32_t count, int32_t sentinel, int32_t* out_idx) {
    if (!pairs || !out_idx || count <= 0) return 0;
    const __m256i v_sent = _mm256_set1_epi32(sentinel);
    int32_t n = 0;
    int32_t i = 0;
    for (; count - i >= 8; i += 8) {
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
    for (; count - i >= 4; i += 4) {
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
    if (!state || !idx) return 0u;
    int32_t cur_idx = *idx;
    if (cur_idx < 0 || cur_idx >= 624) {
        cur_idx %= 624;
        if (cur_idx < 0) cur_idx += 624;
    }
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
