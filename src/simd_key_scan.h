#pragma once

#include "exact_fixed_math.h"
#include <immintrin.h>

namespace eng::algo {
namespace key_scan_detail {

#if defined(_MSC_VER)
#define ALGO_KEY_AVX2 __declspec(noinline)
#else
#define ALGO_KEY_AVX2 __attribute__((noinline, target("avx2")))
#endif

ALGO_CORE_FORCEINLINE bool ScanForward(unsigned long* bit, unsigned int mask) noexcept {
#if defined(_MSC_VER)
    return _BitScanForward(bit, mask) != 0;
#else
    if (!mask) return false;
    *bit = static_cast<unsigned long>(std::countr_zero(mask));
    return true;
#endif
}

ALGO_KEY_AVX2 inline int32_t FindInt32KeySimdAvx2(const int32_t* keys, int32_t count, int32_t target) noexcept {
    // This entry is dispatched only for count >= 32. The final vector can
    // overlap already rejected lanes and always ends inside the array.
    const __m256i vtarget = _mm256_set1_epi32(target);
    int32_t i = 0;
    for (; i <= count - 16; i += 16) {
        const __m256i v0   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(keys + i));
        const __m256i v1   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(keys + i + 8));
        const __m256i c0   = _mm256_cmpeq_epi32(v0, vtarget);
        const __m256i c1   = _mm256_cmpeq_epi32(v1, vtarget);
        const __m256i both = _mm256_or_si256(c0, c1);
        if (_mm256_movemask_ps(_mm256_castsi256_ps(both)) != 0) {
            const int m0 = _mm256_movemask_ps(_mm256_castsi256_ps(c0));
            if (m0 != 0) {
                unsigned long bit = 0;
                ScanForward(&bit, static_cast<unsigned long>(m0));
                _mm256_zeroupper();
                return i + static_cast<int32_t>(bit);
            }
            const int m1 = _mm256_movemask_ps(_mm256_castsi256_ps(c1));
            unsigned long bit = 0;
            ScanForward(&bit, static_cast<unsigned long>(m1));
            _mm256_zeroupper();
            return i + 8 + static_cast<int32_t>(bit);
        }
    }
    for (; i < count; i += 8) {
        if (i >= count - 8) i = count - 8;
        const __m256i v   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(keys + i));
        const __m256i cmp = _mm256_cmpeq_epi32(v, vtarget);
        const int mask    = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
        if (mask != 0) {
            unsigned long bit = 0;
            ScanForward(&bit, static_cast<unsigned long>(mask));
            _mm256_zeroupper();
            return i + static_cast<int32_t>(bit);
        }
    }
    _mm256_zeroupper();
    return -1;
}

// Scan two keys in one pass. Duplicates must keep their first
// position, including when both requested IDs are identical. The last
// vector may overlap previously visited keys but never crosses the array.
ALGO_KEY_AVX2 inline void FindDualAvx2(const int32_t* keys, int32_t count,
                                              int32_t key_a, int32_t key_b,
                                              int32_t& out_a, int32_t& out_b) noexcept {
    const __m256i a = _mm256_set1_epi32(key_a);
    const __m256i b = _mm256_set1_epi32(key_b);
    int32_t ia = -1, ib = -1;
    for (int32_t i = 0; ; i += 8) {
        const int32_t pos = i < count - 8 ? i : count - 8;
        const auto data = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(keys + pos));
        const auto ma = _mm256_cmpeq_epi32(data, a);
        const auto mb = _mm256_cmpeq_epi32(data, b);
        if (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(ma, mb)))) {
            unsigned long bit;
            if (ia < 0 && ScanForward(&bit, _mm256_movemask_ps(_mm256_castsi256_ps(ma))))
                ia = pos + static_cast<int32_t>(bit);
            if (ib < 0 && ScanForward(&bit, _mm256_movemask_ps(_mm256_castsi256_ps(mb))))
                ib = pos + static_cast<int32_t>(bit);
            if (ia >= 0 && ib >= 0) break;
        }
        if (i >= count - 8) break;
    }
    _mm256_zeroupper();
    out_a = ia;
    out_b = ib;
}

#undef ALGO_KEY_AVX2
} // namespace key_scan_detail

ALGO_CORE_FORCEINLINE int32_t FindInt32KeySimd(const int32_t* keys, int32_t count, int32_t target, bool has_avx2) noexcept {
    if (!keys || count <= 0) return -1;
    if (count >= 32 && has_avx2) {
        return key_scan_detail::FindInt32KeySimdAvx2(keys, count, target);
    }
    const __m128i vtarget = _mm_set1_epi32(target);
    int32_t i = 0;
    for (; i <= count - 8; i += 8) {
        const __m128i v0   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(keys + i));
        const __m128i v1   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(keys + i + 4));
        const __m128i c0   = _mm_cmpeq_epi32(v0, vtarget);
        const __m128i c1   = _mm_cmpeq_epi32(v1, vtarget);
        const __m128i both = _mm_or_si128(c0, c1);
        if (_mm_movemask_ps(_mm_castsi128_ps(both)) != 0) {
            const int m0 = _mm_movemask_ps(_mm_castsi128_ps(c0));
            if (m0 != 0) {
                unsigned long bit = 0;
                key_scan_detail::ScanForward(&bit, static_cast<unsigned long>(m0));
                return i + static_cast<int32_t>(bit);
            }
            const int m1 = _mm_movemask_ps(_mm_castsi128_ps(c1));
            unsigned long bit = 0;
            key_scan_detail::ScanForward(&bit, static_cast<unsigned long>(m1));
            return i + 4 + static_cast<int32_t>(bit);
        }
    }
    for (; i <= count - 4; i += 4) {
        const __m128i v   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(keys + i));
        const __m128i cmp = _mm_cmpeq_epi32(v, vtarget);
        const int mask    = _mm_movemask_ps(_mm_castsi128_ps(cmp));
        if (mask != 0) {
            unsigned long bit = 0;
            key_scan_detail::ScanForward(&bit, static_cast<unsigned long>(mask));
            return i + static_cast<int32_t>(bit);
        }
    }
    for (; i < count; ++i) {
        if (keys[i] == target) return i;
    }
    return -1;
}

ALGO_CORE_FORCEINLINE void FindDualInt32KeySimd(const int32_t* keys,
                          int32_t count,
                          int32_t key_a,
                          int32_t key_b,
                          int32_t& out_idx_a,
                          int32_t& out_idx_b, bool has_avx2) noexcept {
    if (keys && count >= 32 && has_avx2) {
        key_scan_detail::FindDualAvx2(keys, count, key_a, key_b, out_idx_a, out_idx_b);
        return;
    }
    int32_t ia = -1, ib = -1;
    if (keys && count >= 8) {
        const __m128i va = _mm_set1_epi32(key_a);
        const __m128i vb = _mm_set1_epi32(key_b);
        for (int32_t i = 0; ; i += 8) {
            const int32_t pos = i < count - 8 ? i : count - 8;
            const auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(keys + pos));
            const auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(keys + pos + 4));
            // Equal lanes are -1 and others zero, so packing preserves each
            // match as two adjacent set bits in the byte mask.
            const auto ma = _mm_packs_epi32(_mm_cmpeq_epi32(lo, va), _mm_cmpeq_epi32(hi, va));
            const auto mb = _mm_packs_epi32(_mm_cmpeq_epi32(lo, vb), _mm_cmpeq_epi32(hi, vb));
            if (_mm_movemask_epi8(_mm_or_si128(ma, mb))) {
                unsigned long bit;
                if (ia < 0 && key_scan_detail::ScanForward(&bit, _mm_movemask_epi8(ma)))
                    ia = pos + static_cast<int32_t>(bit >> 1);
                if (ib < 0 && key_scan_detail::ScanForward(&bit, _mm_movemask_epi8(mb)))
                    ib = pos + static_cast<int32_t>(bit >> 1);
                if (ia >= 0 && ib >= 0) break;
            }
            if (i >= count - 8) break;
        }
    } else if (keys) {
        for (int32_t i = 0; i < count; ++i) {
            if (ia < 0 && keys[i] == key_a) ia = i;
            if (ib < 0 && keys[i] == key_b) ib = i;
        }
    }
    out_idx_a = ia;
    out_idx_b = ib;
}

ALGO_CORE_FORCEINLINE uint8_t FindUint16KeySse2(const uint16_t* arr, int32_t count, uint16_t target) noexcept {
    if (!arr || count <= 0) return 0u;
    const __m128i vtarget = _mm_set1_epi16(static_cast<short>(target));
    int32_t i = 0;
    for (; i <= count - 8; i += 8) {
        const __m128i v   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i));
        const __m128i cmp = _mm_cmpeq_epi16(v, vtarget);
        if (_mm_movemask_epi8(cmp) != 0) {
            return 1u;
        }
    }
    for (; i < count; ++i) {
        if (arr[i] == target) return 1u;
    }
    return 0u;
}

ALGO_CORE_FORCEINLINE int32_t FindPtrIndexSse2(const void* const* arr, int32_t count, const void* target) noexcept {
    if (!arr || count <= 0) return -1;
    const __m128i vt = _mm_set1_epi64x(static_cast<long long>(reinterpret_cast<uintptr_t>(target)));
    int32_t i = 0;
    for (; i <= count - 8; i += 8) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i + 2));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i + 4));
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i + 6));
        const int m0 = _mm_movemask_epi8(_mm_cmpeq_epi32(v0, vt));
        if ((m0 & 0x00FF) == 0x00FF) return i;
        if ((m0 & 0xFF00) == 0xFF00) return i + 1;
        const int m1 = _mm_movemask_epi8(_mm_cmpeq_epi32(v1, vt));
        if ((m1 & 0x00FF) == 0x00FF) return i + 2;
        if ((m1 & 0xFF00) == 0xFF00) return i + 3;
        const int m2 = _mm_movemask_epi8(_mm_cmpeq_epi32(v2, vt));
        if ((m2 & 0x00FF) == 0x00FF) return i + 4;
        if ((m2 & 0xFF00) == 0xFF00) return i + 5;
        const int m3 = _mm_movemask_epi8(_mm_cmpeq_epi32(v3, vt));
        if ((m3 & 0x00FF) == 0x00FF) return i + 6;
        if ((m3 & 0xFF00) == 0xFF00) return i + 7;
    }
    for (; i < count; ++i) {
        if (arr[i] == target) return i;
    }
    return -1;
}

[[nodiscard]] ALGO_CORE_FORCEINLINE int32_t FindUint64KeySse2(const uint64_t* arr, int32_t count, uint64_t target) noexcept {
    if (!arr || count <= 0) return -1;
    const uint32_t lo = static_cast<uint32_t>(target);
    const uint32_t hi = static_cast<uint32_t>(target >> 32u);
    const __m128i v_tgt = _mm_set_epi32(
        static_cast<int>(hi), static_cast<int>(lo),
        static_cast<int>(hi), static_cast<int>(lo));

    int32_t i = 0;
    for (; i <= count - 4; i += 4) {
        const __m128i v0  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i));
        const __m128i v1  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i + 2));
        const __m128i eq0 = _mm_cmpeq_epi32(v0, v_tgt);
        const __m128i eq1 = _mm_cmpeq_epi32(v1, v_tgt);
        const int m0 = _mm_movemask_ps(_mm_castsi128_ps(eq0));
        const int m1 = _mm_movemask_ps(_mm_castsi128_ps(eq1));
        if ((m0 | m1) != 0) {
            const int hit0 = m0 & (m0 >> 1) & 0x05;
            const int hit1 = m1 & (m1 >> 1) & 0x05;
            if ((hit0 | hit1) != 0) [[unlikely]] {
                if (hit0 & 0x01) return i;
                if (hit0 & 0x04) return i + 1;
                if (hit1 & 0x01) return i + 2;
                return i + 3;
            }
        }
    }
    for (; i <= count - 2; i += 2) {
        const __m128i v  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i));
        const __m128i eq = _mm_cmpeq_epi32(v, v_tgt);
        const int m = _mm_movemask_ps(_mm_castsi128_ps(eq));
        if ((m & 0x03) == 0x03) return i;
        if ((m & 0x0C) == 0x0C) return i + 1;
    }
    if (i < count && arr[i] == target) return i;
    return -1;
}

template <uint8_t Threshold>
[[nodiscard]] inline int32_t ScanUint8GeSse2(const uint8_t* data, int32_t len,
                                             uint32_t* out_idx, int32_t out_cap) noexcept {
    int32_t out_n = 0;
    int32_t i = 0;
    const __m128i threshold = _mm_set1_epi8(static_cast<char>(Threshold));
    for (; len - i >= 16; i += 16) {
        const __m128i v   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i));
        const __m128i mx  = _mm_max_epu8(v, threshold);
        const __m128i eq  = _mm_cmpeq_epi8(mx, v);
        uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(eq));
        while (mask != 0u) {
            unsigned long b = 0;
            key_scan_detail::ScanForward(&b, mask);
            mask &= (mask - 1u);
            if (out_n < out_cap) out_idx[out_n] = static_cast<uint32_t>(i + static_cast<int32_t>(b));
            ++out_n;
        }
    }
    for (; i < len; ++i) {
        if (data[i] >= Threshold) {
            if (out_n < out_cap) out_idx[out_n] = static_cast<uint32_t>(i);
            ++out_n;
        }
    }
    return out_n;
}

} // namespace eng::algo
