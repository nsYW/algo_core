#pragma once
#include "algo_bit_ops.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>

namespace eng::algo {

[[nodiscard]] ALGO_CORE_FORCEINLINE bool AsciiCaseInsensitiveEqNulStop(const char* a, const char* b, size_t n) noexcept {
    size_t i = 0u;
    while (i + 8u <= n) {
        uint64_t w1 = 0ULL;
        uint64_t w2 = 0ULL;
        std::memcpy(&w1, a + i, 8u);
        std::memcpy(&w2, b + i, 8u);
        const bool has_nul = (((w1 - 0x0101010101010101ULL) & ~w1 & 0x8080808080808080ULL) != 0ULL);
        const uint64_t diff = w1 ^ w2;
        if (diff == 0ULL && !has_nul) {
            i += 8u;
            continue;
        }
        if ((diff & ~0x2020202020202020ULL) != 0ULL && !has_nul) {
            return false;
        }
        break;
    }
    for (; i < n; ++i) {
        uint32_t c1 = static_cast<uint8_t>(a[i]);
        uint32_t c2 = static_cast<uint8_t>(b[i]);
        if (static_cast<uint32_t>(c1 - 0x41u) <= 0x19u) c1 += 0x20u;
        if (static_cast<uint32_t>(c2 - 0x41u) <= 0x19u) c2 += 0x20u;
        if (c1 != c2) return false;
        if (c1 == 0u) return true;
    }
    return true;
}

#if UINTPTR_MAX == UINT64_MAX
[[nodiscard]] ALGO_CORE_FORCEINLINE uint8_t ScanPtrArraySse2U8(const void* const* arr, int32_t count, const void* target) noexcept {
    if (!arr || count <= 0) return 0u;
    const uint64_t key = reinterpret_cast<uint64_t>(target);
    const __m128i needle = _mm_set1_epi64x(static_cast<long long>(key));
    int32_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i + 2));
        const int m0 = _mm_movemask_epi8(_mm_cmpeq_epi32(v0, needle));
        const int m1 = _mm_movemask_epi8(_mm_cmpeq_epi32(v1, needle));
        if ((m0 & 0x00FF) == 0x00FF || (m0 & 0xFF00) == 0xFF00 ||
            (m1 & 0x00FF) == 0x00FF || (m1 & 0xFF00) == 0xFF00) {
            return 1u;
        }
    }
    for (; i + 2 <= count; i += 2) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i));
        const int m = _mm_movemask_epi8(_mm_cmpeq_epi32(v, needle));
        if ((m & 0x00FF) == 0x00FF || (m & 0xFF00) == 0xFF00) {
            return 1u;
        }
    }
    if (i < count && arr[i] == target) {
        return 1u;
    }
    return 0u;
}
#endif

inline void SimdFill16(uint16_t* dst, size_t count, uint16_t val) noexcept {
    if (!dst || count == 0u) return;
    size_t i = 0u;
    if (count >= 8u) {
        const __m128i v = _mm_set1_epi16(static_cast<short>(val));
        for (; i + 16u <= count; i += 16u) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8u), v);
        }
        for (; i + 8u <= count; i += 8u) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
        }
    }
    for (; i < count; ++i) {
        dst[i] = val;
    }
}

inline void SimdFill32(uint32_t* dst, size_t count, uint32_t val) noexcept {
    if (!dst || count == 0u) return;
    size_t i = 0u;
    if (count >= 4u) {
        const __m128i v = _mm_set1_epi32(static_cast<int>(val));
        for (; i + 8u <= count; i += 8u) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 4u), v);
        }
        for (; i + 4u <= count; i += 4u) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
        }
    }
    for (; i < count; ++i) {
        dst[i] = val;
    }
}

inline uint32_t ExactISqrt32(uint32_t x) noexcept {
    if (x == 0u) return 0u;
    const __m128d d = _mm_set_sd(static_cast<double>(x));
    uint32_t r = static_cast<uint32_t>(_mm_cvtsd_f64(_mm_sqrt_sd(d, d)));
    while (static_cast<uint64_t>(r) * static_cast<uint64_t>(r) > static_cast<uint64_t>(x)) {
        --r;
    }
    while (static_cast<uint64_t>(r + 1u) * static_cast<uint64_t>(r + 1u) <= static_cast<uint64_t>(x)) {
        ++r;
    }
    return r;
}

inline uint64_t ExactISqrt64(uint64_t x) noexcept {
    if (x == 0ULL) return 0ULL;
    const __m128d d = _mm_set_sd(static_cast<double>(x));
    uint64_t r = static_cast<uint64_t>(_mm_cvtsd_f64(_mm_sqrt_sd(d, d)));
    if (r > 0xFFFFFFFFULL) r = 0xFFFFFFFFULL;
    if (r > 0ULL) {
        r = (r + x / r) >> 1;
    }
    while (r > 0ULL && r > x / r) --r;
    while ((r + 1ULL) <= x / (r + 1ULL)) ++r;
    return r;
}

template <typename T, typename KeyT, typename ProjFn>
inline size_t BranchlessLowerBound(const T* arr, size_t n, const KeyT& key, ProjFn proj) noexcept {
    size_t base = 0u;
    size_t len  = n;
    while (len > 1u) {
        const size_t half = len >> 1;
        base += (proj(arr[base + half]) < key) ? half : 0u;
        len -= half;
    }
    if (len == 1u && proj(arr[base]) < key) {
        ++base;
    }
    return base;
}

}
