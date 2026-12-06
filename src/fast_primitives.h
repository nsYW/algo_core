#pragma once
// -----------------------------------------------------------------------------
// algo_core: Battle-tested SIMD fill, exact integer sqrt, branchless bsearch
// Part of the GPL-3.0 algo_core SDK (strictly baseline x86-64 SSE2, bit-exact).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <emmintrin.h>

namespace eng::algo {

// SSE2 16-byte / 32-byte unrolled uint16_t fill (replaces slow `rep stosw` / scalar loops).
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

// SSE2 16-byte / 32-byte unrolled uint32_t fill.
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

// 100% bit-exact floor(sqrt(x)) for all uint32_t using hardware sqrtsd (IEEE-754 double has
// 53-bit significand, strictly exact for every 32-bit integer) + defensive 1-step correction.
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

// 100% bit-exact floor(sqrt(x)) for all uint64_t using hardware sqrtsd + Newton/correction.
inline uint64_t ExactISqrt64(uint64_t x) noexcept {
    if (x == 0ULL) return 0ULL;
    const __m128d d = _mm_set_sd(static_cast<double>(x));
    uint64_t r = static_cast<uint64_t>(_mm_cvtsd_f64(_mm_sqrt_sd(d, d)));
    if (r > 0xFFFFFFFFULL) r = 0xFFFFFFFFULL;
    // One Newton step fixes any double-precision rounding error for x >= 2^53.
    if (r > 0ULL) {
        r = (r + x / r) >> 1;
    }
    while (r > 0ULL && r > x / r) --r;
    while ((r + 1ULL) <= x / (r + 1ULL)) ++r;
    return r;
}

// Branchless lower_bound returning index in [0, n] of first element with proj(arr[i]) >= key.
// Compiles to CMOV on x86-64, eliminating branch mispredictions on random lookups.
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

} // namespace eng::algo
