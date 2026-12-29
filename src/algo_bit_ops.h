#pragma once

#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(_MSC_VER)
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

namespace eng::algo::bits {

ALGO_CORE_FORCEINLINE uint64_t MixHash64(uint64_t x) noexcept {
    x ^= x >> 33u;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33u;
    x *= 0xC4CEB9FE1A85EC53ULL;
    x ^= x >> 33u;
    return x;
}

[[nodiscard]] constexpr uint64_t Mix64(uint64_t x) noexcept {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31u;
    return x;
}

ALGO_CORE_FORCEINLINE uint64_t SplitMix64(uint64_t x) noexcept {
    return Mix64(x + 0x9E3779B97F4A7C15ULL);
}

ALGO_CORE_FORCEINLINE uint32_t Fnv1a32U32(uint32_t h, uint32_t v) noexcept {
    h = (h ^ (v & 0xFFu)) * 0x01000193u;
    h = (h ^ ((v >> 8u) & 0xFFu)) * 0x01000193u;
    h = (h ^ ((v >> 16u) & 0xFFu)) * 0x01000193u;
    h = (h ^ (v >> 24u)) * 0x01000193u;
    return h;
}

ALGO_CORE_FORCEINLINE uint32_t Fnv1a32U32(uint32_t v) noexcept {
    return Fnv1a32U32(0x811C9DC5u, v);
}

ALGO_CORE_FORCEINLINE uint32_t Fnv1a32U64(uint32_t h, uint64_t v) noexcept {
    h = (h ^ static_cast<uint32_t>(v & 0xFFu)) * 0x01000193u;
    h = (h ^ static_cast<uint32_t>((v >> 8u) & 0xFFu)) * 0x01000193u;
    h = (h ^ static_cast<uint32_t>((v >> 16u) & 0xFFu)) * 0x01000193u;
    h = (h ^ static_cast<uint32_t>((v >> 24u) & 0xFFu)) * 0x01000193u;
    h = (h ^ static_cast<uint32_t>((v >> 32u) & 0xFFu)) * 0x01000193u;
    h = (h ^ static_cast<uint32_t>((v >> 40u) & 0xFFu)) * 0x01000193u;
    h = (h ^ static_cast<uint32_t>((v >> 48u) & 0xFFu)) * 0x01000193u;
    h = (h ^ static_cast<uint32_t>((v >> 56u) & 0xFFu)) * 0x01000193u;
    return h;
}

ALGO_CORE_FORCEINLINE uint32_t Fnv1a32U64(uint64_t v) noexcept {
    return Fnv1a32U64(0x811C9DC5u, v);
}

[[nodiscard]] inline uint32_t Ctz64(uint64_t x) noexcept {
    if (x == 0ULL) return 64u;
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0ul;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    return static_cast<uint32_t>(std::countr_zero(x));
#endif
}

[[nodiscard]] constexpr uint32_t Popcount64Swar(uint64_t x) noexcept {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<uint32_t>((x * 0x0101010101010101ULL) >> 56);
}

[[nodiscard]] inline uint64_t MulHi64(uint64_t a, uint64_t b) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0ULL;
    (void)_umul128(a, b, &hi);
    return hi;
#elif defined(__SIZEOF_INT128__)
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b)) >> 64);
#else
    const uint64_t a_lo = static_cast<uint32_t>(a);
    const uint64_t a_hi = a >> 32;
    const uint64_t b_lo = static_cast<uint32_t>(b);
    const uint64_t b_hi = b >> 32;
    const uint64_t p0   = a_lo * b_lo;
    const uint64_t p1   = a_lo * b_hi;
    const uint64_t p2   = a_hi * b_lo;
    const uint64_t p3   = a_hi * b_hi;
    const uint64_t mid  = (p0 >> 32) + static_cast<uint32_t>(p1) + static_cast<uint32_t>(p2);
    return p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
#endif
}

constexpr void MulU64Full(uint64_t a, uint64_t b, uint64_t& out_lo, uint64_t& out_hi) noexcept {
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
    if (!std::is_constant_evaluated()) {
        out_lo = _umul128(a, b, &out_hi);
        return;
    }
#elif defined(__SIZEOF_INT128__)
    const unsigned __int128 prod = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    out_lo = static_cast<uint64_t>(prod);
    out_hi = static_cast<uint64_t>(prod >> 64u);
    return;
#endif
    const uint64_t a_lo = a & 0xFFFFFFFFULL;
    const uint64_t a_hi = a >> 32u;
    const uint64_t b_lo = b & 0xFFFFFFFFULL;
    const uint64_t b_hi = b >> 32u;
    const uint64_t p0   = a_lo * b_lo;
    const uint64_t p1   = a_lo * b_hi;
    const uint64_t p2   = a_hi * b_lo;
    const uint64_t p3   = a_hi * b_hi;
    const uint64_t mid  = (p0 >> 32u) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    out_lo              = (p0 & 0xFFFFFFFFULL) | (mid << 32u);
    out_hi              = p3 + (p1 >> 32u) + (p2 >> 32u) + (mid >> 32u);
}

// Exact 128/64 unsigned division (precondition: hi < d and d > 0).
[[nodiscard]] constexpr uint64_t Div128By64Exact(uint64_t hi, uint64_t lo, uint64_t d) noexcept {
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
    if (!std::is_constant_evaluated()) {
        uint64_t rem = 0ULL;
        return _udiv128(hi, lo, d, &rem);
    }
#elif defined(__SIZEOF_INT128__)
    const unsigned __int128 num = (static_cast<unsigned __int128>(hi) << 64u) | static_cast<unsigned __int128>(lo);
    return static_cast<uint64_t>(num / static_cast<unsigned __int128>(d));
#endif
    uint64_t rem = hi;
    uint64_t quo = 0ULL;
    for (int bit = 63; bit >= 0; --bit) {
        const uint64_t carry = rem >> 63u;
        rem = (rem << 1u) | ((lo >> static_cast<unsigned>(bit)) & 1ULL);
        quo <<= 1u;
        if (carry != 0ULL || rem >= d) {
            rem -= d;
            quo |= 1ULL;
        }
    }
    return quo;
}

[[nodiscard]] constexpr uint64_t MulDivU64Sat(uint64_t a, uint64_t b, uint64_t d) noexcept {
    if (d == 0ULL) return (std::numeric_limits<uint64_t>::max)();
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
    MulU64Full(a, b, lo, hi);
    if (hi >= d) return (std::numeric_limits<uint64_t>::max)();
    if (hi == 0ULL) return lo / d;
    return Div128By64Exact(hi, lo, d);
}

[[nodiscard]] constexpr int64_t ScaleTowardZeroQ16(int64_t val, int64_t factor_q16) noexcept {
    const int64_t prod = val * factor_q16;
    return (prod + ((prod >> 63) & 65535LL)) >> 16;
}

}
