#pragma once
#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace eng::fixed {

struct SignedDivMagic {
    uint64_t magic   = 0;
    uint8_t  shift   = 0;
    bool     add_num = false;
};

constexpr SignedDivMagic ComputeSignedDivMagic64(uint64_t d) noexcept {
    if (d < 2u || d > (1ULL << 63)) return {0, 0, false};
    uint64_t nc = ((1ULL << 63) - 1ULL) - ((1ULL << 63) % d);
    uint64_t q1 = (1ULL << 63) / nc;
    uint64_t r1 = (1ULL << 63) - q1 * nc;
    uint64_t q2 = ((1ULL << 63) - 1ULL) / d;
    uint64_t r2 = ((1ULL << 63) - 1ULL) - q2 * d;
    uint32_t p = 63u;
    uint64_t delta = 0;
    do {
        ++p;
        if (r1 >= nc - r1) {
            q1 = (q1 << 1) + 1ULL;
            r1 = (r1 << 1) - nc;
        } else {
            q1 <<= 1;
            r1 <<= 1;
        }
        if (r2 + 1ULL >= d - r2) {
            q2 = (q2 << 1) + 1ULL;
            r2 = (r2 << 1) + 1ULL - d;
        } else {
            q2 <<= 1;
            r2 = (r2 << 1) + 1ULL;
        }
        delta = d - 1ULL - r2;
    } while (p < 127u && (q1 < delta || (q1 == delta && r1 == 0ULL)));

    SignedDivMagic out{};
    out.magic   = q2 + 1ULL;
    out.shift   = static_cast<uint8_t>(p - 64u);
    out.add_num = (out.magic >= (1ULL << 63));
    return out;
}

static_assert(ComputeSignedDivMagic64(1000ULL).magic == 0x20C49BA5E353F7CFULL, "GM64 /1000 magic mismatch");
static_assert(ComputeSignedDivMagic64(1000ULL).shift == 7u, "GM64 /1000 shift mismatch");
static_assert(!ComputeSignedDivMagic64(1000ULL).add_num, "GM64 /1000 must not need add_num");
static_assert(ComputeSignedDivMagic64(100000ULL).magic == 0x29F16B11C6D1E109ULL, "GM64 /100000 magic mismatch");
static_assert(ComputeSignedDivMagic64(100000ULL).shift == 14u, "GM64 /100000 shift mismatch");
static_assert(!ComputeSignedDivMagic64(100000ULL).add_num, "GM64 /100000 must not need add_num");
static_assert(ComputeSignedDivMagic64(0ULL).magic == 0ULL, "GM64 /0 must return zero magic");
static_assert(ComputeSignedDivMagic64((1ULL << 63) + 1ULL).magic == 0ULL, "GM64 >(2^63) must return zero magic");

// Legacy Clausewitz CFixedPoint (1e3) bit-exact helpers:
// Intentionally mirror native Clausewitz x64 CFixedPoint / jit_x64.cpp overflow & wrap
// behavior using UB-free two's-complement unsigned arithmetic for lockstep bit-exactness.
// For guaranteed mathematically saturating 1e3/1e5 arithmetic, use FixedDomain<Scale, StorageT> below.
inline int32_t FixedAdd(int32_t a, int32_t b) noexcept {
    int32_t r = static_cast<int32_t>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b));
    if (a > 0) {
        if (b > 0 && r < 0) r = 0x7FFFFFFF;
    } else if (a < 0) {
        if (b < 0 && r > 0) r = static_cast<int32_t>(0x80000000u);
    }
    return r;
}

inline int32_t FixedSub(int32_t a, int32_t b) noexcept {
    int32_t r = static_cast<int32_t>(static_cast<uint32_t>(a) - static_cast<uint32_t>(b));
    if (a > 0) {
        if (b < 0 && r < 0) r = 0x7FFFFFFF;
    } else if (a < 0) {
        if (b > 0 && r > 0) r = static_cast<int32_t>(0x80000000u);
    }
    return r;
}

inline int32_t FixedMul(int32_t a, int32_t b) noexcept {
    const int64_t q = (static_cast<int64_t>(a) * static_cast<int64_t>(b)) / 1000LL;
    int32_t r = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(q)));
    if (a > 0) {
        if (b > 0) { if (r < 0) r = 0x7FFFFFFF; }
        else if (b < 0) { if (r > 0) r = static_cast<int32_t>(0x80000000u); }
    } else if (a < 0) {
        if (b < 0) { if (r < 0) r = 0x7FFFFFFF; }
        else if (b > 0) { if (r > 0) r = static_cast<int32_t>(0x80000000u); }
    }
    return r;
}

inline int32_t FixedDiv(int32_t a, int32_t b) noexcept {
    if (b == 0) b = 1;
    const int64_t q = (static_cast<int64_t>(a) * 1000LL) / static_cast<int64_t>(b);
    int32_t r = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(q)));
    if (static_cast<uint32_t>(static_cast<uint32_t>(b) + 999u) <= 1998u) {
        if (a > 0) {
            if (b > 0) { if (r < 0) r = 0x7FFFFFFF; }
            else if (b < 0) { if (r > 0) r = static_cast<int32_t>(0x80000000u); }
        } else if (a < 0) {
            if (b < 0) { if (r < 0) r = 0x7FFFFFFF; }
            else if (b > 0) { if (r > 0) r = static_cast<int32_t>(0x80000000u); }
        }
    }
    return r;
}

inline int32_t FixedRound(int32_t lhs, int32_t rhs) noexcept {
    if (rhs > 0) {
        int32_t q = lhs / 1000;
        const int32_t rem = lhs - q * 1000;
        if (rem != 0 && lhs > 0) q = static_cast<int32_t>(static_cast<uint32_t>(q) + 1u);
        return static_cast<int32_t>(static_cast<uint32_t>(q) * 1000u);
    } else if (rhs == 0) {
        const uint32_t u = static_cast<uint32_t>(lhs);
        const int32_t adj = static_cast<int32_t>((lhs >= 0) ? (u + 500u) : (u - 500u));
        return static_cast<int32_t>(static_cast<uint32_t>(adj / 1000) * 1000u);
    } else {
        int32_t q = lhs / 1000;
        const int32_t rem = lhs - q * 1000;
        if (rem != 0 && lhs < 0) q = static_cast<int32_t>(static_cast<uint32_t>(q) - 1u);
        return static_cast<int32_t>(static_cast<uint32_t>(q) * 1000u);
    }
}

inline int32_t FixedMod(int32_t lhs, int32_t rhs) noexcept {
    if (rhs == 0) rhs = 1;
    if (lhs == static_cast<int32_t>(0x80000000u) && rhs == -1) return 0;
    return lhs % rhs;
}

inline int32_t FixedSqrt(int32_t x) noexcept {
    if (x <= 0) return 0;
    const int64_t g64 = (static_cast<int64_t>(x) * 1000LL) / 2000LL;
    int32_t g = static_cast<int32_t>(g64);
    if (g > 100000) g = 100000;
    int32_t cur = (g != 0) ? g : x;
    const int32_t tol = static_cast<int32_t>((static_cast<int64_t>(x) * 10LL) / 1000LL);
    for (int iter = 0; iter < 64; ++iter) {
        const int64_t sq = (static_cast<int64_t>(cur) * static_cast<int64_t>(cur)) / 1000LL;
        const int32_t err = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(sq)) - static_cast<uint32_t>(x));
        const int32_t denom = static_cast<int32_t>(static_cast<uint32_t>(cur) + static_cast<uint32_t>(cur));
        const int32_t delta = (denom == 0)
            ? -1
            : static_cast<int32_t>((static_cast<int64_t>(err) * 1000LL) / static_cast<int64_t>(denom));
        cur = static_cast<int32_t>(static_cast<uint32_t>(cur) - static_cast<uint32_t>(delta));
        if ((err <= tol && err >= -tol) || delta == 0) break;
    }
    return cur;
}

namespace detail {

constexpr uint64_t AbsToU64(int64_t v) noexcept {
    return (v < 0) ? (0ULL - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
}

constexpr void MulU64Full(uint64_t a, uint64_t b, uint64_t& out_lo, uint64_t& out_hi) noexcept {
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
    if (!std::is_constant_evaluated()) {
        out_lo = _umul128(a, b, &out_hi);
        return;
    }
#endif
    const uint64_t a_lo = a & 0xFFFFFFFFULL;
    const uint64_t a_hi = a >> 32;
    const uint64_t b_lo = b & 0xFFFFFFFFULL;
    const uint64_t b_hi = b >> 32;

    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;

    const uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    out_lo             = (p0 & 0xFFFFFFFFULL) | (mid << 32);
    out_hi             = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
}

// Exact 128-by-64 unsigned division for hi < d, d >= 2 (constexpr helper).
constexpr uint64_t Div128By64Exact(uint64_t hi, uint64_t lo, uint64_t d) noexcept {
    uint64_t rem = hi;
    uint64_t quo = 0ULL;
    for (int bit = 63; bit >= 0; --bit) {
        const uint64_t carry = rem >> 63;
        rem = (rem << 1) | ((lo >> bit) & 1ULL);
        quo <<= 1;
        if (carry != 0ULL || rem >= d) {
            rem -= d;
            quo |= 1ULL;
        }
    }
    return quo;
}

// Precomputed Moller-Granlund 2-by-1 normalized reciprocal for exact 128-by-64
// unsigned division by compile-time constant d >= 2 using only _umul128 (zero _udiv128).
struct UnsignedDiv2By1Magic {
    uint64_t d_norm  = 0ULL;
    uint64_t v_recip = 0ULL;
    uint8_t  shift   = 0u;
};

constexpr UnsignedDiv2By1Magic ComputeUnsignedDiv2By1Magic(uint64_t d) noexcept {
    UnsignedDiv2By1Magic out{};
    if (d < 2ULL) return out;
    const uint32_t lz = static_cast<uint32_t>(std::countl_zero(d));
    const uint64_t dn = d << lz;
    out.d_norm        = dn;
    out.v_recip       = Div128By64Exact(~dn, ~0ULL, dn);
    out.shift         = static_cast<uint8_t>(lz);
    return out;
}

// Exact floor((a * b) / d) with saturation to UINT64_MAX on overflow (hi >= d or d == 0).
constexpr uint64_t MulDivU64Sat(uint64_t a, uint64_t b, uint64_t d) noexcept {
    if (d == 0ULL) return (std::numeric_limits<uint64_t>::max)();
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
    if (!std::is_constant_evaluated()) {
        uint64_t hi = 0ULL;
        const uint64_t lo = _umul128(a, b, &hi);
        if (hi >= d) return (std::numeric_limits<uint64_t>::max)();
        if (hi == 0ULL) return lo / d;
        uint64_t rem = 0ULL;
        return _udiv128(hi, lo, d, &rem);
    }
#endif
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
    MulU64Full(a, b, lo, hi);

    if (hi >= d) return (std::numeric_limits<uint64_t>::max)();
    if (hi == 0ULL) return lo / d;
    return Div128By64Exact(hi, lo, d);
}

// Compile-time constant-divisor exact floor((a * b) / kDiv) with saturation to UINT64_MAX.
// Eliminates hardware _udiv128 on all non-overflowing paths via Granlund-Montgomery /
// Moller-Granlund 2-by-1 normalized reciprocal reduction, 100% bit-exact with MulDivU64Sat.
template <uint64_t kDiv>
constexpr uint64_t MulDivU64Const(uint64_t a, uint64_t b) noexcept {
    if constexpr (kDiv == 0ULL) {
        return (std::numeric_limits<uint64_t>::max)();
    } else {
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        MulU64Full(a, b, lo, hi);

        if constexpr (kDiv == 1ULL) {
            return (hi != 0ULL) ? (std::numeric_limits<uint64_t>::max)() : lo;
        } else if constexpr ((kDiv & (kDiv - 1ULL)) == 0ULL) {
            if (hi >= kDiv) return (std::numeric_limits<uint64_t>::max)();
            constexpr unsigned kShift = static_cast<unsigned>(std::countr_zero(kDiv));
            return (hi << (64u - kShift)) | (lo >> kShift);
        } else {
            if (hi >= kDiv) return (std::numeric_limits<uint64_t>::max)();
            if (hi == 0ULL) return lo / kDiv;

            constexpr UnsignedDiv2By1Magic kMagic = ComputeUnsignedDiv2By1Magic(kDiv);
            uint64_t u1 = hi;
            uint64_t u0 = lo;
            if constexpr (kMagic.shift != 0u) {
                u1 = (hi << kMagic.shift) | (lo >> (64u - kMagic.shift));
                u0 = lo << kMagic.shift;
            }

            uint64_t q0 = 0ULL;
            uint64_t q1 = 0ULL;
            MulU64Full(kMagic.v_recip, u1, q0, q1);
            q0 += u0;
            const uint64_t carry = (q0 < u0) ? 1ULL : 0ULL;
            q1 = q1 + u1 + carry + 1ULL;

            uint64_t r = u0 - q1 * kMagic.d_norm;
            if (r > q0) {
                --q1;
                r += kMagic.d_norm;
            }
            if (r >= kMagic.d_norm) {
                ++q1;
            }
            return q1;
        }
    }
}

} // namespace detail

// Generic saturating fixed-point domain for Clausewitz/Jomini scales (e.g. 1e3 / 1e5).
// All arithmetic is signed-overflow-UB-free and clamps to [StorageT::min, StorageT::max].
template <int64_t kScale, typename StorageT = int64_t>
struct FixedDomain {
    static_assert(kScale > 0LL, "FixedDomain kScale must be positive");
    static_assert(std::is_integral_v<StorageT> && std::is_signed_v<StorageT>,
                  "FixedDomain StorageT must be a signed integer type");

    using StorageType = StorageT;
    static constexpr int64_t  Scale   = kScale;
    static constexpr StorageT kMinVal = (std::numeric_limits<StorageT>::min)();
    static constexpr StorageT kMaxVal = (std::numeric_limits<StorageT>::max)();

    static constexpr StorageT ClampSignedMagnitude(uint64_t mag, bool neg) noexcept {
        if (!neg) {
            const uint64_t max_pos = static_cast<uint64_t>(kMaxVal);
            if (mag >= max_pos) return kMaxVal;
            return static_cast<StorageT>(mag);
        }
        const uint64_t max_neg = 0ULL - static_cast<uint64_t>(static_cast<int64_t>(kMinVal));
        if (mag >= max_neg) return kMinVal;
        return static_cast<StorageT>(static_cast<int64_t>(0ULL - mag));
    }

    static constexpr StorageT Add(StorageT a, StorageT b) noexcept {
        if constexpr (sizeof(StorageT) < sizeof(int64_t)) {
            const int64_t s = static_cast<int64_t>(a) + static_cast<int64_t>(b);
            if (s > static_cast<int64_t>(kMaxVal)) return kMaxVal;
            if (s < static_cast<int64_t>(kMinVal)) return kMinVal;
            return static_cast<StorageT>(s);
        } else {
            const uint64_t ur = static_cast<uint64_t>(a) + static_cast<uint64_t>(b);
            const int64_t  r  = static_cast<int64_t>(ur);
            if (a > 0 && b > 0 && r < 0)  return kMaxVal;
            if (a < 0 && b < 0 && r >= 0) return kMinVal;
            return static_cast<StorageT>(r);
        }
    }

    static constexpr StorageT Sub(StorageT a, StorageT b) noexcept {
        if constexpr (sizeof(StorageT) < sizeof(int64_t)) {
            const int64_t d = static_cast<int64_t>(a) - static_cast<int64_t>(b);
            if (d > static_cast<int64_t>(kMaxVal)) return kMaxVal;
            if (d < static_cast<int64_t>(kMinVal)) return kMinVal;
            return static_cast<StorageT>(d);
        } else {
            const uint64_t ur = static_cast<uint64_t>(a) - static_cast<uint64_t>(b);
            const int64_t  r  = static_cast<int64_t>(ur);
            if (a >= 0 && b < 0 && r < 0)  return kMaxVal;
            if (a < 0 && b > 0 && r >= 0)  return kMinVal;
            return static_cast<StorageT>(r);
        }
    }

    static constexpr StorageT Mul(StorageT a, StorageT b) noexcept {
        if (a == 0 || b == 0) return 0;
        const bool neg = (a < 0) != (b < 0);
        const uint64_t ua = detail::AbsToU64(static_cast<int64_t>(a));
        const uint64_t ub = detail::AbsToU64(static_cast<int64_t>(b));
        uint64_t q = 0ULL;
        if constexpr (sizeof(StorageT) < sizeof(int64_t)) {
            q = (ua * ub) / static_cast<uint64_t>(kScale);
        } else {
            q = detail::MulDivU64Const<static_cast<uint64_t>(kScale)>(ua, ub);
        }
        return ClampSignedMagnitude(q, neg);
    }

    static constexpr StorageT Div(StorageT a, StorageT b) noexcept {
        if (b == 0) b = 1;
        if (a == 0) return 0;
        const bool neg = (a < 0) != (b < 0);
        const uint64_t q = detail::MulDivU64Sat(
            detail::AbsToU64(static_cast<int64_t>(a)),
            static_cast<uint64_t>(kScale),
            detail::AbsToU64(static_cast<int64_t>(b)));
        return ClampSignedMagnitude(q, neg);
    }
};

using Fixed1e3    = FixedDomain<1000LL, int32_t>;
using Fixed1e3I64 = FixedDomain<1000LL, int64_t>;
using Fixed1e5    = FixedDomain<100000LL, int64_t>;

static_assert(Fixed1e3::Add((std::numeric_limits<int32_t>::min)(), (std::numeric_limits<int32_t>::min)()) == (std::numeric_limits<int32_t>::min)());
static_assert(Fixed1e3::Sub(0, (std::numeric_limits<int32_t>::min)()) == (std::numeric_limits<int32_t>::max)());
static_assert(Fixed1e5::Add((std::numeric_limits<int64_t>::min)(), (std::numeric_limits<int64_t>::min)()) == (std::numeric_limits<int64_t>::min)());
static_assert(Fixed1e5::Sub(0LL, (std::numeric_limits<int64_t>::min)()) == (std::numeric_limits<int64_t>::max)());
static_assert(Fixed1e5::Mul(250000LL, 300000LL) == 750000LL);
static_assert(Fixed1e5::Div(750000LL, 250000LL) == 300000LL);
static_assert(detail::MulDivU64Const<1000ULL>(1000000000000ULL, 1000000000ULL) ==
              detail::MulDivU64Sat(1000000000000ULL, 1000000000ULL, 1000ULL));
static_assert(detail::MulDivU64Const<100000ULL>(9000000000000ULL, 100000000000ULL) ==
              detail::MulDivU64Sat(9000000000000ULL, 100000000000ULL, 100000ULL));
static_assert(detail::MulDivU64Const<100000ULL>((std::numeric_limits<uint64_t>::max)(), 99999ULL) ==
              detail::MulDivU64Sat((std::numeric_limits<uint64_t>::max)(), 99999ULL, 100000ULL));
static_assert(detail::MulDivU64Const<3ULL>((std::numeric_limits<uint64_t>::max)(), 2ULL) ==
              detail::MulDivU64Sat((std::numeric_limits<uint64_t>::max)(), 2ULL, 3ULL));
static_assert(Fixed1e5::Mul((std::numeric_limits<int64_t>::max)(), 100000LL) == (std::numeric_limits<int64_t>::max)());
static_assert(Fixed1e5::Mul((std::numeric_limits<int64_t>::min)(), 100000LL) == (std::numeric_limits<int64_t>::min)());
static_assert(Fixed1e5::Mul((std::numeric_limits<int64_t>::min)(), -100000LL) == (std::numeric_limits<int64_t>::max)());

template <uint32_t kFracDigits = 3, uint32_t kMaxIntDigits = 6, typename OutInt = int32_t>
inline bool FastParseFixedPointAscii(const char* s, OutInt& out_val) noexcept {
    static_assert(std::is_signed_v<OutInt>, "OutInt must be a signed integer type");
    static_assert(kFracDigits >= 1 && kFracDigits <= 9, "kFracDigits out of range");
    static_assert(kMaxIntDigits + kFracDigits <= 18, "kMaxIntDigits + kFracDigits must not overflow int64_t");
    if (!s || !*s) return false;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s);
    bool neg = false;
    if (*p == '-') {
        neg = true;
        ++p;
    }
    if (*p < '0' || *p > '9') return false;
    if (*p == '0' && p[1] != '\0' && p[1] != '.') return false;

    int64_t int_part = 0;
    uint32_t int_digits = 0;
    while (*p >= '0' && *p <= '9') {
        int_part = int_part * 10 + static_cast<int64_t>(*p - '0');
        ++p;
        if (++int_digits > kMaxIntDigits) return false;
    }

    int64_t scale = 1;
    for (uint32_t i = 0; i < kFracDigits; ++i) scale *= 10;

    int64_t frac = 0;
    if (*p == '.') {
        ++p;
        int64_t mult = scale / 10;
        uint32_t frac_digits = 0;
        while (*p >= '0' && *p <= '9') {
            if (frac_digits < kFracDigits) {
                frac += static_cast<int64_t>(*p - '0') * mult;
                mult /= 10;
                ++frac_digits;
            }
            ++p;
        }
    }
    if (*p != '\0') return false;

    int64_t mag = int_part * scale + frac;
    int64_t val = neg ? -mag : mag;
    if (val < static_cast<int64_t>((std::numeric_limits<OutInt>::min)()) ||
        val > static_cast<int64_t>((std::numeric_limits<OutInt>::max)())) {
        return false;
    }
    out_val = static_cast<OutInt>(val);
    return true;
}

}
