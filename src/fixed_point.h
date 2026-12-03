#pragma once
#include <cstdint>
#include <limits>

namespace eng::fixed {

struct SignedDivMagic {
    uint64_t magic   = 0;
    uint8_t  shift   = 0;
    bool     add_num = false;
};

constexpr SignedDivMagic ComputeSignedDivMagic64(uint64_t d) noexcept {
    if (d < 2u) return {0, 0, false};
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
            if (q2 >= 0x7FFFFFFFFFFFFFFFULL) {
            }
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
    int64_t q = (static_cast<int64_t>(a) * static_cast<int64_t>(b)) / 1000LL;
    int32_t r = static_cast<int32_t>(q);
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
    int64_t q = (static_cast<int64_t>(a) * 1000LL) / static_cast<int64_t>(b);
    int32_t r = static_cast<int32_t>(q);
    if (static_cast<uint32_t>(b + 999) <= 1998u) {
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
        int32_t rem = lhs - q * 1000;
        if (rem != 0 && lhs > 0) q += 1;
        return q * 1000;
    } else if (rhs == 0) {
        uint32_t u = static_cast<uint32_t>(lhs);
        int32_t adj = static_cast<int32_t>((lhs >= 0) ? (u + 500u) : (u - 500u));
        return (adj / 1000) * 1000;
    } else {
        int32_t q = lhs / 1000;
        int32_t rem = lhs - q * 1000;
        if (rem != 0 && lhs < 0) q -= 1;
        return q * 1000;
    }
}

inline int32_t FixedMod(int32_t lhs, int32_t rhs) noexcept {
    if (rhs == 0) rhs = 1;
    if (lhs == static_cast<int32_t>(0x80000000u) && rhs == -1) return 0;
    return lhs % rhs;
}

inline int32_t FixedSqrt(int32_t x) noexcept {
    if (x <= 0) return 0;
    int64_t g64 = (static_cast<int64_t>(x) * 1000LL) / 2000LL;
    int32_t g = static_cast<int32_t>(g64);
    if (g > 100000) g = 100000;
    int32_t cur = (g != 0) ? g : x;
    int32_t tol = static_cast<int32_t>((static_cast<int64_t>(x) * 10LL) / 1000LL);
    for (int iter = 0; iter < 64; ++iter) {
        int64_t sq = (static_cast<int64_t>(cur) * static_cast<int64_t>(cur)) / 1000LL;
        int32_t err = static_cast<int32_t>(sq) - x;
        int32_t denom = static_cast<int32_t>(static_cast<uint32_t>(cur) + static_cast<uint32_t>(cur));
        int32_t delta = (denom == 0)
            ? -1
            : static_cast<int32_t>((static_cast<int64_t>(err) * 1000LL) / static_cast<int64_t>(denom));
        cur = static_cast<int32_t>(static_cast<uint32_t>(cur) - static_cast<uint32_t>(delta));
        if ((err <= tol && err >= -tol) || delta == 0) break;
    }
    return cur;
}

template <uint32_t kFracDigits = 3, uint32_t kMaxIntDigits = 6, typename OutInt = int32_t>
inline bool FastParseFixedPointAscii(const char* s, OutInt& out_val) noexcept {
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
