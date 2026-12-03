#if defined(__AVX__) || defined(__AVX2__)
#error "bitset_scan_scalar.cpp MUST be compiled as baseline x86-64 (NO /arch:AVX or /arch:AVX2)"
#endif

#include "var_simd_avx2.h"
#include "algo_cpuid.h"

namespace eu4_var_simd {

bool HasVarSimdAvx2() {
    return eng::algo::GetSimdCaps().has_avx2_full;
}

bool ScanU16ArrayScalar(const uint16_t* beg, const uint16_t* end, uint16_t needle) {
    if (!beg || beg >= end) return false;
    for (const uint16_t* p = beg; p < end; ++p) {
        if (*p == needle) return true;
    }
    return false;
}

bool BitsetHasAll256Scalar(const uint64_t state4[4], const uint64_t req4[4]) {
    uint64_t missing =
        (req4[0] & ~state4[0]) |
        (req4[1] & ~state4[1]) |
        (req4[2] & ~state4[2]) |
        (req4[3] & ~state4[3]);
    return missing == 0ULL;
}

int32_t FindPairI32KeyScalar(const int32_t* pairs, int32_t count, int32_t needle) {
    if (!pairs || count <= 0) return -1;
    for (int32_t i = 0; i < count; ++i) {
        if (pairs[static_cast<size_t>(i) * 2u] == needle) return i;
    }
    return -1;
}

int32_t ExtractNonSentinelPairIndicesScalar(const int32_t* pairs, int32_t count, int32_t sentinel, int32_t* out_idx) {
    if (!pairs || !out_idx || count <= 0) return 0;
    int32_t n = 0;
    for (int32_t i = 0; i < count; ++i) {
        if (pairs[static_cast<size_t>(i) * 2u] != sentinel) {
            out_idx[n++] = i;
        }
    }
    return n;
}

uint32_t Mt19937NextClausewitzScalar(int32_t state[624], int32_t* idx) {
    int32_t cur_idx = *idx;
    if (cur_idx == 0) {
        for (int32_t i = 0; i < 624; ++i) {
            const int32_t nxt_i = (i + 1 == 624) ? 0 : (i + 1);
            const int32_t m_i   = (i < 227) ? (i + 397) : (i - 227);
            const int32_t y = (state[i] & static_cast<int32_t>(0x80000000u)) |
                              (state[nxt_i] & 0x7FFFFFFF);
            int32_t v = (y >> 1) ^ state[m_i];
            if ((y & static_cast<int32_t>(0x80000001u)) == 1) {
                v ^= static_cast<int32_t>(0x9908B0DFu);
            }
            state[i] = v;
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
