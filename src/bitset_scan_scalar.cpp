#if defined(__AVX__) || defined(__AVX2__)
#error "bitset_scan_scalar.cpp MUST be compiled as baseline x86-64 (NO /arch:AVX or /arch:AVX2)"
#endif

#include "var_simd_avx2.h"
#include "sorted_table_search.h"
#include "algo_cpuid.h"

namespace algo::bitset_simd {

bool HasVarSimdAvx2() {
    return eng::algo::GetSimdCaps().has_avx2_full;
}

bool ScanU16ArrayScalar(const uint16_t* beg, const uint16_t* end, uint16_t needle) {
    if (!beg || !end || beg >= end) return false;
    for (const uint16_t* p = beg; p < end; ++p) {
        if (*p == needle) return true;
    }
    return false;
}

bool BitsetHasAll256Scalar(const uint64_t state4[4], const uint64_t req4[4]) {
    if (!state4 || !req4) return false;
    uint64_t missing =
        (req4[0] & ~state4[0]) |
        (req4[1] & ~state4[1]) |
        (req4[2] & ~state4[2]) |
        (req4[3] & ~state4[3]);
    return missing == 0ULL;
}

uint32_t QueryBitset256SoaBatchScalar(const uint64_t state4[4],
                                      const uint64_t* reqs_packed4,
                                      const uint32_t* item_ids,
                                      size_t count,
                                      uint32_t* out_matched_ids) {
    if (!state4 || !reqs_packed4 || count == 0u) return 0u;
    const uint64_t ns0 = ~state4[0];
    const uint64_t ns1 = ~state4[1];
    const uint64_t ns2 = ~state4[2];
    const uint64_t ns3 = ~state4[3];
    uint32_t matched = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const uint64_t* r = reqs_packed4 + i * 4u;
        const uint64_t missing = (r[0] & ns0) | (r[1] & ns1) | (r[2] & ns2) | (r[3] & ns3);
        if (missing == 0ULL) {
            if (out_matched_ids) out_matched_ids[matched] = item_ids ? item_ids[i] : static_cast<uint32_t>(i);
            ++matched;
        }
    }
    return matched;
}

int32_t FindPairI32KeyScalar(const int32_t* pairs, int32_t count, int32_t needle) {
    if (!pairs || count <= 0) return -1;
    for (int32_t i = 0; i < count; ++i) {
        if (pairs[static_cast<size_t>(i) * 2u] == needle) return i;
    }
    return -1;
}

int32_t FindStride16U32KeyScalar(const void* records, int32_t count, uint32_t needle) {
    if (!records || count <= 0) return -1;
    const auto* base = static_cast<const uint8_t*>(records);
    for (int32_t i = 0; i < count; ++i) {
        const auto* p = reinterpret_cast<const uint32_t*>(base + static_cast<size_t>(i) * 16u);
        if (*p == needle) return i;
    }
    return -1;
}

int32_t FindSortedStride16U32Scalar(const void* records, int32_t count, uint32_t needle) {
    if (!records || count <= 0) return -1;
    return eng::algo::FindSortedStrideU32Branchless<16>(records, static_cast<size_t>(count), needle);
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
    if (!state || !idx) return 0u;
    int32_t cur_idx = *idx;
    if (cur_idx < 0 || cur_idx >= 624) {
        cur_idx %= 624;
        if (cur_idx < 0) cur_idx += 624;
    }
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
