#pragma once
#include <cstddef>
#include <cstdint>

namespace eu4_var_simd {

bool HasVarSimdAvx2();

bool ScanU16ArrayAvx2(const uint16_t* beg, const uint16_t* end, uint16_t needle);
bool ScanU16ArrayScalar(const uint16_t* beg, const uint16_t* end, uint16_t needle);

bool BitsetHasAll256Avx2(const uint64_t state4[4], const uint64_t req4[4]);
bool BitsetHasAll256Scalar(const uint64_t state4[4], const uint64_t req4[4]);

int32_t FindPairI32KeyAvx2(const int32_t* pairs, int32_t count, int32_t needle);
int32_t FindPairI32KeyScalar(const int32_t* pairs, int32_t count, int32_t needle);

int32_t ExtractNonSentinelPairIndicesAvx2(const int32_t* pairs, int32_t count, int32_t sentinel, int32_t* out_idx);
int32_t ExtractNonSentinelPairIndicesScalar(const int32_t* pairs, int32_t count, int32_t sentinel, int32_t* out_idx);

uint32_t Mt19937NextClausewitzAvx2(int32_t state[624], int32_t* idx);
uint32_t Mt19937NextClausewitzScalar(int32_t state[624], int32_t* idx);

}

namespace eng::algo {
namespace bitset_simd = ::eu4_var_simd;
}
