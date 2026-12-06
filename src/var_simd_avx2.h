#pragma once
#include <cstddef>
#include <cstdint>

namespace algo::bitset_simd {

bool HasVarSimdAvx2();

bool ScanU16ArrayAvx2(const uint16_t* beg, const uint16_t* end, uint16_t needle);
bool ScanU16ArrayScalar(const uint16_t* beg, const uint16_t* end, uint16_t needle);

bool BitsetHasAll256Avx2(const uint64_t state4[4], const uint64_t req4[4]);
bool BitsetHasAll256Scalar(const uint64_t state4[4], const uint64_t req4[4]);

uint32_t QueryBitset256SoaBatchAvx2(const uint64_t state4[4],
                                    const uint64_t* reqs_packed4,
                                    const uint32_t* item_ids,
                                    size_t count,
                                    uint32_t* out_matched_ids);
uint32_t QueryBitset256SoaBatchScalar(const uint64_t state4[4],
                                      const uint64_t* reqs_packed4,
                                      const uint32_t* item_ids,
                                      size_t count,
                                      uint32_t* out_matched_ids);

int32_t FindPairI32KeyAvx2(const int32_t* pairs, int32_t count, int32_t needle);
int32_t FindPairI32KeyScalar(const int32_t* pairs, int32_t count, int32_t needle);

int32_t FindStride16U32KeyAvx2(const void* records, int32_t count, uint32_t needle);
int32_t FindStride16U32KeyScalar(const void* records, int32_t count, uint32_t needle);

int32_t FindSortedStride16U32Avx2(const void* records, int32_t count, uint32_t needle);
int32_t FindSortedStride16U32Scalar(const void* records, int32_t count, uint32_t needle);

int32_t ExtractNonSentinelPairIndicesAvx2(const int32_t* pairs, int32_t count, int32_t sentinel, int32_t* out_idx);
int32_t ExtractNonSentinelPairIndicesScalar(const int32_t* pairs, int32_t count, int32_t sentinel, int32_t* out_idx);

uint32_t Mt19937NextClausewitzAvx2(int32_t state[624], int32_t* idx);
uint32_t Mt19937NextClausewitzScalar(int32_t state[624], int32_t* idx);

}

namespace eng::algo {
namespace bitset_simd = ::algo::bitset_simd;
}
