#pragma once
#include <cstdint>
#include <cstddef>

namespace eu4_parser_simd {

enum class SimdLevel : uint8_t {
    Scalar = 0,
    Ssse3  = 1,
    Avx2   = 2,
};

SimdLevel DetectSimdLevel();

// Page-safe AVX2 kernels (compiled in parser_simd_avx2.cpp with /arch:AVX2).
// Never read past data + total (strict pos + 32 <= total guard).

int32_t SkipWhitespaceAvx2(const uint8_t* data, int32_t pos, int32_t total, int32_t& out_newlines);

int32_t ScanQuotedAvx2(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii);

int32_t ScanIdentAvx2(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii);

int32_t FindNewlineAvx2(const uint8_t* data, int32_t pos, int32_t total);

size_t NormalizeCrLfAvx2(const uint8_t* src, size_t len, uint8_t* dst, bool& carry_cr);
size_t NormalizeCrLfScalar(const uint8_t* src, size_t len, uint8_t* dst, bool& carry_cr);

int32_t SkipWhitespaceScalar(const uint8_t* data, int32_t pos, int32_t total, int32_t& out_newlines);
int32_t ScanQuotedScalar(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii);
int32_t ScanIdentScalar(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii);

}

namespace eng::algo {
namespace text_simd = ::eu4_parser_simd;
}
