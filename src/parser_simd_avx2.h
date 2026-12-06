#pragma once
#include <cstdint>
#include <cstddef>

namespace algo::text_simd {

enum class SimdLevel : uint8_t {
    Scalar = 0,
    Ssse3  = 1,
    Avx2   = 2,
};

SimdLevel DetectSimdLevel();

// Page-safe AVX2 kernels (compiled in parser_simd_avx2.cpp with /arch:AVX2).
// Never read past data + total (strict total - pos >= 32 guard; null & bounds safe).

int32_t SkipWhitespaceAvx2(const uint8_t* data, int32_t pos, int32_t total, int32_t& out_newlines);

int32_t ScanQuotedAvx2(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii);

int32_t ScanIdentAvx2(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii);

int32_t FindNewlineAvx2(const uint8_t* data, int32_t pos, int32_t total);

// Normalize CRLF ("\r\n") to LF ("\n") across streaming chunks.
// - NormalizeCrLfAvx2:
//   When carry_cr is false on entry and src[0..len) contains no '\r',
//   returns static_cast<size_t>(-1) WITHOUT writing to dst (zero-copy fast path).
//   Otherwise writes normalized bytes into dst, updates carry_cr if src ends with
//   a pending '\r', and returns the exact number of bytes written to dst.
// - NormalizeCrLfScalar:
//   Always writes normalized bytes into dst, updates carry_cr, and returns the exact
//   number of bytes written to dst (NEVER returns static_cast<size_t>(-1)).
// - Caller must ensure dst capacity >= len (or >= len + 1 if carry_cr is true on entry).
//   In-place dst == src is supported safely for both carry_cr == false and carry_cr == true
//   (when dst capacity >= len + 1 on carry_cr == true).
size_t NormalizeCrLfAvx2(const uint8_t* src, size_t len, uint8_t* dst, bool& carry_cr);
size_t NormalizeCrLfScalar(const uint8_t* src, size_t len, uint8_t* dst, bool& carry_cr);

int32_t SkipWhitespaceScalar(const uint8_t* data, int32_t pos, int32_t total, int32_t& out_newlines);
int32_t ScanQuotedScalar(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii);
int32_t ScanIdentScalar(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii);

}

namespace eng::algo {
namespace text_simd = ::algo::text_simd;
}
