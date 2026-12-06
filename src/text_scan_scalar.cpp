#if defined(__AVX__) || defined(__AVX2__)
#error "text_scan_scalar.cpp MUST be compiled as baseline x86-64 (NO /arch:AVX or /arch:AVX2)"
#endif

#include "parser_simd_avx2.h"
#include "algo_cpuid.h"
#include <cstring>

namespace algo::text_simd {

SimdLevel DetectSimdLevel() {
    const auto& f = eng::algo::GetSimdCaps();
    if (f.has_avx2_full) return SimdLevel::Avx2;
    if (f.has_ssse3)     return SimdLevel::Ssse3;
    return SimdLevel::Scalar;
}

size_t NormalizeCrLfScalar(const uint8_t* src, size_t len, uint8_t* dst, bool& carry_cr) {
    if (len == 0u || !src || !dst) return 0u;
    // Guard in-place expansion when dst == src && carry_cr:
    // output can exceed input index by 1 byte unless src[0] == '\n'.
    if (dst == src && carry_cr && src[0] != '\n') {
        std::memmove(dst + 1, src, len);
        src = dst + 1;
    }
    size_t out = 0;
    bool prev_cr = carry_cr;
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = src[i];
        if (prev_cr && c != '\n') {
            dst[out++] = '\r';
        }
        prev_cr = (c == '\r');
        if (!prev_cr) {
            dst[out++] = c;
        }
    }
    carry_cr = prev_cr;
    return out;
}

int32_t SkipWhitespaceScalar(const uint8_t* data, int32_t pos, int32_t total, int32_t& out_newlines) {
    if (!data || pos < 0 || pos >= total) return pos;
    while (pos < total) {
        uint8_t c = data[pos];
        if (c == ' ' || (c >= 0x09 && c <= 0x0D)) {
            if (c == '\n') ++out_newlines;
            ++pos;
        } else {
            break;
        }
    }
    return pos;
}

int32_t ScanQuotedScalar(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii) {
    if (!data || pos < 0 || pos >= lim) return pos;
    while (pos < lim) {
        uint8_t c = data[pos];
        if (c == '"' || c == '\\' || c == '\n' || c == 0u) break;
        if (reject_non_ascii && (c < 0x20u || c >= 0x7Fu)) break;
        ++pos;
    }
    return pos;
}

int32_t ScanIdentScalar(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii) {
    if (!data || pos < 0 || pos >= lim) return pos;
    while (pos < lim) {
        uint8_t c = data[pos];
        if (c == 0u || c == ' ' || (c >= 0x09 && c <= 0x0D) ||
            c == '!' || c == '"' || c == '#' || c == '(' || c == ')' ||
            c == ',' || c == ';' || c == '<' || c == '=' || c == '>' ||
            c == '{' || c == '}') {
            break;
        }
        if (reject_non_ascii && (c < 0x20u || c >= 0x7Fu)) break;
        ++pos;
    }
    return pos;
}

}
