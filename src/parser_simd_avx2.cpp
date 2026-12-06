#if !defined(__AVX2__)
#error "parser_simd_avx2.cpp MUST be compiled with /arch:AVX2"
#endif

#include "parser_simd_avx2.h"
#include <cstring>
#include <immintrin.h>
#include <intrin.h>

namespace algo::text_simd {

int32_t SkipWhitespaceAvx2(const uint8_t* data, int32_t pos, int32_t total, int32_t& out_newlines) {
    if (!data || pos < 0 || pos >= total) return pos;
    const __m256i v_sp   = _mm256_set1_epi8(' ');
    const __m256i v_nl   = _mm256_set1_epi8('\n');
    const __m256i v_09   = _mm256_set1_epi8(0x09);
    const __m256i v_04   = _mm256_set1_epi8(0x04);
    const __m256i v_zero = _mm256_setzero_si256();

    // Two independent accumulators break the Skylake POPCNT false destination dependency chain.
    uint32_t nl_acc0 = 0u;
    uint32_t nl_acc1 = 0u;

    while (total - pos >= 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos + 32));

        const __m256i is_sp0   = _mm256_cmpeq_epi8(v0, v_sp);
        const __m256i sub9_0   = _mm256_sub_epi8(v0, v_09);
        const __m256i is_ctrl0 = _mm256_cmpeq_epi8(_mm256_subs_epu8(sub9_0, v_04), v_zero);
        const __m256i is_ws0   = _mm256_or_si256(is_sp0, is_ctrl0);
        const uint32_t ws_mask0 = static_cast<uint32_t>(_mm256_movemask_epi8(is_ws0));
        const uint32_t nl_mask0 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_nl)));

        if (ws_mask0 != 0xFFFFFFFFu) {
            const uint32_t idx = _tzcnt_u32(~ws_mask0);
            const uint32_t before_mask = (idx == 0u) ? 0u : ((1u << idx) - 1u);
            const uint32_t tail_nl = __popcnt(nl_mask0 & before_mask);
            out_newlines += static_cast<int32_t>(nl_acc0 + nl_acc1 + tail_nl);
            return pos + static_cast<int32_t>(idx);
        }

        const __m256i is_sp1   = _mm256_cmpeq_epi8(v1, v_sp);
        const __m256i sub9_1   = _mm256_sub_epi8(v1, v_09);
        const __m256i is_ctrl1 = _mm256_cmpeq_epi8(_mm256_subs_epu8(sub9_1, v_04), v_zero);
        const __m256i is_ws1   = _mm256_or_si256(is_sp1, is_ctrl1);
        const uint32_t ws_mask1 = static_cast<uint32_t>(_mm256_movemask_epi8(is_ws1));
        const uint32_t nl_mask1 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_nl)));

        const uint32_t c0 = __popcnt(nl_mask0);
        nl_acc0 += c0;
        if (ws_mask1 != 0xFFFFFFFFu) {
            const uint32_t idx = _tzcnt_u32(~ws_mask1);
            const uint32_t before_mask = (idx == 0u) ? 0u : ((1u << idx) - 1u);
            const uint32_t tail_nl = __popcnt(nl_mask1 & before_mask);
            out_newlines += static_cast<int32_t>(nl_acc0 + nl_acc1 + tail_nl);
            return pos + 32 + static_cast<int32_t>(idx);
        }

        const uint32_t c1 = __popcnt(nl_mask1);
        nl_acc1 += c1;
        pos += 64;
    }

    while (total - pos >= 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos));
        const __m256i is_sp   = _mm256_cmpeq_epi8(v, v_sp);
        const __m256i sub9    = _mm256_sub_epi8(v, v_09);
        const __m256i is_ctrl = _mm256_cmpeq_epi8(_mm256_subs_epu8(sub9, v_04), v_zero);
        const __m256i is_ws   = _mm256_or_si256(is_sp, is_ctrl);

        const uint32_t ws_mask = static_cast<uint32_t>(_mm256_movemask_epi8(is_ws));
        const uint32_t nl_mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_nl)));

        if (ws_mask == 0xFFFFFFFFu) {
            const uint32_t c = __popcnt(nl_mask);
            nl_acc0 += c;
            pos += 32;
        } else {
            const uint32_t idx = _tzcnt_u32(~ws_mask);
            const uint32_t before_mask = (idx == 0u) ? 0u : ((1u << idx) - 1u);
            const uint32_t tail_nl = __popcnt(nl_mask & before_mask);
            out_newlines += static_cast<int32_t>(nl_acc0 + nl_acc1 + tail_nl);
            return pos + static_cast<int32_t>(idx);
        }
    }
    out_newlines += static_cast<int32_t>(nl_acc0 + nl_acc1);
    return pos;
}

int32_t ScanQuotedAvx2(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii) {
    if (!data || pos < 0 || pos >= lim) return pos;
    const __m256i v_qt  = _mm256_set1_epi8('"');
    const __m256i v_bs  = _mm256_set1_epi8('\\');
    const __m256i v_nl  = _mm256_set1_epi8('\n');
    const __m256i v_nul = _mm256_setzero_si256();
    const __m256i v_20  = _mm256_set1_epi8(0x20);
    const __m256i v_7f  = _mm256_set1_epi8(0x7F);

    while (lim - pos >= 32) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos));
        __m256i stop = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_qt), _mm256_cmpeq_epi8(v, v_bs)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_nl), _mm256_cmpeq_epi8(v, v_nul)));
        if (reject_non_ascii) {
            __m256i bad = _mm256_or_si256(_mm256_cmpgt_epi8(v_20, v), _mm256_cmpeq_epi8(v, v_7f));
            stop = _mm256_or_si256(stop, bad);
        }
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(stop));
        if (mask != 0u) {
            return pos + static_cast<int32_t>(_tzcnt_u32(mask));
        }
        pos += 32;
    }
    return pos;
}

int32_t ScanIdentAvx2(const uint8_t* data, int32_t pos, int32_t lim, bool reject_non_ascii) {
    if (!data || pos < 0 || pos >= lim) return pos;
    const __m256i hi_lut = _mm256_setr_epi8(
        0x01, 0x00, 0x02, 0x04, 0x00, 0x00, 0x00, 0x08,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x02, 0x04, 0x00, 0x00, 0x00, 0x08,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00);
    const __m256i lo_lut = _mm256_setr_epi8(
        0x03, 0x02, 0x02, 0x02, 0x00, 0x00, 0x00, 0x00,
        0x02, 0x03, 0x01, 0x0D, 0x07, 0x0D, 0x04, 0x00,
        0x03, 0x02, 0x02, 0x02, 0x00, 0x00, 0x00, 0x00,
        0x02, 0x03, 0x01, 0x0D, 0x07, 0x0D, 0x04, 0x00);
    const __m256i v_0f   = _mm256_set1_epi8(0x0F);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_20   = _mm256_set1_epi8(0x20);
    const __m256i v_7f   = _mm256_set1_epi8(0x7F);

    while (lim - pos >= 32) {
        __m256i v  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos));
        __m256i lo = _mm256_and_si256(v, v_0f);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), v_0f);
        __m256i cls = _mm256_and_si256(_mm256_shuffle_epi8(hi_lut, hi),
                                       _mm256_shuffle_epi8(lo_lut, lo));
        __m256i is_stop = _mm256_cmpeq_epi8(cls, v_zero);
        uint32_t mask = ~static_cast<uint32_t>(_mm256_movemask_epi8(is_stop));
        if (reject_non_ascii) {
            __m256i bad = _mm256_or_si256(_mm256_cmpgt_epi8(v_20, v), _mm256_cmpeq_epi8(v, v_7f));
            mask |= static_cast<uint32_t>(_mm256_movemask_epi8(bad));
        }
        if (mask != 0u) {
            return pos + static_cast<int32_t>(_tzcnt_u32(mask));
        }
        pos += 32;
    }
    return pos;
}

int32_t FindNewlineAvx2(const uint8_t* data, int32_t pos, int32_t total) {
    if (!data || pos < 0 || pos >= total) return -1;
    const __m256i v_nl = _mm256_set1_epi8('\n');
    while (total - pos >= 32) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_nl)));
        if (mask != 0u) {
            return pos + static_cast<int32_t>(_tzcnt_u32(mask));
        }
        pos += 32;
    }
    while (pos < total) {
        if (data[pos] == '\n') return pos;
        ++pos;
    }
    return -1;
}

static inline void CopySmallLt32(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    // n is guaranteed in [1, 31]; forward order keeps dst <= src overlap safe.
    size_t off = 0u;
    if (n >= 16u) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst),
                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
        off = 16u;
    }
    if (n - off >= 8u) {
        uint64_t t = 0;
        std::memcpy(&t, src + off, 8u);
        std::memcpy(dst + off, &t, 8u);
        off += 8u;
    }
    if (n - off >= 4u) {
        uint32_t t = 0;
        std::memcpy(&t, src + off, 4u);
        std::memcpy(dst + off, &t, 4u);
        off += 4u;
    }
    if (n - off >= 2u) {
        uint16_t t = 0;
        std::memcpy(&t, src + off, 2u);
        std::memcpy(dst + off, &t, 2u);
        off += 2u;
    }
    if (off < n) {
        dst[off] = src[off];
    }
}

size_t NormalizeCrLfAvx2(const uint8_t* src, size_t len, uint8_t* dst, bool& carry_cr) {
    if (len == 0u) {
        return carry_cr ? 0u : static_cast<size_t>(-1);
    }
    if (!src) return 0u;
    const __m256i v_cr = _mm256_set1_epi8('\r');
    size_t i = 0;

    if (!carry_cr) {
        size_t p = 0;
        bool has_cr = false;
        while (len - p >= 32u) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + p));
            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_cr)));
            if (mask != 0u) {
                p += static_cast<size_t>(_tzcnt_u32(mask));
                has_cr = true;
                break;
            }
            p += 32;
        }
        if (!has_cr) {
            while (p < len) {
                if (src[p] == '\r') { has_cr = true; break; }
                ++p;
            }
        }
        if (!has_cr) {
            return static_cast<size_t>(-1);
        }
        if (!dst) return 0u;
        if (p > 0 && dst != src) {
            size_t c = 0;
            for (; p - c >= 32u; c += 32) {
                __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + c));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), v);
            }
            if (c < p) {
                CopySmallLt32(dst + c, src + c, p - c);
            }
        }
        i = p;
    } else {
        if (!dst) return 0u;
        // Guard in-place expansion when dst == src && carry_cr:
        // output can exceed input index by 1 byte unless src[0] == '\n'.
        // Shifting src forward by 1 byte (caller contract: dst capacity >= len + 1)
        // restores dst + out <= src + i for all scalar and AVX2 iterations.
        if (dst == src && src[0] != '\n') {
            std::memmove(dst + 1, src, len);
            src = dst + 1;
        }
    }

    size_t out = i;
    bool prev_cr = carry_cr;
    while (i < len) {
        if (!prev_cr) {
            while (len - i >= 32u) {
                __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_cr)));
                if (mask != 0u) {
                    const uint32_t idx = _tzcnt_u32(mask);
                    if (idx > 0u) {
                        CopySmallLt32(dst + out, src + i, static_cast<size_t>(idx));
                        out += static_cast<size_t>(idx);
                        i   += static_cast<size_t>(idx);
                    }
                    break;
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + out), v);
                i   += 32;
                out += 32;
            }
            if (i >= len) break;
        }

        uint8_t c = src[i++];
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

}
