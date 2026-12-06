#pragma once
// -----------------------------------------------------------------------------
// algo_core: Zero-allocation script variable formatting, MSVC std::unordered_map
// & std::string read/write primitives, and unaligned baseline SSE2 pair/pointer scans.
// Strictly header-only C++20, Win7-safe, baseline x86-64 SSE2, 100% deterministic.
// -----------------------------------------------------------------------------

#include "robin_hood_flat.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>

namespace algo {

// Exact decimal formatting for signed 32-bit integer (handles INT32_MIN safely, 0 heap allocs).
[[nodiscard]] ALGO_CORE_FORCEINLINE size_t FormatInt32Decimal(char* dst, int32_t val) noexcept {
    char tmp[16];
    uint32_t u = (val < 0) ? (0u - static_cast<uint32_t>(val)) : static_cast<uint32_t>(val);
    size_t n = 0u;
    do {
        tmp[n++] = static_cast<char>('0' + (u % 10u));
        u /= 10u;
    } while (u != 0u);
    size_t out = 0u;
    if (val < 0) dst[out++] = '-';
    while (n > 0u) {
        dst[out++] = tmp[--n];
    }
    return out;
}

// Exact decimal formatting for unsigned 32-bit integer (matches MSVC uint32_to_string, 0 heap allocs).
[[nodiscard]] ALGO_CORE_FORCEINLINE size_t FormatUInt32Decimal(char* dst, uint32_t u) noexcept {
    char tmp[16];
    size_t n = 0u;
    do {
        tmp[n++] = static_cast<char>('0' + (u % 10u));
        u /= 10u;
    } while (u != 0u);
    size_t out = 0u;
    while (n > 0u) {
        dst[out++] = tmp[--n];
    }
    return out;
}

// Copies src[0..len) into dst while converting ASCII 'A'..'Z' to 'a'..'z' (matches Clausewitz ToLower).
ALGO_CORE_FORCEINLINE void CopyAsciiLower(char* __restrict dst, const char* __restrict src, size_t len) noexcept {
    for (size_t i = 0u; i < len; ++i) {
        const uint8_t c = static_cast<uint8_t>(src[i]);
        dst[i] = static_cast<char>((c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z')) ? (c | 0x20u) : c);
    }
}

// Read-only probe of MSVC std::unordered_map<std::string, T> with FNV-1a 32-bit hash:
//   umap+0x08: _List._Myhead (end sentinel)
//   umap+0x18: _Vec._Myfirst (array of {_Last, _First} 16-byte bucket pairs)
//   umap+0x30: _Mask (power-of-two - 1)
//   node+0x08: _Next
//   node+0x10: std::string key (size at +0x20, cap at +0x28)
// Returns matching node pointer or nullptr. Zero allocations, 100% read-only.
[[nodiscard]] ALGO_CORE_FORCEINLINE const uint8_t* MsvcUnorderedMapFindFnv1a(
    const uint8_t* umap, const char* key_ptr, uint64_t key_len) noexcept {
    if (!umap || (key_len > 0ULL && !key_ptr)) return nullptr;
    const uint8_t* const buckets = *reinterpret_cast<const uint8_t* const*>(umap + 0x18);
    if (!buckets) return nullptr;
    const uint8_t* const end_node = *reinterpret_cast<const uint8_t* const*>(umap + 0x08);
    const uint64_t mask = *reinterpret_cast<const uint64_t*>(umap + 0x30);
    const uint32_t h = (key_len > 0ULL) ? Fnv1a32(key_ptr, static_cast<size_t>(key_len)) : 0x811c9dc5u;
    const uint8_t* const bkt = buckets + (static_cast<uint64_t>(h) & mask) * 16ULL;
    const uint8_t* node = *reinterpret_cast<const uint8_t* const*>(bkt + 0x08);
    if (!node || node == end_node) return nullptr;
    const uint8_t* const last_node = *reinterpret_cast<const uint8_t* const*>(bkt + 0x00);
    for (;;) {
        const uint64_t nlen = *reinterpret_cast<const uint64_t*>(node + 0x20);
        if (nlen == key_len) {
            if (key_len == 0ULL) return node;
            const uint64_t ncap = *reinterpret_cast<const uint64_t*>(node + 0x28);
            const char* const nptr = (ncap > 0xFu)
                ? *reinterpret_cast<const char* const*>(node + 0x10)
                : reinterpret_cast<const char*>(node + 0x10);
            if (nptr && SwarStrEq(key_ptr, nptr, static_cast<size_t>(key_len))) {
                return node;
            }
        }
        if (node == last_node) return nullptr;
        node = *reinterpret_cast<const uint8_t* const*>(node + 0x08);
        if (!node || node == end_node) return nullptr;
    }
}

// Single-shot MSVC x64 std::string constructor into uninitialized storage (out_std_str, 32 bytes).
// Handles SSO (<= 15B) with 0 allocations, and small heap (16..3999B, strictly below MSVC's
// 0x1000 _Big_allocation_threshold) with 1 op_new call. Returns false if len >= 4000 or op_new is null.
[[nodiscard]] ALGO_CORE_FORCEINLINE bool ConstructMsvcStringFast(
    uint8_t* out_std_str,
    const char* src,
    size_t len,
    void*(__fastcall* op_new)(size_t)) noexcept {
    if (!out_std_str || (len != 0u && !src)) return false;
    if (len <= 15u) {
        char* const dst = reinterpret_cast<char*>(out_std_str);
        if (len != 0u) {
            std::memcpy(dst, src, len);
        }
        dst[len] = '\0';
        *reinterpret_cast<uint64_t*>(out_std_str + 0x10) = static_cast<uint64_t>(len);
        *reinterpret_cast<uint64_t*>(out_std_str + 0x18) = 15ULL;
        return true;
    }
    if (len < 4000u && op_new != nullptr) {
        const size_t new_cap = len | 15u; // new_cap + 1 <= 4000 < 0x1000 (no big-alloc sentinel!)
        char* const dst = reinterpret_cast<char*>(op_new(new_cap + 1u));
        if (!dst) return false;
        std::memcpy(dst, src, len);
        dst[len] = '\0';
        *reinterpret_cast<char**>(out_std_str)           = dst;
        *reinterpret_cast<uint64_t*>(out_std_str + 0x10) = static_cast<uint64_t>(len);
        *reinterpret_cast<uint64_t*>(out_std_str + 0x18) = static_cast<uint64_t>(new_cap);
        return true;
    }
    return false;
}

// Baseline unaligned SSE2 2x64-bit pointer linear scan; returns index in [0, count) or count if absent.
[[nodiscard]] ALGO_CORE_FORCEINLINE int32_t SimdFindPtr64_SSE2(
    void* const* data, int32_t count, const void* needle) noexcept {
    int32_t i = 0;
    const __m128i v_needle = _mm_set1_epi64x(static_cast<long long>(reinterpret_cast<uintptr_t>(needle)));
    for (; i + 2 <= count; i += 2) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i));
        const int mask = _mm_movemask_epi8(_mm_cmpeq_epi32(v, v_needle));
        if ((mask & 0x00FF) == 0x00FF) return i;
        if ((mask & 0xFF00) == 0xFF00) return i + 1;
    }
    if (i < count && data[i] == needle) return i;
    return count;
}

// Baseline unaligned SSE2 4-entry (64B/cacheline) all-zero check on 16-byte {key64, val64} pairs.
[[nodiscard]] ALGO_CORE_FORCEINLINE bool SimdPair16AllZeroSecond_SSE2(
    const uint8_t* data, int32_t count) noexcept {
    if (count <= 0) return true;
    const __m128i zero = _mm_setzero_si128();
    int32_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const uint8_t* const p = data + static_cast<int64_t>(i) * 16LL;
        const __m128i e0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        const __m128i e1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
        const __m128i e2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32));
        const __m128i e3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48));
        const __m128i v01 = _mm_unpackhi_epi64(e0, e1);
        const __m128i v23 = _mm_unpackhi_epi64(e2, e3);
        const __m128i any_nz = _mm_or_si128(v01, v23);
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(any_nz, zero)) != 0xFFFF) {
            return false;
        }
    }
    for (; i < count; ++i) {
        if (*reinterpret_cast<const int64_t*>(data + static_cast<int64_t>(i) * 16LL + 8LL) != 0LL) {
            return false;
        }
    }
    return true;
}

// Baseline unaligned SSE2 2-entry key lookup on 16-byte {key64, val64} pairs.
[[nodiscard]] ALGO_CORE_FORCEINLINE bool SimdPair16FindFirst_SSE2(
    const uint8_t* data, int32_t count, const void* key, int64_t& out_val) noexcept {
    if (count <= 0) return false;
    const __m128i v_key = _mm_set1_epi64x(static_cast<long long>(reinterpret_cast<uintptr_t>(key)));
    int32_t i = 0;
    for (; i + 2 <= count; i += 2) {
        const uint8_t* const p = data + static_cast<int64_t>(i) * 16LL;
        const __m128i e0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        const __m128i e1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
        const __m128i keys = _mm_unpacklo_epi64(e0, e1);
        const int m = _mm_movemask_epi8(_mm_cmpeq_epi32(keys, v_key));
        if ((m & 0x00FF) == 0x00FF) {
            out_val = *reinterpret_cast<const int64_t*>(p + 8);
            return true;
        }
        if ((m & 0xFF00) == 0xFF00) {
            out_val = *reinterpret_cast<const int64_t*>(p + 24);
            return true;
        }
    }
    if (i < count) {
        const uint8_t* const p = data + static_cast<int64_t>(i) * 16LL;
        if (*reinterpret_cast<const void* const*>(p) == key) {
            out_val = *reinterpret_cast<const int64_t*>(p + 8);
            return true;
        }
    }
    return false;
}

// Baseline unaligned SSE2 4x int64_t zero-block test: returns true iff any of p[0..3] != 0.
[[nodiscard]] ALGO_CORE_FORCEINLINE bool SimdAnyNonZero4Int64_SSE2(const int64_t* p) noexcept {
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
    const __m128i z = _mm_setzero_si128();
    return _mm_movemask_epi8(_mm_cmpeq_epi32(_mm_or_si128(a, b), z)) != 0xFFFF;
}

} // namespace algo
