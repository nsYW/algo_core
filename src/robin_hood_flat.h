#pragma once
// -----------------------------------------------------------------------------
// algo_core: FNV-1a 32-bit hash, exact 8-byte SWAR string equality, MSVC SSO
// string resolver, and Clausewitz stride-24 Pair64 Robin-Hood flat map probe.
// Strictly header-only C++20, Win7-safe, baseline x86-64 / SSE2 safe,
// no alignas(16) on external-memory views, 100% deterministic.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef ALGO_CORE_FORCEINLINE
#if defined(_MSC_VER)
#define ALGO_CORE_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define ALGO_CORE_FORCEINLINE inline __attribute__((always_inline))
#else
#define ALGO_CORE_FORCEINLINE inline
#endif
#endif

namespace algo {

// -----------------------------------------------------------------------------
// Fnv1a32(s, len)
// 4x unrolled byte-exact 32-bit FNV-1a hash (offset basis 0x811c9dc5, prime 0x01000193).
// -----------------------------------------------------------------------------
[[nodiscard]] ALGO_CORE_FORCEINLINE uint32_t Fnv1a32(const char* s, size_t len) noexcept {
    uint32_t h = 0x811c9dc5u;
    if (!s || len == 0u) {
        return h;
    }
    const auto* const u = reinterpret_cast<const uint8_t*>(s);
    size_t i = 0u;
    for (; i + 4u <= len; i += 4u) {
        h = (h ^ u[i + 0u]) * 0x01000193u;
        h = (h ^ u[i + 1u]) * 0x01000193u;
        h = (h ^ u[i + 2u]) * 0x01000193u;
        h = (h ^ u[i + 3u]) * 0x01000193u;
    }
    for (; i < len; ++i) {
        h = (h ^ u[i]) * 0x01000193u;
    }
    return h;
}

// -----------------------------------------------------------------------------
// SwarStrEq(a, b, len)
// Exact 8-byte unaligned SWAR byte equality check covering 100% of [0, len)
// without reading past either buffer end.
// -----------------------------------------------------------------------------
[[nodiscard]] ALGO_CORE_FORCEINLINE bool SwarStrEq(
    const char* a, const char* b, size_t len) noexcept {
    if (len == 0u) {
        return true;
    }
    if (!a || !b) {
        return false;
    }
    if (len >= 8u) {
        uint64_t a0 = 0u, b0 = 0u, a1 = 0u, b1 = 0u;
        std::memcpy(&a0, a, 8u);
        std::memcpy(&b0, b, 8u);
        if (a0 != b0) {
            return false;
        }
        const size_t tail_off = len - 8u;
        std::memcpy(&a1, a + tail_off, 8u);
        std::memcpy(&b1, b + tail_off, 8u);
        if (a1 != b1) {
            return false;
        }
        if (len <= 16u) {
            return true;
        }
        // Every iteration has off < len - 8 => off + 8 <= len - 1 < len (strictly in bounds),
        // and upon exit off >= tail_off so [0, off) U [tail_off, len) == [0, len).
        size_t off = 8u;
        while (off < tail_off) {
            std::memcpy(&a0, a + off, 8u);
            std::memcpy(&b0, b + off, 8u);
            if (a0 != b0) {
                return false;
            }
            off += 8u;
        }
        return true;
    }
    if (len >= 4u) {
        uint32_t a0 = 0u, b0 = 0u, a1 = 0u, b1 = 0u;
        std::memcpy(&a0, a, 4u);
        std::memcpy(&b0, b, 4u);
        std::memcpy(&a1, a + len - 4u, 4u);
        std::memcpy(&b1, b + len - 4u, 4u);
        return (a0 == b0) && (a1 == b1);
    }
    for (size_t i = 0u; i < len; ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// PdxStringView & ResolvePdxSsoPtr
// Non-owning view matching Paradox { const char* ptr; uint64_t len; } ABI (8B aligned),
// plus release-ABI MSVC x64 std::string SSO resolver (cap > 15 ? heap ptr : inline buf).
// -----------------------------------------------------------------------------
struct PdxStringView {
    const char* ptr = nullptr;
    uint64_t    len = 0u;

    [[nodiscard]] constexpr const char* data() const noexcept { return ptr; }
    [[nodiscard]] constexpr size_t      size() const noexcept { return static_cast<size_t>(len); }
    [[nodiscard]] constexpr bool        empty() const noexcept { return len == 0u; }

    [[nodiscard]] ALGO_CORE_FORCEINLINE uint32_t HashFnv1a32() const noexcept {
        return Fnv1a32(ptr, static_cast<size_t>(len));
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE bool Equals(
        const char* other_ptr, size_t other_len) const noexcept {
        return static_cast<size_t>(len) == other_len && SwarStrEq(ptr, other_ptr, other_len);
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE bool Equals(const PdxStringView& other) const noexcept {
        return len == other.len && SwarStrEq(ptr, other.ptr, static_cast<size_t>(len));
    }
};
static_assert(sizeof(PdxStringView) == 16u);
static_assert(alignof(PdxStringView) == 8u);

// Resolves a 32-byte release-ABI MSVC x64 std::string:
//   [+0x00..+0x0F] inline char[16] or heap char*
//   [+0x10]        uint64_t size
//   [+0x18]        uint64_t capacity (SSO threshold = 15)
[[nodiscard]] ALGO_CORE_FORCEINLINE const char* ResolvePdxSsoPtr(
    const uint8_t* sso_str, size_t& out_len) noexcept {
    if (!sso_str) {
        out_len = 0u;
        return nullptr;
    }
    uint64_t sz  = 0u;
    uint64_t cap = 0u;
    std::memcpy(&sz,  sso_str + 0x10, sizeof(uint64_t));
    std::memcpy(&cap, sso_str + 0x18, sizeof(uint64_t));
    out_len = static_cast<size_t>(sz);
    if (cap > 15u) {
        const char* heap_ptr = nullptr;
        std::memcpy(&heap_ptr, sso_str, sizeof(const char*));
        return heap_ptr;
    }
    return reinterpret_cast<const char*>(sso_str);
}

[[nodiscard]] ALGO_CORE_FORCEINLINE PdxStringView ResolvePdxSsoView(
    const uint8_t* sso_str) noexcept {
    size_t len = 0u;
    const char* p = ResolvePdxSsoPtr(sso_str, len);
    return PdxStringView{p, static_cast<uint64_t>(len)};
}

// -----------------------------------------------------------------------------
// PackPair64 & RobinHoodPair64Find(map, key)
// Generic Clausewitz Robin-Hood stride-24 Pair64 flat-map probe.
//
// External map header layout (8B aligned):
//   [+0x08] const uint8_t* buckets
//   [+0x14] int32_t        mask (power-of-2 minus 1)
//
// Bucket layout (stride = 0x18 = 24 bytes):
//   [+0x04] uint8_t  psl (1-based probe sequence length; 0 = empty / tail sentinel)
//   [+0x08] uint64_t key (little-endian { uint32_t k0, uint32_t k1 })
//   [+0x10] uint64_t value (8-byte value slot; pointer returned on hit)
//
// Returns pointer to value slot (`bucket + 0x10`) on hit, or `nullptr` on miss.
// -----------------------------------------------------------------------------
[[nodiscard]] constexpr uint64_t PackPair64(uint32_t k0, uint32_t k1) noexcept {
    return static_cast<uint64_t>(k0) | (static_cast<uint64_t>(k1) << 32);
}

[[nodiscard]] ALGO_CORE_FORCEINLINE void* RobinHoodPair64Find(
    const uint8_t* map, uint64_t key) noexcept {
    if (!map) {
        return nullptr;
    }
    const uint8_t* buckets = nullptr;
    std::memcpy(&buckets, map + 0x08, sizeof(buckets));
    if (!buckets) {
        return nullptr;
    }
    int32_t mask32 = 0;
    std::memcpy(&mask32, map + 0x14, sizeof(mask32));
    if (mask32 < 0) {
        return nullptr;
    }
    const int64_t mask = static_cast<int64_t>(mask32);

    const uint32_t k0 = static_cast<uint32_t>(key);
    const uint32_t k1 = static_cast<uint32_t>(key >> 32);
    const uint64_t combined = (static_cast<uint64_t>(k0) << 32) | static_cast<uint64_t>(k1);
    const uint64_t prod = combined * 0x49631A45ULL;
    const int64_t idx = (static_cast<int64_t>(static_cast<int32_t>(prod >> 32)) ^
                         static_cast<int64_t>(static_cast<int32_t>(prod))) & mask;

    const uint8_t* b = buckets + idx * 0x18LL;
    uint32_t psl = 1u;
    if (static_cast<uint32_t>(b[4]) >= psl) {
        do {
            uint64_t bk = 0u;
            std::memcpy(&bk, b + 0x08, sizeof(uint64_t));
            if (bk == key) {
                return const_cast<uint8_t*>(b + 0x10);
            }
            b += 0x18;
            ++psl;
        } while (psl <= static_cast<uint32_t>(b[4]));
    }
    return nullptr;
}

} // namespace algo

namespace eng::algo {
using ::algo::Fnv1a32;
using ::algo::SwarStrEq;
using ::algo::PdxStringView;
using ::algo::ResolvePdxSsoPtr;
using ::algo::ResolvePdxSsoView;
using ::algo::PackPair64;
using ::algo::RobinHoodPair64Find;
} // namespace eng::algo
