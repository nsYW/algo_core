#pragma once

#include "robin_hood_flat.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <emmintrin.h>

namespace algo {

struct alignas(8) HashedStrSlot {
    uint32_t hash;
    uint32_t idx_plus_1;
};

class TlsHashedStrIndex {
public:
    static constexpr size_t   kMruSlots        = 8u;
    static constexpr int32_t  kMinIndexEntries = 16;
    static constexpr size_t   kKeyStride       = 40u;

    TlsHashedStrIndex() = default;
    ~TlsHashedStrIndex() noexcept {
        for (size_t i = 0u; i < kMruSlots; ++i) {
            std::free(entries_[i].table);
            entries_[i].table = nullptr;
        }
    }

    TlsHashedStrIndex(const TlsHashedStrIndex&)            = delete;
    TlsHashedStrIndex& operator=(const TlsHashedStrIndex&) = delete;

    [[nodiscard]] static ALGO_CORE_FORCEINLINE const char* KeyData(const uint8_t* k) noexcept {
        const uint64_t cap = *reinterpret_cast<const uint64_t*>(k + 0x18);
        return (cap > 0xFu) ? *reinterpret_cast<const char* const*>(k)
                            : reinterpret_cast<const char*>(k);
    }

    [[nodiscard]] static ALGO_CORE_FORCEINLINE bool AsciiStrCaseEqNul(
        const char* a, const char* b) noexcept {
        if (a == b) return true;
        if (!a || !b) return false;
        for (size_t i = 0u;; ++i) {
            uint32_t c1 = static_cast<uint8_t>(a[i]);
            uint32_t c2 = static_cast<uint8_t>(b[i]);
            if (c1 != c2) {
                if (static_cast<uint32_t>(c1 - 0x41u) <= 0x19u) c1 += 0x20u;
                if (static_cast<uint32_t>(c2 - 0x41u) <= 0x19u) c2 += 0x20u;
                if (c1 != c2) return false;
            }
            if (c1 == 0u) return true;
        }
    }

    [[nodiscard]] static ALGO_CORE_FORCEINLINE bool KeyEquals(
        const uint8_t* k, uint32_t nhash, uint64_t /*nlen*/, const char* nstr) noexcept {
        if (*reinterpret_cast<const uint32_t*>(k + 0x20) != nhash) return false;
        return AsciiStrCaseEqNul(KeyData(k), nstr);
    }

private:
    template<class Equal>
    static ALGO_CORE_FORCEINLINE int32_t ScanLive(
        const uint8_t* keys, int32_t n, uint32_t nhash, Equal eq) noexcept {
        if (!keys || n <= 0) return -1;
        int32_t i = 0;
        for (; i <= n - 8; i += 8) {
            const auto* p = keys + static_cast<size_t>(i) * kKeyStride;
            const auto hit = [&](int j) { return KeyHashAt(p, j) == nhash; };
            if (hit(0) || hit(1) || hit(2) || hit(3) ||
                hit(4) || hit(5) || hit(6) || hit(7)) break;
        }
        if (n - i >= 4 && n - i < 8) {
            const auto* p = keys + static_cast<size_t>(i) * kKeyStride;
            if (KeyHashAt(p, 0) != nhash && KeyHashAt(p, 1) != nhash &&
                KeyHashAt(p, 2) != nhash && KeyHashAt(p, 3) != nhash) i += 4;
        }
        for (; i <= n - 4; i += 4) {
            const uint8_t* base = keys + static_cast<size_t>(i) * kKeyStride;
            if (eq(base)) return i;
            if (eq(base + kKeyStride)) return i + 1;
            if (eq(base + 2 * kKeyStride)) return i + 2;
            if (eq(base + 3 * kKeyStride)) return i + 3;
        }
        for (; i < n; ++i) {
            if (eq(keys + static_cast<size_t>(i) * kKeyStride)) {
                return i;
            }
        }
        return -1;
    }

    static ALGO_CORE_FORCEINLINE __m128i FoldAscii(__m128i x) noexcept {
        const auto upper = _mm_cmpgt_epi8(_mm_add_epi8(x, _mm_set1_epi8(37)), _mm_set1_epi8(101));
        return _mm_or_si128(x, _mm_and_si128(upper, _mm_set1_epi8(0x20)));
    }

    static ALGO_CORE_FORCEINLINE bool RecordEqual(const uint8_t* k, const uint8_t* needle) noexcept {
        const auto* a = KeyData(k);
        const auto* b = KeyData(needle);
        if (a == b) return true;
        if (!a || !b) return false;
        if (((static_cast<uint8_t>(*a) ^ static_cast<uint8_t>(*b)) & 0xdfu) != 0u) return false;
        const bool inline_a = a == reinterpret_cast<const char*>(k);
        const bool inline_b = b == reinterpret_cast<const char*>(needle);
        if ((!inline_a && *reinterpret_cast<const uint64_t*>(k + 0x10) < 16u) ||
            (!inline_b && *reinterpret_cast<const uint64_t*>(needle + 0x10) < 16u))
            return AsciiStrCaseEqNul(a, b);
        const auto x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
        const auto y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
        const unsigned nul = _mm_movemask_epi8(_mm_cmpeq_epi8(x, _mm_setzero_si128()));
        const unsigned same = _mm_movemask_epi8(_mm_cmpeq_epi8(FoldAscii(x), FoldAscii(y)));
        if (((same ^ 0xffffu) & (nul ^ (nul - 1u))) != 0) return false;
        return nul != 0 || AsciiStrCaseEqNul(a + 16, b + 16);
    }

public:
    [[nodiscard]] static ALGO_CORE_FORCEINLINE int32_t FindLiveRecord(
        const uint8_t* keys, int32_t n, const uint8_t* needle) noexcept {
        if (!needle) return -1;
        const uint32_t hash = KeyHashAt(needle, 0);
        return ScanLive(keys, n, hash, [=](const uint8_t* k) {
            return KeyHashAt(k, 0) == hash && RecordEqual(k, needle);
        });
    }

    [[nodiscard]] static ALGO_CORE_FORCEINLINE int32_t LinearScan(
        const uint8_t* keys, int32_t n, uint32_t nhash, uint64_t nlen, const char* nstr) noexcept {
        return ScanLive(keys, n, nhash, [=](const uint8_t* k) {
            return KeyEquals(k, nhash, nlen, nstr);
        });
    }

    [[nodiscard]] ALGO_CORE_FORCEINLINE int32_t Find(
        const uint8_t* keys, int32_t n, uint32_t nhash, uint64_t nlen,
        const char* nstr, uint64_t /*session_epoch*/, int32_t /*keys_cap*/ = 0) noexcept {
        return LinearScan(keys, n, nhash, nlen, nstr);
    }

    [[nodiscard]] int32_t FindAppendOnly(const uint8_t* keys,
                                         int32_t n,
                                         uint32_t nhash,
                                         uint64_t nlen,
                                         const char* nstr,
                                         uint64_t mutation_epoch,
                                         int32_t keys_cap = 0) noexcept {
        if (n <= 0 || !keys) return -1;
        if (n < kMinIndexEntries || (mutation_epoch & 1ULL) != 0ULL) {
            return LinearScan(keys, n, nhash, nlen, nstr);
        }

        const uint64_t tick = ++tick_;
        Entry* hit = nullptr;
        Entry* victim = &entries_[0];

        for (size_t i = 0u; i < kMruSlots; ++i) {
            Entry& e = entries_[i];
            if (e.keys_ptr == keys) {
                hit = &e;
                break;
            }
            if (e.lru_tick < victim->lru_tick) {
                victim = &e;
            }
        }

        Entry* e = hit ? hit : victim;
        e->lru_tick = tick;

        const bool same_base = (hit != nullptr &&
                                e->table != nullptr &&
                                e->mutation_epoch == mutation_epoch &&
                                e->keys_cap == keys_cap &&
                                e->indexed_n > 0 &&
                                n >= e->indexed_n &&
                                CanaryMatches(*e, keys));

        if (!same_base) {
            if (!Rebuild(*e, keys, n, keys_cap, mutation_epoch)) {
                return LinearScan(keys, n, nhash, nlen, nstr);
            }
        } else if (n > e->indexed_n) {
            if (!Append(*e, keys, n)) {
                if (!Rebuild(*e, keys, n, keys_cap, mutation_epoch)) {
                    return LinearScan(keys, n, nhash, nlen, nstr);
                }
            }
        }

        const uint32_t mask = e->mask;
        uint32_t pos = Mix32(nhash) & mask;
        for (;;) {
            const HashedStrSlot s = e->table[pos];
            if (s.idx_plus_1 == 0u) {
                const int32_t fb = LinearScan(keys, n, nhash, nlen, nstr);
                if (fb >= 0) {
                    Rebuild(*e, keys, n, keys_cap, mutation_epoch);
                }
                return fb;
            }
            const int32_t idx = static_cast<int32_t>(s.idx_plus_1 - 1u);
            if (idx >= n) {
                Rebuild(*e, keys, n, keys_cap, mutation_epoch);
                return LinearScan(keys, n, nhash, nlen, nstr);
            }
            const uint8_t* const live_k = keys + static_cast<size_t>(idx) * kKeyStride;
            const uint32_t live_h = *reinterpret_cast<const uint32_t*>(live_k + 0x20);
            if (live_h != s.hash) {
                Rebuild(*e, keys, n, keys_cap, mutation_epoch);
                return LinearScan(keys, n, nhash, nlen, nstr);
            }
            if (s.hash == nhash && KeyEquals(live_k, nhash, nlen, nstr)) {
                return idx;
            }
            pos = (pos + 1u) & mask;
        }
    }

private:
    struct Entry {
        const uint8_t* keys_ptr      = nullptr;
        int32_t        indexed_n     = 0;
        int32_t        keys_cap      = 0;
        uint32_t       mask          = 0u;
        uint32_t       cap           = 0u;
        uint32_t       buf_cap       = 0u;
        uint32_t       h_first       = 0u;
        uint32_t       h_q1          = 0u;
        uint32_t       h_mid         = 0u;
        uint32_t       h_q3          = 0u;
        uint32_t       h_last        = 0u;
        uint64_t       mutation_epoch = 0ULL;
        uint64_t       lru_tick      = 0ULL;
        HashedStrSlot* table         = nullptr;
    };

    static ALGO_CORE_FORCEINLINE uint32_t KeyHashAt(const uint8_t* keys, int32_t idx) noexcept {
        return *reinterpret_cast<const uint32_t*>(keys + static_cast<size_t>(idx) * kKeyStride + 0x20);
    }

    static ALGO_CORE_FORCEINLINE void SaveCanary(Entry& e, const uint8_t* keys, int32_t n) noexcept {
        e.h_first = KeyHashAt(keys, 0);
        e.h_q1    = KeyHashAt(keys, n >> 2);
        e.h_mid   = KeyHashAt(keys, n >> 1);
        e.h_q3    = KeyHashAt(keys, (n * 3) >> 2);
        e.h_last  = KeyHashAt(keys, n - 1);
    }

    static ALGO_CORE_FORCEINLINE bool CanaryMatches(const Entry& e, const uint8_t* keys) noexcept {
        const int32_t m = e.indexed_n;
        return e.h_first == KeyHashAt(keys, 0) &&
               e.h_q1    == KeyHashAt(keys, m >> 2) &&
               e.h_mid   == KeyHashAt(keys, m >> 1) &&
               e.h_q3    == KeyHashAt(keys, (m * 3) >> 2) &&
               e.h_last  == KeyHashAt(keys, m - 1);
    }

    static ALGO_CORE_FORCEINLINE uint32_t Mix32(uint32_t h) noexcept {
        return (h * 0x9E3779B1u) ^ (h >> 16);
    }

    static uint32_t NextPow2(uint32_t v) noexcept {
        uint32_t p = 32u;
        while (p < v && p < (1u << 26)) {
            p <<= 1;
        }
        return p;
    }

    static void InsertFirstOccurrence(Entry& e, const uint8_t* keys, int32_t idx) noexcept {
        const uint8_t* const k = keys + static_cast<size_t>(idx) * kKeyStride;
        const uint32_t h = *reinterpret_cast<const uint32_t*>(k + 0x20);
        const uint64_t len = *reinterpret_cast<const uint64_t*>(k + 0x10);
        const char* const str = KeyData(k);
        const uint32_t mask = e.mask;
        uint32_t pos = Mix32(h) & mask;
        for (;;) {
            HashedStrSlot& s = e.table[pos];
            if (s.idx_plus_1 == 0u) {
                s.hash = h;
                s.idx_plus_1 = static_cast<uint32_t>(idx) + 1u;
                return;
            }
            if (s.hash == h) {
                const int32_t prev = static_cast<int32_t>(s.idx_plus_1 - 1u);
                if (KeyEquals(keys + static_cast<size_t>(prev) * kKeyStride, h, len, str)) {
                    return;
                }
            }
            pos = (pos + 1u) & mask;
        }
    }

    static bool Append(Entry& e, const uint8_t* keys, int32_t n) noexcept {
        if (static_cast<uint64_t>(n) * 2ULL > static_cast<uint64_t>(e.cap)) {
            return false;
        }
        for (int32_t i = e.indexed_n; i < n; ++i) {
            InsertFirstOccurrence(e, keys, i);
        }
        e.indexed_n = n;
        SaveCanary(e, keys, n);
        return true;
    }

    static bool Rebuild(Entry& e, const uint8_t* keys, int32_t n, int32_t keys_cap, uint64_t mutation_epoch) noexcept {
        if (n <= 0 || n > (1 << 24)) return false;
        const uint32_t need_cap = NextPow2(static_cast<uint32_t>(n) * 2u);
        if (need_cap < static_cast<uint32_t>(n) * 2u) return false;
        if (need_cap > e.buf_cap) {
            auto* nb = static_cast<HashedStrSlot*>(std::malloc(static_cast<size_t>(need_cap) * sizeof(HashedStrSlot)));
            if (!nb) return false;
            std::free(e.table);
            e.table = nb;
            e.buf_cap = need_cap;
        }
        std::memset(e.table, 0, static_cast<size_t>(need_cap) * sizeof(HashedStrSlot));
        e.keys_ptr      = keys;
        e.keys_cap      = keys_cap;
        e.cap           = need_cap;
        e.mask          = need_cap - 1u;
        e.indexed_n     = n;
        e.mutation_epoch = mutation_epoch;
        SaveCanary(e, keys, n);
        for (int32_t i = 0; i < n; ++i) {
            InsertFirstOccurrence(e, keys, i);
        }
        return true;
    }

    Entry    entries_[kMruSlots]{};
    uint64_t tick_ = 0ULL;
};

}
