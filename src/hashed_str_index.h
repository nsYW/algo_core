#pragma once
// -----------------------------------------------------------------------------
// algo_core: Per-thread MRU O(1) hash index for append-only Clausewitz
// 40-byte CHashedString lookup tables ({std::string(32B), uint32_t hash, pad}).
// Header-only C++20, zero locks, baseline x86-64, 100% deterministic first-match.
// -----------------------------------------------------------------------------

#include "robin_hood_flat.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace algo {

struct alignas(8) HashedStrSlot {
    uint32_t hash;
    uint32_t idx_plus_1; // 0 = empty; else 1-based index into keys[]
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

    [[nodiscard]] static ALGO_CORE_FORCEINLINE bool KeyEquals(
        const uint8_t* k, uint32_t nhash, uint64_t nlen, const char* nstr) noexcept {
        if (*reinterpret_cast<const uint32_t*>(k + 0x20) != nhash) return false;
        if (*reinterpret_cast<const uint64_t*>(k + 0x10) != nlen) return false;
        if (nlen == 0ULL) return true;
        return SwarStrEq(KeyData(k), nstr, static_cast<size_t>(nlen));
    }

    [[nodiscard]] static ALGO_CORE_FORCEINLINE int32_t LinearScan(
        const uint8_t* keys, int32_t n, uint32_t nhash, uint64_t nlen, const char* nstr) noexcept {
        for (int32_t i = 0; i < n; ++i) {
            if (KeyEquals(keys + static_cast<size_t>(i) * kKeyStride, nhash, nlen, nstr)) {
                return i;
            }
        }
        return -1;
    }

    // Returns first matching index in [0, n), or -1 if absent.
    // session_epoch: even = valid generation; odd = invalidation in progress (bypasses cache).
    [[nodiscard]] int32_t Find(const uint8_t* keys,
                               int32_t n,
                               uint32_t nhash,
                               uint64_t nlen,
                               const char* nstr,
                               uint64_t session_epoch,
                               int32_t keys_cap = 0) noexcept {
        if (n <= 0 || !keys) return -1;
        if (n < kMinIndexEntries || (session_epoch & 1ULL) != 0ULL) {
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
                                e->session_epoch == session_epoch &&
                                e->keys_cap == keys_cap &&
                                e->indexed_n > 0 &&
                                n >= e->indexed_n &&
                                CanaryMatches(*e, keys));

        if (!same_base) {
            if (!Rebuild(*e, keys, n, keys_cap, session_epoch)) {
                return LinearScan(keys, n, nhash, nlen, nstr);
            }
        } else if (n > e->indexed_n) {
            if (!Append(*e, keys, n)) {
                if (!Rebuild(*e, keys, n, keys_cap, session_epoch)) {
                    return LinearScan(keys, n, nhash, nlen, nstr);
                }
            }
        }

        // Probe open-addressing index; always verify live keys[idx] hash + string on every match.
        const uint32_t mask = e->mask;
        uint32_t pos = Mix32(nhash) & mask;
        for (;;) {
            const HashedStrSlot s = e->table[pos];
            if (s.idx_plus_1 == 0u) {
                return -1;
            }
            const int32_t idx = static_cast<int32_t>(s.idx_plus_1 - 1u);
            if (idx >= n) {
                Rebuild(*e, keys, n, keys_cap, session_epoch);
                return LinearScan(keys, n, nhash, nlen, nstr);
            }
            const uint8_t* const live_k = keys + static_cast<size_t>(idx) * kKeyStride;
            const uint32_t live_h = *reinterpret_cast<const uint32_t*>(live_k + 0x20);
            if (live_h != s.hash) {
                // Live array was mutated in-place; rebuild index and return exact linear scan.
                Rebuild(*e, keys, n, keys_cap, session_epoch);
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
        uint64_t       session_epoch = 0ULL;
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
                    return; // preserve first-occurrence semantics
                }
            }
            pos = (pos + 1u) & mask;
        }
    }

    static bool Append(Entry& e, const uint8_t* keys, int32_t n) noexcept {
        if (static_cast<uint64_t>(n) * 2ULL > static_cast<uint64_t>(e.cap)) {
            return false; // needs resize via Rebuild
        }
        for (int32_t i = e.indexed_n; i < n; ++i) {
            InsertFirstOccurrence(e, keys, i);
        }
        e.indexed_n = n;
        SaveCanary(e, keys, n);
        return true;
    }

    static bool Rebuild(Entry& e, const uint8_t* keys, int32_t n, int32_t keys_cap, uint64_t session_epoch) noexcept {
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
        e.session_epoch = session_epoch;
        SaveCanary(e, keys, n);
        for (int32_t i = 0; i < n; ++i) {
            InsertFirstOccurrence(e, keys, i);
        }
        return true;
    }

    Entry    entries_[kMruSlots]{};
    uint64_t tick_ = 0ULL;
};

} // namespace algo
