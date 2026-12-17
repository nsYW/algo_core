#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace eng::algo {

struct KeyVal16 {
    int32_t  key;
    uint32_t pad;
    uint64_t val;
};
static_assert(sizeof(KeyVal16) == 16u, "KeyVal16 must be 16 bytes");

inline bool KeyVal16Less(const KeyVal16& a, const KeyVal16& b) noexcept {
    return (a.key != b.key) ? (a.key < b.key) : (a.val < b.val);
}

inline void InsertionSortKeyVal16(KeyVal16* a, size_t n) noexcept {
    for (size_t i = 1u; i < n; ++i) {
        const KeyVal16 v = a[i];
        size_t j = i;
        while (j > 0u && KeyVal16Less(v, a[j - 1u])) {
            a[j] = a[j - 1u];
            --j;
        }
        a[j] = v;
    }
}

// O(N) 4-pass 8-bit LSD Radix Sort on signed int32_t key (XOR 0x80000000 -> unsigned order),
// skipping any constant byte passes + tie-breaking equal keys by uint64_t val ascending.
inline void RadixSortKeyVal16Sequential(KeyVal16* a, size_t n, std::vector<KeyVal16>& tmp) {
    if (!a || n <= 1u) return;
    if (n <= 32u) {
        InsertionSortKeyVal16(a, n);
        return;
    }
    if (n < 192u || n > 0xFFFFFFFFu) {
        std::stable_sort(a, a + n, KeyVal16Less);
        return;
    }

    uint32_t hist[4][256]{};
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t uk = static_cast<uint32_t>(a[i].key) ^ 0x80000000u;
        ++hist[0][uk & 0xFFu];
        ++hist[1][(uk >> 8) & 0xFFu];
        ++hist[2][(uk >> 16) & 0xFFu];
        ++hist[3][(uk >> 24) & 0xFFu];
    }

    if (tmp.size() < n) tmp.resize(n);
    KeyVal16* src = a;
    KeyVal16* dst = tmp.data();

    for (int pass = 0; pass < 4; ++pass) {
        bool all_same = false;
        for (int b = 0; b < 256; ++b) {
            if (hist[pass][b] == n) {
                all_same = true;
                break;
            }
        }
        if (all_same) continue;

        uint32_t sum = 0u;
        for (int b = 0; b < 256; ++b) {
            const uint32_t c = hist[pass][b];
            hist[pass][b] = sum;
            sum += c;
        }
        const int shift = pass * 8;
        for (size_t i = 0u; i < n; ++i) {
            const uint32_t uk = static_cast<uint32_t>(src[i].key) ^ 0x80000000u;
            const uint32_t bucket = (uk >> shift) & 0xFFu;
            dst[hist[pass][bucket]++] = src[i];
        }
        std::swap(src, dst);
    }

    if (src != a) {
        std::memcpy(a, src, n * sizeof(KeyVal16));
    }

    size_t i = 0u;
    while (i < n) {
        size_t j = i + 1u;
        const int32_t k = a[i].key;
        while (j < n && a[j].key == k) ++j;
        const size_t run = j - i;
        if (run > 1u) {
            if (run <= 32u) {
                for (size_t p = i + 1u; p < j; ++p) {
                    const KeyVal16 v = a[p];
                    size_t q = p;
                    while (q > i && v.val < a[q - 1u].val) {
                        a[q] = a[q - 1u];
                        --q;
                    }
                    a[q] = v;
                }
            } else {
                std::sort(a + i, a + j, [](const KeyVal16& x, const KeyVal16& y) noexcept {
                    return x.val < y.val;
                });
            }
        }
        i = j;
    }
}

// Floyd's Hole-Sift binary heap sift-down (half the memory writes of swap-sift;
// preserves exact child-selection & tie-break semantics via PriorFn(a, b) == true when a has higher priority).
template <typename ElemT, typename PriorFn>
inline void FloydBinaryHeapSiftDown(ElemT* data, int32_t size, int32_t idx, PriorFn&& prior) noexcept {
    if (size <= 1 || idx < 0 || idx >= size) return;
    int32_t cur = idx;
    const ElemT saved = data[cur];
    const int32_t half = size >> 1;
    while (cur < half) {
        int32_t best = (cur << 1) + 1;
        const int32_t right = best + 1;
        if (right < size && prior(data[right], data[best])) {
            best = right;
        }
        if (!prior(data[best], saved)) {
            break;
        }
        data[cur] = data[best];
        cur = best;
    }
    if (cur != idx) {
        data[cur] = saved;
    }
}

} // namespace eng::algo
