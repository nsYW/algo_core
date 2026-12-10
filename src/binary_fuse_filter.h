#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace algo_core {

template <typename FingerprintT>
class BinaryFuseFilter {
    static_assert(std::is_same_v<FingerprintT, uint8_t> || std::is_same_v<FingerprintT, uint16_t>,
                  "BinaryFuseFilter supports uint8_t (BinaryFuse8) or uint16_t (BinaryFuse16)");

public:
    BinaryFuseFilter() noexcept = default;

    void Clear() noexcept {
        seed_                 = 0ULL;
        key_count_            = 0u;
        segment_length_       = 0u;
        segment_length_mask_  = 0u;
        segment_count_        = 0u;
        segment_count_length_ = 0u;
        fingerprints_.clear();
    }

    [[nodiscard]] bool   Valid() const noexcept { return !fingerprints_.empty(); }
    [[nodiscard]] size_t KeyCount() const noexcept { return key_count_; }
    [[nodiscard]] size_t SizeBytes() const noexcept { return fingerprints_.size() * sizeof(FingerprintT); }
    [[nodiscard]] double BitsPerKey() const noexcept {
        return (key_count_ == 0u) ? 0.0
                                  : (static_cast<double>(SizeBytes()) * 8.0 / static_cast<double>(key_count_));
    }

    // Builds the 3-wise Binary Fuse filter over `keys[0..count-1]`.
    // Duplicates in input are automatically deduplicated deterministically.
    bool Build(const uint64_t* keys, size_t count) {
        Clear();
        if (count == 0u) return true;
        if (!keys || count > 0x7FFFFFFFu) return false;

        std::vector<uint64_t> unique_keys(keys, keys + count);
        std::sort(unique_keys.begin(), unique_keys.end());
        unique_keys.erase(std::unique(unique_keys.begin(), unique_keys.end()), unique_keys.end());

        const size_t   n       = unique_keys.size();
        const uint32_t seg_len = CalculateSegmentLength(n);
        const uint32_t seg_msk = seg_len - 1u;

        uint32_t cap = CalculateInitialCapacity(n, seg_len);
        uint32_t seg_cnt = (cap + seg_len - 1u) / seg_len;
        if (seg_cnt < 3u) seg_cnt = 3u;
        cap = seg_cnt * seg_len;

        std::vector<uint8_t>  t2count;
        std::vector<uint64_t> t2hash;
        std::vector<uint32_t> alone;
        std::vector<uint64_t> rev_hash;
        std::vector<uint8_t>  rev_h;

        uint64_t cur_seed = 0x726B2B9D438B9D4DULL;

        for (uint32_t round = 0u; round < 64u; ++round) {
            // If 12 seeds fail at current capacity, grow by one segment for guaranteed termination.
            if (round > 0u && (round % 12u) == 0u) {
                ++seg_cnt;
                cap = seg_cnt * seg_len;
            }

            const uint32_t seg_cnt_len = (seg_cnt - 2u) * seg_len;
            cur_seed                   = Mix64(cur_seed + 0x9E3779B97F4A7C15ULL);

            t2count.assign(cap, 0u);
            t2hash.assign(cap, 0ULL);

            bool count_overflow = false;
            for (size_t i = 0u; i < n; ++i) {
                const uint64_t h  = Mix64(unique_keys[i] + cur_seed);
                uint32_t       h0 = 0u;
                uint32_t       h1 = 0u;
                uint32_t       h2 = 0u;
                HashLocations(h, seg_len, seg_msk, seg_cnt_len, h0, h1, h2);

                if (t2count[h0] == 255u || t2count[h1] == 255u || t2count[h2] == 255u) {
                    count_overflow = true;
                    break;
                }
                ++t2count[h0];
                ++t2count[h1];
                ++t2count[h2];
                t2hash[h0] ^= h;
                t2hash[h1] ^= h;
                t2hash[h2] ^= h;
            }
            if (count_overflow) continue;

            alone.clear();
            alone.reserve(cap);
            for (uint32_t s = 0u; s < cap; ++s) {
                if (t2count[s] == 1u) {
                    alone.push_back(s);
                }
            }

            rev_hash.clear();
            rev_h.clear();
            rev_hash.reserve(n);
            rev_h.reserve(n);

            size_t alone_head = 0u;
            while (alone_head < alone.size()) {
                const uint32_t idx = alone[alone_head++];
                if (t2count[idx] != 1u) continue;

                const uint64_t h  = t2hash[idx];
                uint32_t       h0 = 0u;
                uint32_t       h1 = 0u;
                uint32_t       h2 = 0u;
                HashLocations(h, seg_len, seg_msk, seg_cnt_len, h0, h1, h2);

                uint8_t found = 0u;
                if (idx == h0) {
                    found = 0u;
                    t2hash[h1] ^= h;
                    if (--t2count[h1] == 1u) alone.push_back(h1);
                    t2hash[h2] ^= h;
                    if (--t2count[h2] == 1u) alone.push_back(h2);
                } else if (idx == h1) {
                    found = 1u;
                    t2hash[h0] ^= h;
                    if (--t2count[h0] == 1u) alone.push_back(h0);
                    t2hash[h2] ^= h;
                    if (--t2count[h2] == 1u) alone.push_back(h2);
                } else {
                    found = 2u;
                    t2hash[h0] ^= h;
                    if (--t2count[h0] == 1u) alone.push_back(h0);
                    t2hash[h1] ^= h;
                    if (--t2count[h1] == 1u) alone.push_back(h1);
                }
                t2count[idx] = 0u;
                rev_hash.push_back(h);
                rev_h.push_back(found);
            }

            if (rev_hash.size() != n) continue;

            fingerprints_.assign(cap, static_cast<FingerprintT>(0u));
            for (size_t ri = n; ri > 0u; --ri) {
                const uint64_t     h     = rev_hash[ri - 1u];
                const uint8_t      found = rev_h[ri - 1u];
                const FingerprintT fp    = Fingerprint(h);
                uint32_t           h0    = 0u;
                uint32_t           h1    = 0u;
                uint32_t           h2    = 0u;
                HashLocations(h, seg_len, seg_msk, seg_cnt_len, h0, h1, h2);

                if (found == 0u) {
                    fingerprints_[h0] = static_cast<FingerprintT>(fp ^ fingerprints_[h1] ^ fingerprints_[h2]);
                } else if (found == 1u) {
                    fingerprints_[h1] = static_cast<FingerprintT>(fp ^ fingerprints_[h0] ^ fingerprints_[h2]);
                } else {
                    fingerprints_[h2] = static_cast<FingerprintT>(fp ^ fingerprints_[h0] ^ fingerprints_[h1]);
                }
            }

            seed_                 = cur_seed;
            key_count_            = n;
            segment_length_       = seg_len;
            segment_length_mask_  = seg_msk;
            segment_count_        = seg_cnt;
            segment_count_length_ = seg_cnt_len;
            return true;
        }

        Clear();
        return false;
    }

    bool Build(const std::vector<uint64_t>& keys) {
        return Build(keys.empty() ? nullptr : keys.data(), keys.size());
    }

    // Exact 3 branchless XOR probes. 0% false negatives for all keys inserted at Build().
    [[nodiscard]] inline bool Contains(uint64_t key) const noexcept {
        if (fingerprints_.empty()) return false;
        const uint64_t h  = Mix64(key + seed_);
        const uint32_t h0 = static_cast<uint32_t>(MulHi64(h, static_cast<uint64_t>(segment_count_length_)));
        const uint32_t h1 = (h0 + segment_length_) ^ static_cast<uint32_t>((h >> 18) & segment_length_mask_);
        const uint32_t h2 = (h0 + (segment_length_ << 1)) ^ static_cast<uint32_t>(h & segment_length_mask_);
        const FingerprintT f = Fingerprint(h);
        return f == static_cast<FingerprintT>(fingerprints_[h0] ^ fingerprints_[h1] ^ fingerprints_[h2]);
    }

private:
    [[nodiscard]] static inline uint64_t MulHi64(uint64_t a, uint64_t b) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
        uint64_t hi = 0ULL;
        (void)_umul128(a, b, &hi);
        return hi;
#elif defined(__SIZEOF_INT128__)
        return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b)) >> 64);
#else
        const uint64_t a_lo = static_cast<uint32_t>(a);
        const uint64_t a_hi = a >> 32;
        const uint64_t b_lo = static_cast<uint32_t>(b);
        const uint64_t b_hi = b >> 32;
        const uint64_t p0   = a_lo * b_lo;
        const uint64_t p1   = a_lo * b_hi;
        const uint64_t p2   = a_hi * b_lo;
        const uint64_t p3   = a_hi * b_hi;
        const uint64_t mid  = (p0 >> 32) + static_cast<uint32_t>(p1) + static_cast<uint32_t>(p2);
        return p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
#endif
    }

    [[nodiscard]] static inline uint64_t Mix64(uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        return x;
    }

    [[nodiscard]] static inline FingerprintT Fingerprint(uint64_t h) noexcept {
        return static_cast<FingerprintT>(h ^ (h >> 32));
    }

    static inline void HashLocations(uint64_t h,
                                     uint32_t seg_len,
                                     uint32_t seg_msk,
                                     uint32_t seg_cnt_len,
                                     uint32_t& h0,
                                     uint32_t& h1,
                                     uint32_t& h2) noexcept {
        h0 = static_cast<uint32_t>(MulHi64(h, static_cast<uint64_t>(seg_cnt_len)));
        h1 = (h0 + seg_len) ^ static_cast<uint32_t>((h >> 18) & seg_msk);
        h2 = (h0 + (seg_len << 1)) ^ static_cast<uint32_t>(h & seg_msk);
    }

    // Pure integer thresholds for 3.33^(k - 2.25), seg_len = 2^k (k in 2..18).
    [[nodiscard]] static uint32_t CalculateSegmentLength(size_t n) noexcept {
        static constexpr size_t kThresh[] = {
            4u,
            12u,
            38u,
            125u,
            415u,
            1380u,
            4600u,
            15300u,
            51000u,
            170000u,
            566000u,
            1885000u,
            6275000u,
            20900000u,
            69600000u
        };
        uint32_t k = 2u;
        for (size_t t : kThresh) {
            if (n >= t) ++k;
            else break;
        }
        return 1u << k;
    }

    [[nodiscard]] static uint32_t CalculateInitialCapacity(size_t n, uint32_t seg_len) noexcept {
        uint64_t factor_pm = 1125ULL;
        if (n < 64u) {
            factor_pm = 1600ULL;
        } else if (n < 512u) {
            factor_pm = 1400ULL;
        } else if (n < 4096u) {
            factor_pm = 1280ULL;
        } else if (n < 32768u) {
            factor_pm = 1200ULL;
        } else if (n < 262144u) {
            factor_pm = 1150ULL;
        }
        const uint64_t raw = (static_cast<uint64_t>(n) * factor_pm + 999ULL) / 1000ULL;
        const uint64_t min_cap = static_cast<uint64_t>(seg_len) * 3ULL;
        return static_cast<uint32_t>((raw > min_cap) ? raw : min_cap);
    }

    uint64_t                  seed_                 = 0ULL;
    size_t                    key_count_            = 0u;
    uint32_t                  segment_length_       = 0u;
    uint32_t                  segment_length_mask_  = 0u;
    uint32_t                  segment_count_        = 0u;
    uint32_t                  segment_count_length_ = 0u;
    std::vector<FingerprintT> fingerprints_;
};

using BinaryFuse8  = BinaryFuseFilter<uint8_t>;
using BinaryFuse16 = BinaryFuseFilter<uint16_t>;

static_assert(alignof(BinaryFuse8) <= 8u);
static_assert(alignof(BinaryFuse16) <= 8u);

} // namespace algo_core

namespace eng::algo {
using ::algo_core::BinaryFuseFilter;
using ::algo_core::BinaryFuse8;
using ::algo_core::BinaryFuse16;
} // namespace eng::algo
