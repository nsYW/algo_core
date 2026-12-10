#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace algo_core {

class PtrHashIndex {
public:
    PtrHashIndex() noexcept = default;

    void Clear() noexcept {
        n_           = 0u;
        num_buckets_ = 0u;
        num_slots_   = 0u;
        seed_        = 0ULL;
        pilots_.clear();
        remap_.clear();
    }

    [[nodiscard]] bool     Valid() const noexcept { return n_ > 0u && !pilots_.empty(); }
    [[nodiscard]] uint32_t KeyCount() const noexcept { return n_; }
    [[nodiscard]] uint32_t BucketCount() const noexcept { return num_buckets_; }
    [[nodiscard]] uint32_t SlotCount() const noexcept { return num_slots_; }

    [[nodiscard]] size_t SizeBytes() const noexcept {
        return pilots_.size() * sizeof(uint8_t) + remap_.size() * sizeof(uint32_t);
    }

    [[nodiscard]] double PilotBitsPerKey() const noexcept {
        return (n_ == 0u) ? 0.0 : (static_cast<double>(pilots_.size()) * 8.0 / static_cast<double>(n_));
    }

    [[nodiscard]] double BitsPerKey() const noexcept {
        return (n_ == 0u) ? 0.0 : (static_cast<double>(SizeBytes()) * 8.0 / static_cast<double>(n_));
    }

    // Builds an exact minimal perfect hash bijection from `n` distinct 64-bit hashes onto [0, n).
    // Returns false if input contains duplicate 64-bit hashes or invalid arguments.
    bool Build(const uint64_t* key_hashes, size_t count) {
        Clear();
        if (count == 0u) return true;
        if (!key_hashes || count > 0x7FFFFFFFu) return false;

        if (count == 1u) {
            n_           = 1u;
            num_buckets_ = 1u;
            num_slots_   = 2u;
            seed_        = 0x9E3779B97F4A7C15ULL;
            pilots_.assign(1u, 0u);
            remap_.assign(1u, 0u);
            return true;
        }

        // Verify all input 64-bit hashes are distinct.
        {
            std::vector<uint64_t> sorted_chk(key_hashes, key_hashes + count);
            std::sort(sorted_chk.begin(), sorted_chk.end());
            for (size_t i = 1u; i < count; ++i) {
                if (sorted_chk[i] == sorted_chk[i - 1u]) {
                    return false;
                }
            }
        }

        const uint32_t n = static_cast<uint32_t>(count);

        // Tier 0: compact (~2.1-2.4 b/key); Tier 1: looser fallback load for adversarial sets.
        struct BuildConfig {
            uint32_t lambda_num; // bucket target = n * lambda_den / lambda_num
            uint32_t lambda_den;
            uint32_t extra_permille; // extra slots = max(min_extra, n * extra_permille / 1000)
            uint32_t min_extra;
            uint32_t max_seeds;
        };

        const BuildConfig configs[3] = {
            {(n >= 1024u) ? 39u : 30u, 10u, (n >= 1024u) ? 10u : 40u, 8u, 8u},
            {32u, 10u, 25u, 16u, 8u},
            {24u, 10u, 60u, 32u, 16u},
        };

        std::vector<uint64_t> mixed(count);
        std::vector<uint32_t> bucket_head;
        std::vector<uint32_t> bucket_keys;
        std::vector<uint32_t> bucket_order;
        std::vector<int32_t>  slot_owner;
        std::vector<uint32_t> pending;
        std::vector<uint32_t> trial_slots;
        std::vector<uint32_t> evict_list;

        uint64_t seed_counter = 0x243F6A8885A308D3ULL;

        for (const BuildConfig& cfg : configs) {
            uint32_t num_buckets = static_cast<uint32_t>(
                (static_cast<uint64_t>(n) * cfg.lambda_den + cfg.lambda_num - 1u) / cfg.lambda_num);
            if (num_buckets < 1u) num_buckets = 1u;

            uint32_t extra = static_cast<uint32_t>((static_cast<uint64_t>(n) * cfg.extra_permille) / 1000u);
            if (extra < cfg.min_extra) extra = cfg.min_extra;
            const uint32_t num_slots = n + extra;

            for (uint32_t attempt = 0u; attempt < cfg.max_seeds; ++attempt) {
                seed_counter = Mix64(seed_counter + 0x9E3779B97F4A7C15ULL);
                const uint64_t cur_seed = seed_counter;

                bucket_head.assign(static_cast<size_t>(num_buckets) + 1u, 0u);
                for (uint32_t i = 0u; i < n; ++i) {
                    const uint64_t hx = Mix64(key_hashes[i] ^ cur_seed);
                    mixed[i]          = hx;
                    const uint32_t b  = BucketOfStatic(hx, num_buckets);
                    ++bucket_head[static_cast<size_t>(b) + 1u];
                }
                for (uint32_t b = 0u; b < num_buckets; ++b) {
                    bucket_head[static_cast<size_t>(b) + 1u] += bucket_head[static_cast<size_t>(b)];
                }

                bucket_keys.resize(count);
                std::vector<uint32_t> cur_pos(bucket_head.begin(), bucket_head.begin() + num_buckets);
                for (uint32_t i = 0u; i < n; ++i) {
                    const uint32_t b                 = BucketOfStatic(mixed[i], num_buckets);
                    bucket_keys[cur_pos[b]++]        = i;
                }

                bucket_order.clear();
                bucket_order.reserve(num_buckets);
                for (uint32_t b = 0u; b < num_buckets; ++b) {
                    if (bucket_head[static_cast<size_t>(b) + 1u] > bucket_head[static_cast<size_t>(b)]) {
                        bucket_order.push_back(b);
                    }
                }
                std::sort(bucket_order.begin(), bucket_order.end(), [&](uint32_t a, uint32_t b) {
                    const uint32_t sa = bucket_head[static_cast<size_t>(a) + 1u] - bucket_head[static_cast<size_t>(a)];
                    const uint32_t sb = bucket_head[static_cast<size_t>(b) + 1u] - bucket_head[static_cast<size_t>(b)];
                    if (sa != sb) return sa > sb;
                    return a < b;
                });

                pilots_.assign(num_buckets, 0u);
                slot_owner.assign(num_slots, -1);
                pending.clear();

                // Recent eviction ring to prevent short cuckoo cycles.
                static constexpr uint32_t kRecentLen = 16u;
                uint32_t recent[kRecentLen];
                for (uint32_t r = 0u; r < kRecentLen; ++r) recent[r] = 0xFFFFFFFFu;
                uint32_t recent_pos = 0u;

                const size_t max_evictions = static_cast<size_t>(num_buckets) * 16u + 2048u;
                size_t       evictions     = 0u;
                bool         seed_ok       = true;

                pending.assign(bucket_order.rbegin(), bucket_order.rend());

                while (!pending.empty()) {
                    const uint32_t b = pending.back();
                    pending.pop_back();

                    const uint32_t kb = bucket_head[b];
                    const uint32_t ke = bucket_head[static_cast<size_t>(b) + 1u];
                    const uint32_t ksz = ke - kb;
                    if (ksz == 0u) continue;

                    trial_slots.resize(ksz);

                    int32_t found_pilot = -1;
                    for (uint32_t p = 0u; p < 256u; ++p) {
                        const uint8_t p8 = static_cast<uint8_t>(p);
                        bool          ok = true;
                        for (uint32_t j = 0u; j < ksz; ++j) {
                            const uint32_t s = SlotOfStatic(mixed[bucket_keys[kb + j]], p8, num_slots);
                            if (slot_owner[s] != -1) {
                                ok = false;
                                break;
                            }
                            for (uint32_t prev = 0u; prev < j; ++prev) {
                                if (trial_slots[prev] == s) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (!ok) break;
                            trial_slots[j] = s;
                        }
                        if (ok) {
                            found_pilot = static_cast<int32_t>(p);
                            break;
                        }
                    }

                    if (found_pilot >= 0) {
                        pilots_[b] = static_cast<uint8_t>(found_pilot);
                        for (uint32_t j = 0u; j < ksz; ++j) {
                            slot_owner[trial_slots[j]] = static_cast<int32_t>(b);
                        }
                        continue;
                    }

                    // Cuckoo pilot eviction pass: choose lowest-cost displacement avoiding recent buckets.
                    if (++evictions > max_evictions) {
                        seed_ok = false;
                        break;
                    }

                    uint64_t best_score = ~0ULL;
                    int32_t  best_pilot = -1;
                    const uint32_t p_start = static_cast<uint32_t>((evictions * 37u + b) & 255u);

                    for (uint32_t step = 0u; step < 256u; ++step) {
                        const uint8_t p8 = static_cast<uint8_t>((p_start + step) & 255u);
                        bool self_ok     = true;
                        bool hit_recent  = false;
                        uint64_t score   = 0ULL;

                        for (uint32_t j = 0u; j < ksz; ++j) {
                            const uint32_t s = SlotOfStatic(mixed[bucket_keys[kb + j]], p8, num_slots);
                            for (uint32_t prev = 0u; prev < j; ++prev) {
                                if (trial_slots[prev] == s) {
                                    self_ok = false;
                                    break;
                                }
                            }
                            if (!self_ok) break;
                            trial_slots[j] = s;

                            const int32_t own = slot_owner[s];
                            if (own >= 0) {
                                const uint32_t uown = static_cast<uint32_t>(own);
                                for (uint32_t r = 0u; r < kRecentLen; ++r) {
                                    if (recent[r] == uown) {
                                        hit_recent = true;
                                        break;
                                    }
                                }
                                if (hit_recent) break;
                                const uint64_t osz = static_cast<uint64_t>(
                                    bucket_head[static_cast<size_t>(uown) + 1u] - bucket_head[uown]);
                                score += osz * osz;
                                if (score >= best_score) break;
                            }
                        }

                        if (self_ok && !hit_recent && score < best_score) {
                            best_score = score;
                            best_pilot = static_cast<int32_t>(p8);
                            if (best_score <= 1ULL) break; // Optimal single size-1 eviction.
                        }
                    }

                    if (best_pilot < 0) {
                        seed_ok = false;
                        break;
                    }

                    const uint8_t bp = static_cast<uint8_t>(best_pilot);
                    evict_list.clear();
                    for (uint32_t j = 0u; j < ksz; ++j) {
                        const uint32_t s = SlotOfStatic(mixed[bucket_keys[kb + j]], bp, num_slots);
                        trial_slots[j]   = s;
                        const int32_t own = slot_owner[s];
                        if (own >= 0) {
                            evict_list.push_back(static_cast<uint32_t>(own));
                        }
                    }
                    std::sort(evict_list.begin(), evict_list.end());
                    evict_list.erase(std::unique(evict_list.begin(), evict_list.end()), evict_list.end());

                    for (uint32_t eb : evict_list) {
                        const uint8_t  ep  = pilots_[eb];
                        const uint32_t ekb = bucket_head[eb];
                        const uint32_t eke = bucket_head[static_cast<size_t>(eb) + 1u];
                        for (uint32_t j = ekb; j < eke; ++j) {
                            const uint32_t es = SlotOfStatic(mixed[bucket_keys[j]], ep, num_slots);
                            slot_owner[es]    = -1;
                        }
                        pending.push_back(eb);
                    }

                    pilots_[b] = bp;
                    for (uint32_t j = 0u; j < ksz; ++j) {
                        slot_owner[trial_slots[j]] = static_cast<int32_t>(b);
                    }
                    recent[recent_pos] = b;
                    recent_pos         = (recent_pos + 1u) & (kRecentLen - 1u);
                }

                if (!seed_ok) continue;

                // Remap occupied slots >= n into free holes in [0, n).
                std::vector<uint32_t> free_holes;
                free_holes.reserve(num_slots - n);
                for (uint32_t s = 0u; s < n; ++s) {
                    if (slot_owner[s] == -1) {
                        free_holes.push_back(s);
                    }
                }
                remap_.assign(static_cast<size_t>(num_slots - n), 0u);
                size_t hole_idx = 0u;
                for (uint32_t s = n; s < num_slots; ++s) {
                    if (slot_owner[s] != -1) {
                        remap_[static_cast<size_t>(s - n)] = free_holes[hole_idx++];
                    }
                }

                n_           = n;
                num_buckets_ = num_buckets;
                num_slots_   = num_slots;
                seed_        = cur_seed;
                return true;
            }
        }

        Clear();
        return false;
    }

    bool Build(const std::vector<uint64_t>& key_hashes) {
        return Build(key_hashes.empty() ? nullptr : key_hashes.data(), key_hashes.size());
    }

    // Branchless minimal perfect hash lookup returning unique slot in [0, n).
    [[nodiscard]] inline uint32_t LookupSlot(uint64_t hash) const noexcept {
        if (n_ <= 1u) return 0u;
        const uint64_t hx     = Mix64(hash ^ seed_);
        const uint32_t bucket = BucketOfStatic(hx, num_buckets_);
        const uint8_t  pilot  = pilots_[bucket];
        const uint32_t slot   = SlotOfStatic(hx, pilot, num_slots_);
        const bool     over   = (slot >= n_);
        const uint32_t ridx   = over ? (slot - n_) : 0u;
        const uint32_t rval   = remap_[ridx];
        return over ? rval : slot;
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

    // Cubic bucket skew: f(x) = (1/8) x + (7/16) x^2 + (7/16) x^3 in [0, 1).
    // Produces larger early buckets and small late buckets for high-load cuckoo packing.
    [[nodiscard]] static inline uint32_t BucketOfStatic(uint64_t hx, uint32_t num_buckets) noexcept {
        const uint64_t x2     = MulHi64(hx, hx);
        const uint64_t x3     = MulHi64(x2, hx);
        const uint64_t skewed = (hx >> 3) + ((x2 >> 4) * 7ULL) + ((x3 >> 4) * 7ULL);
        return static_cast<uint32_t>(MulHi64(skewed, static_cast<uint64_t>(num_buckets)));
    }

    [[nodiscard]] static inline uint32_t SlotOfStatic(uint64_t hx, uint8_t pilot, uint32_t num_slots) noexcept {
        const uint64_t hp = static_cast<uint64_t>(pilot) * 0x517CC1B727220A95ULL;
        const uint64_t m  = (hx ^ hp) * 0x9E3779B97F4A7C15ULL;
        return static_cast<uint32_t>(MulHi64(m, static_cast<uint64_t>(num_slots)));
    }

    uint32_t              n_           = 0u;
    uint32_t              num_buckets_ = 0u;
    uint32_t              num_slots_   = 0u;
    uint64_t              seed_        = 0ULL;
    std::vector<uint8_t>  pilots_;
    std::vector<uint32_t> remap_;
};
static_assert(alignof(PtrHashIndex) <= 8u);

} // namespace algo_core

namespace eng::algo {
using ::algo_core::PtrHashIndex;
} // namespace eng::algo
