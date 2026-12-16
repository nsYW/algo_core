#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>
#include <vector>

namespace eng::algo {

[[nodiscard]] inline int32_t FindPtrSse2(const void* const* arr,
                                         int32_t count,
                                         const void* needle) noexcept {
    if (!arr || count <= 0) return -1;
    const uintptr_t target = reinterpret_cast<uintptr_t>(needle);
    const __m128i v_target = _mm_set1_epi64x(static_cast<long long>(target));

    int32_t i = 0;
    const int32_t simd_end = count & ~1;
    for (; i < simd_end; i += 2) {
        const __m128i v_cur = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + i));
        const int mask = _mm_movemask_epi8(_mm_cmpeq_epi32(v_cur, v_target));
        if ((mask & 0x00FF) == 0x00FF) return i;
        if ((mask & 0xFF00) == 0xFF00) return i + 1;
    }
    if (i < count && arr[i] == needle) return i;
    return -1;
}

class PairKeyIndex {
public:
    static constexpr uint32_t kMinCap = 64u;
    static constexpr uint32_t kMaxCap = 131072u;

    struct Slot {
        uint64_t k0  = 0u;
        uint64_t k1  = 0u;
        int32_t  val = -1;
        uint32_t gen = 0u;
    };

    bool Reset(uint32_t expected_entries) noexcept {
        uint32_t need = kMinCap;
        const uint64_t target = static_cast<uint64_t>(expected_entries) * 2ull + 8ull;
        while (need < kMaxCap && static_cast<uint64_t>(need) < target) {
            need <<= 1;
        }
        if (static_cast<uint64_t>(need) < target) {
            return false;
        }
        if (slots_.size() < need) {
            try {
                slots_.assign(need, Slot{});
            } catch (...) {
                slots_.clear();
                mask_ = 0u;
                gen_  = 0u;
                return false;
            }
            mask_ = need - 1u;
            gen_  = 1u;
            return true;
        }
        mask_ = static_cast<uint32_t>(slots_.size()) - 1u;
        ++gen_;
        if (gen_ == 0u) {
            for (auto& s : slots_) s.gen = 0u;
            gen_ = 1u;
        }
        return true;
    }

    // Inserts (k0, k1) -> val only if not already present (preserves first-match index semantics).
    // Returns false if uninitialized or completely full.
    bool InsertFirst(uint64_t k0, uint64_t k1, int32_t val) noexcept {
        if (slots_.empty() || gen_ == 0u) return false;
        uint32_t idx = Hash(k0, k1) & mask_;
        for (uint32_t p = 0u; p <= mask_; ++p) {
            Slot& s = slots_[idx];
            if (s.gen != gen_) {
                s.k0  = k0;
                s.k1  = k1;
                s.val = val;
                s.gen = gen_;
                return true;
            }
            if (s.k0 == k0 && s.k1 == k1) {
                return true;
            }
            idx = (idx + 1u) & mask_;
        }
        return false;
    }

    [[nodiscard]] int32_t Find(uint64_t k0, uint64_t k1) const noexcept {
        if (slots_.empty() || gen_ == 0u) return -1;
        uint32_t idx = Hash(k0, k1) & mask_;
        for (uint32_t p = 0u; p <= mask_; ++p) {
            const Slot& s = slots_[idx];
            if (s.gen != gen_) return -1;
            if (s.k0 == k0 && s.k1 == k1) return s.val;
            idx = (idx + 1u) & mask_;
        }
        return -1;
    }

private:
    static uint32_t Hash(uint64_t k0, uint64_t k1) noexcept {
        uint64_t h = k0 * 0x9E3779B97F4A7C15ull ^ (k1 * 0xBF58476D1CE4E5B9ull);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 27;
        return static_cast<uint32_t>(h ^ (h >> 32));
    }

    std::vector<Slot> slots_;
    uint32_t          mask_ = 0u;
    uint32_t          gen_  = 0u;
};

namespace detail {

[[nodiscard]] inline uint32_t HashPair16(uint64_t k0, uint64_t k1) noexcept {
    uint64_t h = k0 * 0x9E3779B97F4A7C15ull ^ (k1 * 0xBF58476D1CE4E5B9ull);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    return static_cast<uint32_t>(h ^ (h >> 32));
}

template <uint32_t kCap>
[[nodiscard]]
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline bool HasCommonPair16StackHash(const uint8_t* small_arr,
                                                   int32_t small_n,
                                                   const uint8_t* large_arr,
                                                   int32_t large_n) noexcept {
    static_assert((kCap & (kCap - 1u)) == 0u && kCap >= 64u);
    constexpr uint32_t kMask = kCap - 1u;
    uint64_t keys[kCap][2];
    uint64_t occ[kCap / 64u]{};

    for (int32_t i = 0; i < small_n; ++i) {
        uint64_t k0 = 0u, k1 = 0u;
        std::memcpy(&k0, small_arr + static_cast<size_t>(i) * 16u, 8u);
        std::memcpy(&k1, small_arr + static_cast<size_t>(i) * 16u + 8u, 8u);
        uint32_t idx = HashPair16(k0, k1) & kMask;
        for (uint32_t p = 0u; p < kCap; ++p) {
            const uint64_t bit = 1ULL << (idx & 63u);
            if ((occ[idx >> 6] & bit) == 0ULL) {
                occ[idx >> 6] |= bit;
                keys[idx][0] = k0;
                keys[idx][1] = k1;
                break;
            }
            if (keys[idx][0] == k0 && keys[idx][1] == k1) {
                break;
            }
            idx = (idx + 1u) & kMask;
        }
    }

    for (int32_t j = 0; j < large_n; ++j) {
        uint64_t k0 = 0u, k1 = 0u;
        std::memcpy(&k0, large_arr + static_cast<size_t>(j) * 16u, 8u);
        std::memcpy(&k1, large_arr + static_cast<size_t>(j) * 16u + 8u, 8u);
        uint32_t idx = HashPair16(k0, k1) & kMask;
        for (uint32_t p = 0u; p < kCap; ++p) {
            const uint64_t bit = 1ULL << (idx & 63u);
            if ((occ[idx >> 6] & bit) == 0ULL) {
                break;
            }
            if (keys[idx][0] == k0 && keys[idx][1] == k1) {
                return true;
            }
            idx = (idx + 1u) & kMask;
        }
    }
    return false;
}

} // namespace detail

[[nodiscard]] inline bool HasCommonPair16Sse2(const void* a_pairs,
                                              int32_t na,
                                              const void* b_pairs,
                                              int32_t nb) noexcept {
    if (!a_pairs || !b_pairs || na <= 0 || nb <= 0) return false;

    const auto* a = static_cast<const uint8_t*>(a_pairs);
    const auto* b = static_cast<const uint8_t*>(b_pairs);

    if (na >= 16 && nb >= 16) {
        const uint8_t* small_arr = (na <= nb) ? a : b;
        const int32_t  small_n   = (na <= nb) ? na : nb;
        const uint8_t* large_arr = (na <= nb) ? b : a;
        const int32_t  large_n   = (na <= nb) ? nb : na;
        if (small_n <= 64) {
            return detail::HasCommonPair16StackHash<128u>(small_arr, small_n, large_arr, large_n);
        }
        if (small_n <= 256) {
            return detail::HasCommonPair16StackHash<512u>(small_arr, small_n, large_arr, large_n);
        }
        PairKeyIndex local_idx;
        if (local_idx.Reset(static_cast<uint32_t>(small_n))) {
            bool all_ok = true;
            for (int32_t i = 0; i < small_n; ++i) {
                uint64_t k0 = 0u, k1 = 0u;
                std::memcpy(&k0, small_arr + static_cast<size_t>(i) * 16u, 8u);
                std::memcpy(&k1, small_arr + static_cast<size_t>(i) * 16u + 8u, 8u);
                if (!local_idx.InsertFirst(k0, k1, i)) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                for (int32_t j = 0; j < large_n; ++j) {
                    uint64_t k0 = 0u, k1 = 0u;
                    std::memcpy(&k0, large_arr + static_cast<size_t>(j) * 16u, 8u);
                    std::memcpy(&k1, large_arr + static_cast<size_t>(j) * 16u + 8u, 8u);
                    if (local_idx.Find(k0, k1) >= 0) return true;
                }
                return false;
            }
        }
    }

    for (int32_t i = 0; i < na; ++i) {
        const __m128i va = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(a + static_cast<size_t>(i) * 16u));
        for (int32_t j = 0; j < nb; ++j) {
            const __m128i vb = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(b + static_cast<size_t>(j) * 16u));
            if (_mm_movemask_epi8(_mm_cmpeq_epi32(va, vb)) == 0xFFFF) {
                return true;
            }
        }
    }
    return false;
}

// Branchless lower_bound on sorted 12-byte {int32_t primary, uint32_t tag, int32_t payload} records.
template <typename TagMapper>
[[nodiscard]] inline bool ContainsSortedComposite12Branchless(const void* base,
                                                              size_t count,
                                                              int32_t target_primary,
                                                              int32_t target_mapped_tag,
                                                              TagMapper&& map_tag) noexcept {
    if (!base || count == 0u) return false;
    const auto* bytes = static_cast<const uint8_t*>(base);
    size_t lo  = 0u;
    size_t len = count;

    auto is_less = [&](size_t idx) noexcept -> bool {
        int32_t  p = 0;
        uint32_t t = 0u;
        std::memcpy(&p, bytes + idx * 12u, 4u);
        if (p != target_primary) return p < target_primary;
        std::memcpy(&t, bytes + idx * 12u + 4u, 4u);
        return map_tag(t) < target_mapped_tag;
    };

    while (len > 1u) {
        const size_t half = len >> 1;
        lo  = is_less(lo + half) ? (lo + half) : lo;
        len -= half;
    }
    lo += static_cast<size_t>(is_less(lo));
    if (lo >= count) return false;

    int32_t  p = 0;
    uint32_t t = 0u;
    std::memcpy(&p, bytes + lo * 12u, 4u);
    if (p != target_primary) return false;
    std::memcpy(&t, bytes + lo * 12u + 4u, 4u);
    return map_tag(t) == target_mapped_tag;
}

} // namespace eng::algo
