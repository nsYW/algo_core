#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>
#include <limits>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace eng::algo {

namespace jzmc_detail {

inline uint32_t Ctz64(uint64_t x) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t n = 0u;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

constexpr uint32_t Popcount64Swar(uint64_t x) noexcept {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0FULL * 0x0100000001ULL;
    return static_cast<uint32_t>((x * 0x0101010101010101ULL) >> 56);
}

inline uint8_t AddCarry64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long long res = 0ULL;
    const unsigned char c  = _addcarry_u64(0, a, b, &res);
    out = static_cast<uint64_t>(res);
    return static_cast<uint8_t>(c);
#else
    out = a + b;
    return (out < a) ? 1u : 0u;
#endif
}

inline uint8_t SubBorrow64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long long res = 0ULL;
    const unsigned char br = _subborrow_u64(0, a, b, &res);
    out = static_cast<uint64_t>(res);
    return static_cast<uint8_t>(br);
#else
    out = a - b;
    return (a < b) ? 1u : 0u;
#endif
}

} // namespace jzmc_detail

struct alignas(8) JzmcMask512 {
    static constexpr uint32_t kBits  = 512u;
    static constexpr uint32_t kWords = 8u;

    uint64_t mask[8]{};

    void Clear() noexcept {
        for (uint32_t w = 0u; w < kWords; ++w) {
            mask[w] = 0ULL;
        }
    }

    void Set(uint32_t bit) noexcept {
        if (bit < kBits) {
            mask[bit >> 6] |= (1ULL << (bit & 63u));
        }
    }

    void ClearBit(uint32_t bit) noexcept {
        if (bit < kBits) {
            mask[bit >> 6] &= ~(1ULL << (bit & 63u));
        }
    }

    [[nodiscard]] bool Test(uint32_t bit) const noexcept {
        if (bit >= kBits) return false;
        return ((mask[bit >> 6] >> (bit & 63u)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] bool Any() const noexcept {
        const __m128i z  = _mm_setzero_si128();
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask + 0));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask + 2));
        const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask + 4));
        const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask + 6));
        const __m128i u  = _mm_or_si128(_mm_or_si128(a0, a1), _mm_or_si128(a2, a3));
        return _mm_movemask_epi8(_mm_cmpeq_epi8(u, z)) != 0xFFFF;
    }

    [[nodiscard]] bool Intersects(const JzmcMask512& other) const noexcept {
        const __m128i z  = _mm_setzero_si128();
        const __m128i p0 = _mm_and_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask + 0)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(other.mask + 0)));
        const __m128i p1 = _mm_and_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask + 2)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(other.mask + 2)));
        const __m128i p2 = _mm_and_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask + 4)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(other.mask + 4)));
        const __m128i p3 = _mm_and_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask + 6)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(other.mask + 6)));
        const __m128i u = _mm_or_si128(_mm_or_si128(p0, p1), _mm_or_si128(p2, p3));
        return _mm_movemask_epi8(_mm_cmpeq_epi8(u, z)) != 0xFFFF;
    }

    [[nodiscard]] uint32_t Popcount() const noexcept {
        uint32_t total = 0u;
        for (uint32_t w = 0u; w < kWords; ++w) {
            total += jzmc_detail::Popcount64Swar(mask[w]);
        }
        return total;
    }

    template <typename Fn>
    void ForEachSetBit(Fn&& fn) const {
        for (uint32_t w = 0u; w < kWords; ++w) {
            uint64_t bits = mask[w];
            while (bits != 0ULL) {
                const uint32_t b = jzmc_detail::Ctz64(bits);
                bits &= (bits - 1ULL);
                fn((w << 6) | b);
            }
        }
    }
};
static_assert(sizeof(JzmcMask512) == 64u && alignof(JzmcMask512) == 8u,
              "JzmcMask512 must be 64 bytes with 8-byte alignment");

static constexpr uint32_t kJzmcChanNonLinearOrdered = 1u << 0;

struct alignas(8) JzmcChanMetaI32 {
    int32_t  lo    = (std::numeric_limits<int32_t>::min)();
    int32_t  hi    = (std::numeric_limits<int32_t>::max)();
    uint32_t flags = 0u;
    uint32_t pad   = 0u;
};
static_assert(sizeof(JzmcChanMetaI32) == 16u && alignof(JzmcChanMetaI32) == 8u,
              "JzmcChanMetaI32 must be 16 bytes");

struct alignas(8) JzmcChanMetaI64 {
    int64_t  lo    = (std::numeric_limits<int64_t>::min)();
    int64_t  hi    = (std::numeric_limits<int64_t>::max)();
    uint32_t flags = 0u;
    uint32_t pad   = 0u;
};
static_assert(sizeof(JzmcChanMetaI64) == 24u && alignof(JzmcChanMetaI64) == 8u,
              "JzmcChanMetaI64 must be 24 bytes");

// Saturation-immunity invariant: (P[lane] | N[lane]) <= 0x7FFFFFFFULL implies
// all permutation partial sums stay in [-(2^31-1), 2^31-1] and int32(P - N) is exact.
struct alignas(8) JzmcSlab8I32 {
    static constexpr uint32_t kLanes     = 8u;
    static constexpr uint64_t kSafeLimit = 0x7FFFFFFFULL;

    uint64_t P[8]{};    // +0   (64 B): exact sum of positive terms
    uint64_t N[8]{};    // +64  (64 B): exact sum of magnitudes of negative terms
    int32_t  out[8]{};  // +128 (32 B): last published clamped int32_t output
    uint32_t meta[8]{}; // +160 (32 B): per-channel epoch/flags

    void Clear() noexcept {
        std::memset(this, 0, sizeof(*this));
    }

    // Apply (+v if is_add, -v if !is_add) to lane in [0..7].
    // Returns true if the lane satisfies the 2-cycle saturation-immunity certificate.
    bool ApplyTerm(uint32_t lane, int32_t v, bool is_add) noexcept {
        if (v == 0 || lane >= kLanes) {
            return (lane < kLanes) ? IsSaturationSafe(lane) : false;
        }
        const int64_t v64 = static_cast<int64_t>(v);
        if (v64 > 0) {
            const uint64_t mag = static_cast<uint64_t>(v64);
            P[lane] = is_add ? (P[lane] + mag) : (P[lane] - mag);
        } else {
            const uint64_t mag = static_cast<uint64_t>(-v64); // INT32_MIN safe
            N[lane] = is_add ? (N[lane] + mag) : (N[lane] - mag);
        }
        return IsSaturationSafe(lane);
    }

    [[nodiscard]] bool IsSaturationSafe(uint32_t lane) const noexcept {
        return ((P[lane] | N[lane]) <= kSafeLimit);
    }

    // Exact signed sum; precondition: IsSaturationSafe(lane) == true.
    [[nodiscard]] int32_t ExactSum(uint32_t lane) const noexcept {
        return static_cast<int32_t>(
            static_cast<int64_t>(P[lane]) - static_cast<int64_t>(N[lane]));
    }

    [[nodiscard]] int32_t ClampedSum(uint32_t lane, int32_t lo, int32_t hi) const noexcept {
        const int32_t raw = ExactSum(lane);
        return (raw < lo) ? lo : ((raw > hi) ? hi : raw);
    }
};
static_assert(sizeof(JzmcSlab8I32) == 192u && alignof(JzmcSlab8I32) == 8u,
              "JzmcSlab8I32 must be 192 bytes with 8-byte alignment");

// Saturation-immunity invariant: ovf_cnt == 0 (via _addcarry_u64/_subborrow_u64) and
// ((P | N) >> 63) == 0 imply all permutation partial sums stay in [-(2^63-1), 2^63-1].
struct alignas(8) JzmcSlab4I64 {
    static constexpr uint32_t kLanes = 4u;

    uint64_t P[4]{};       // +0   (32 B): low 64 bits of positive term sum
    uint64_t N[4]{};       // +32  (32 B): low 64 bits of negative magnitude sum
    int64_t  out[4]{};     // +64  (32 B): last published clamped int64_t output
    uint32_t meta[4]{};    // +96  (16 B): per-channel epoch/flags
    uint32_t ovf_cnt[4]{}; // +112 (16 B): _addcarry_u64/_subborrow_u64 carry count

    void Clear() noexcept {
        std::memset(this, 0, sizeof(*this));
    }

    // Returns true if the lane satisfies saturation immunity.
    bool ApplyTerm(uint32_t lane, int64_t v, bool is_add) noexcept {
        if (v == 0 || lane >= kLanes) {
            return (lane < kLanes) ? IsSaturationSafe(lane) : false;
        }
        if (v > 0) {
            const uint64_t mag = static_cast<uint64_t>(v);
            uint64_t res = 0ULL;
            if (is_add) {
                ovf_cnt[lane] += jzmc_detail::AddCarry64(P[lane], mag, res);
            } else {
                ovf_cnt[lane] -= jzmc_detail::SubBorrow64(P[lane], mag, res);
            }
            P[lane] = res;
        } else {
            // Avoid UB on INT64_MIN negation via unsigned two's complement
            const uint64_t mag = 0ULL - static_cast<uint64_t>(v);
            uint64_t res = 0ULL;
            if (is_add) {
                ovf_cnt[lane] += jzmc_detail::AddCarry64(N[lane], mag, res);
            } else {
                ovf_cnt[lane] -= jzmc_detail::SubBorrow64(N[lane], mag, res);
            }
            N[lane] = res;
        }
        return IsSaturationSafe(lane);
    }

    [[nodiscard]] bool IsSaturationSafe(uint32_t lane) const noexcept {
        return (ovf_cnt[lane] == 0u) && (((P[lane] | N[lane]) >> 63) == 0ULL);
    }

    // Exact signed sum; precondition: IsSaturationSafe(lane) == true.
    [[nodiscard]] int64_t ExactSum(uint32_t lane) const noexcept {
        return static_cast<int64_t>(P[lane]) - static_cast<int64_t>(N[lane]);
    }

    [[nodiscard]] int64_t ClampedSum(uint32_t lane, int64_t lo, int64_t hi) const noexcept {
        const int64_t raw = ExactSum(lane);
        return (raw < lo) ? lo : ((raw > hi) ? hi : raw);
    }
};
static_assert(sizeof(JzmcSlab4I64) == 128u && alignof(JzmcSlab4I64) == 8u,
              "JzmcSlab4I64 must be 128 bytes with 8-byte alignment");

static constexpr uint32_t kJzmcInvalidIdx   = 0xFFFFFFFFu;
static constexpr uint16_t kJzmcFlagScale1e5 = 1u << 0;
static constexpr uint16_t kJzmcFlagDynTail  = 1u << 1;

struct alignas(8) JzmcNodeHeaderV2 {
    JzmcMask512 dirty_mask{};                     // Line 0 (64 B): dirty channels [0..511]
    JzmcMask512 changed_mask{};                   // Line 1 (64 B): post-clamp changed channels
    JzmcMask512 sat_fallback_mask{};              // Line 2 (64 B): channels requiring ordered replay
    // Line 3 (64 B): control metadata + dynamic tail versioning
    uint64_t    slab_present_mask = 0ULL;         // +0  (8 B): presence mask (64 slabs for i32)
    uint32_t    slab_lut_idx      = 0u;           // +8  (4 B): slab index table offset
    uint32_t    entity_id         = 0u;           // +12 (4 B)
    uint32_t    parent_node_id    = kJzmcInvalidIdx; // +16 (4 B)
    uint32_t    dirty_next        = kJzmcInvalidIdx; // +20 (4 B): intrusive dirty wave list
    uint32_t    first_edge_idx    = 0u;           // +24 (4 B): CSR outgoing edge start
    uint32_t    scaled_src_offset = 0u;           // +28 (4 B): scaled source state offset
    uint16_t    edge_count        = 0u;           // +32 (2 B)
    uint16_t    topo_wave         = 0u;           // +34 (2 B)
    uint16_t    scaled_src_count  = 0u;           // +36 (2 B)
    uint16_t    flags             = 0u;           // +38 (2 B): kJzmcFlagScale1e5 | kJzmcFlagDynTail
    uint32_t    dyn_tail_head     = kJzmcInvalidIdx; // +40 (4 B): dynamic tail (>511) head
    uint32_t    dyn_changed_ver   = 0u;           // +44 (4 B): O(1) dynamic tail early-cutoff ver
    uint32_t    node_epoch        = 0u;           // +48 (4 B): outer memoization epoch link
    uint16_t    dyn_tail_count    = 0u;           // +52 (2 B): active dynamic tail channels
    uint16_t    dyn_dirty_count   = 0u;           // +54 (2 B): dirty dynamic tail channels
    uint8_t     pad[8]{};                         // +56..63
};
static_assert(sizeof(JzmcNodeHeaderV2) == 256u && alignof(JzmcNodeHeaderV2) == 8u,
              "JzmcNodeHeaderV2 must be 256 bytes with 8-byte alignment");

inline void JzmcApplyTermI32(JzmcNodeHeaderV2& hdr, JzmcSlab8I32& slab,
                             uint32_t channel, int32_t v, bool is_add) noexcept {
    if (v == 0 || channel >= JzmcMask512::kBits) return;
    const bool safe = slab.ApplyTerm(channel & 7u, v, is_add);
    hdr.dirty_mask.Set(channel);
    if (!safe) {
        hdr.sat_fallback_mask.Set(channel);
    }
}

inline void JzmcApplyTermI64(JzmcNodeHeaderV2& hdr, JzmcSlab4I64& slab,
                             uint32_t channel, int64_t v, bool is_add) noexcept {
    if (v == 0 || channel >= JzmcMask512::kBits) return;
    const bool safe = slab.ApplyTerm(channel & 3u, v, is_add);
    hdr.dirty_mask.Set(channel);
    if (!safe) {
        hdr.sat_fallback_mask.Set(channel);
    }
}

// Commit dirty 1e3 int32_t channels, populating hdr.changed_mask with only
// channels whose post-clamp value actually changed (early cutoff on clamping).
// OrderedReplayFn signature: int32_t(uint32_t entity_id, uint32_t channel)
template <typename OrderedReplayFn>
inline bool JzmcCommitNodeI32(JzmcNodeHeaderV2& hdr,
                              const uint32_t* slab_lut,
                              JzmcSlab8I32* slab_pool,
                              const JzmcChanMetaI32* chan_meta,
                              OrderedReplayFn&& ordered_replay_fn) noexcept {
    uint64_t any_changed = 0ULL;
    for (uint32_t w = 0u; w < JzmcMask512::kWords; ++w) {
        uint64_t dm = hdr.dirty_mask.mask[w];
        hdr.dirty_mask.mask[w] = 0ULL;
        uint64_t cm = 0ULL;
        const uint64_t fb = hdr.sat_fallback_mask.mask[w];

        while (dm != 0ULL) {
            const uint32_t b = jzmc_detail::Ctz64(dm);
            dm &= (dm - 1ULL);
            const uint32_t m = (w << 6) | b;
            JzmcSlab8I32& slab = slab_pool[slab_lut[m >> 3]];
            const uint32_t lane = m & 7u;
            const JzmcChanMetaI32& meta = chan_meta[m];

            int32_t next_out = 0;
            const bool force_ordered =
                ((fb & (1ULL << b)) != 0ULL) || ((meta.flags & kJzmcChanNonLinearOrdered) != 0u);
            if (force_ordered) {
                next_out = ordered_replay_fn(hdr.entity_id, m);
                // Self-heal once accumulators return inside safe certificate domain
                if ((meta.flags & kJzmcChanNonLinearOrdered) == 0u && slab.IsSaturationSafe(lane)) {
                    hdr.sat_fallback_mask.mask[w] &= ~(1ULL << b);
                }
            } else {
                next_out = slab.ClampedSum(lane, meta.lo, meta.hi);
            }

            if (next_out != slab.out[lane]) {
                slab.out[lane] = next_out;
                cm |= (1ULL << b);
            }
        }
        hdr.changed_mask.mask[w] = cm;
        any_changed |= cm;
    }
    return any_changed != 0ULL;
}

// Commit dirty 1e5 int64_t channels with saturation fallback & self-healing.
// OrderedReplayFn signature: int64_t(uint32_t entity_id, uint32_t channel)
template <typename OrderedReplayFn>
inline bool JzmcCommitNodeI64(JzmcNodeHeaderV2& hdr,
                              const uint32_t* slab_lut,
                              JzmcSlab4I64* slab_pool,
                              const JzmcChanMetaI64* chan_meta,
                              OrderedReplayFn&& ordered_replay_fn) noexcept {
    uint64_t any_changed = 0ULL;
    for (uint32_t w = 0u; w < JzmcMask512::kWords; ++w) {
        uint64_t dm = hdr.dirty_mask.mask[w];
        hdr.dirty_mask.mask[w] = 0ULL;
        uint64_t cm = 0ULL;
        const uint64_t fb = hdr.sat_fallback_mask.mask[w];

        while (dm != 0ULL) {
            const uint32_t b = jzmc_detail::Ctz64(dm);
            dm &= (dm - 1ULL);
            const uint32_t m = (w << 6) | b;
            JzmcSlab4I64& slab = slab_pool[slab_lut[m >> 2]];
            const uint32_t lane = m & 3u;
            const JzmcChanMetaI64& meta = chan_meta[m];

            int64_t next_out = 0;
            const bool force_ordered =
                ((fb & (1ULL << b)) != 0ULL) || ((meta.flags & kJzmcChanNonLinearOrdered) != 0u);
            if (force_ordered) {
                next_out = ordered_replay_fn(hdr.entity_id, m);
                if ((meta.flags & kJzmcChanNonLinearOrdered) == 0u && slab.IsSaturationSafe(lane)) {
                    hdr.sat_fallback_mask.mask[w] &= ~(1ULL << b);
                }
            } else {
                next_out = slab.ClampedSum(lane, meta.lo, meta.hi);
            }

            if (next_out != slab.out[lane]) {
                slab.out[lane] = next_out;
                cm |= (1ULL << b);
            }
        }
        hdr.changed_mask.mask[w] = cm;
        any_changed |= cm;
    }
    return any_changed != 0ULL;
}

// Cancels matching (+v / -v) deltas before application to prevent transient spike saturation.
template <typename ValT>
struct alignas(8) JzmcDeltaTerm {
    uint32_t channel = 0u;
    uint8_t  is_add  = 1u;
    uint8_t  pad[3]{};
    ValT     value   = 0;
};

template <typename ValT>
inline size_t JzmcCancelBatchInPlace(std::vector<JzmcDeltaTerm<ValT>>& terms) {
    if (terms.size() < 2u) return terms.size();
    std::sort(terms.begin(), terms.end(),
              [](const JzmcDeltaTerm<ValT>& a, const JzmcDeltaTerm<ValT>& b) noexcept {
                  if (a.channel != b.channel) return a.channel < b.channel;
                  if (a.value != b.value) return a.value < b.value;
                  return a.is_add > b.is_add; // adds before removes for identical (channel, value)
              });
    size_t out = 0u;
    size_t i   = 0u;
    const size_t n = terms.size();
    while (i < n) {
        if (terms[i].value == 0) {
            ++i;
            continue;
        }
        const uint32_t ch = terms[i].channel;
        const ValT val    = terms[i].value;
        size_t add_cnt = 0u;
        size_t rem_cnt = 0u;
        while (i < n && terms[i].channel == ch && terms[i].value == val) {
            if (terms[i].is_add) ++add_cnt;
            else                 ++rem_cnt;
            ++i;
        }
        const size_t cancel = (add_cnt < rem_cnt) ? add_cnt : rem_cnt;
        add_cnt -= cancel;
        rem_cnt -= cancel;
        for (size_t k = 0u; k < add_cnt; ++k) {
            terms[out++] = JzmcDeltaTerm<ValT>{ch, 1u, {}, val};
        }
        for (size_t k = 0u; k < rem_cnt; ++k) {
            terms[out++] = JzmcDeltaTerm<ValT>{ch, 0u, {}, val};
        }
    }
    terms.resize(out);
    return out;
}

// 32 B L0 guarded inline cache: len <= 12 compares inline_12 directly;
// len > 12 hits ONLY when both caller and slot assert immutable RO-arena residency.
struct alignas(8) VarIcSlot {
    static constexpr uint32_t kFlagRoArena  = 0x80000000u;
    static constexpr uint32_t kLenMask      = 0x7FFFFFFFu;
    static constexpr uint32_t kInlineMaxLen = 12u;

    const char* cached_ptr       = nullptr; // +0  (8 B): RO-arena string ptr (long strings only)
    uint32_t    len_and_flags    = 0u;      // +8  (4 B): [31]=is_ro_arena, [30:0]=len
    uint32_t    fnv32            = 0u;      // +12 (4 B): cached FNV-1a 32-bit hash
    char        inline_12[12]{};            // +16 (12 B): 12 B inline string / prefix
    uint32_t    intern_and_epoch = 0u;      // +28 (4 B): [31:16]=gen_epoch16, [15:0]=intern_id

    void Clear() noexcept {
        cached_ptr       = nullptr;
        len_and_flags    = 0u;
        fnv32            = 0u;
        std::memset(inline_12, 0, sizeof(inline_12));
        intern_and_epoch = 0u;
    }

    [[nodiscard]] uint32_t Length() const noexcept {
        return len_and_flags & kLenMask;
    }

    [[nodiscard]] bool IsRoArena() const noexcept {
        return (len_and_flags & kFlagRoArena) != 0u;
    }

    [[nodiscard]] uint16_t Epoch16() const noexcept {
        return static_cast<uint16_t>(intern_and_epoch >> 16);
    }

    [[nodiscard]] uint16_t InternId() const noexcept {
        return static_cast<uint16_t>(intern_and_epoch & 0xFFFFu);
    }

    void Store(const char* ptr, uint32_t len, bool is_ro_arena,
               uint32_t hash_fnv32, uint16_t intern_id, uint16_t gen_epoch16) noexcept {
        cached_ptr       = is_ro_arena ? ptr : nullptr;
        len_and_flags    = (len & kLenMask) | (is_ro_arena ? kFlagRoArena : 0u);
        fnv32            = hash_fnv32;
        intern_and_epoch = (static_cast<uint32_t>(gen_epoch16) << 16) | static_cast<uint32_t>(intern_id);

        std::memset(inline_12, 0, sizeof(inline_12));
        const uint32_t copy_len = (len < kInlineMaxLen) ? len : kInlineMaxLen;
        if (copy_len > 0u && ptr != nullptr) {
            std::memcpy(inline_12, ptr, copy_len);
        }
    }

    [[nodiscard]] bool Matches(const char* ptr, uint32_t len, bool is_ro_arena,
                               uint16_t gen_epoch16) const noexcept {
        if (Epoch16() != gen_epoch16 || Length() != len) {
            return false;
        }
        if (len == 0u) {
            return true;
        }
        if (ptr == nullptr) {
            return false;
        }
        if (len <= kInlineMaxLen) {
            char probe[12]{};
            std::memcpy(probe, ptr, len);
            uint64_t a0 = 0ULL, b0 = 0ULL;
            uint32_t a1 = 0u,   b1 = 0u;
            std::memcpy(&a0, inline_12, 8u);
            std::memcpy(&b0, probe, 8u);
            std::memcpy(&a1, inline_12 + 8u, 4u);
            std::memcpy(&b1, probe + 8u, 4u);
            return (a0 == b0) && (a1 == b1);
        }
        // len > 12: strictly require verified immutable RO-arena residency
        if (!is_ro_arena || !IsRoArena() || cached_ptr != ptr) {
            return false;
        }
        return std::memcmp(inline_12, ptr, kInlineMaxLen) == 0;
    }
};
static_assert(sizeof(VarIcSlot) == 32u && alignof(VarIcSlot) == 8u,
              "VarIcSlot must be 32 bytes with 8-byte alignment");

// 8 KB L0 256-slot guarded inline cache (stack/TLS-safe alignas(8))
struct alignas(8) VarIcCache256 {
    static constexpr uint32_t kNumSlots = 256u;
    static constexpr uint32_t kSlotMask = kNumSlots - 1u;

    VarIcSlot slots[kNumSlots]{};
    uint16_t  cur_epoch16 = 1u;
    uint16_t  pad[3]{};

    static uint32_t Fnv1a32(const char* ptr, uint32_t len) noexcept {
        uint32_t h = 0x811C9DC5u;
        for (uint32_t i = 0u; i < len; ++i) {
            h ^= static_cast<uint8_t>(ptr[i]);
            h *= 0x01000193u;
        }
        return h;
    }

    static uint32_t SlotIndex(const char* ptr, uint32_t len) noexcept {
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        return static_cast<uint32_t>(((p >> 3) ^ (p >> 11) ^ static_cast<uintptr_t>(len)) & kSlotMask);
    }

    void InvalidateAll() noexcept {
        ++cur_epoch16;
        if (cur_epoch16 == 0u) {
            for (uint32_t i = 0u; i < kNumSlots; ++i) {
                slots[i].Clear();
            }
            cur_epoch16 = 1u;
        }
    }

    [[nodiscard]] const VarIcSlot* Lookup(const char* ptr, uint32_t len, bool is_ro_arena) const noexcept {
        const VarIcSlot& s = slots[SlotIndex(ptr, len)];
        return s.Matches(ptr, len, is_ro_arena, cur_epoch16) ? &s : nullptr;
    }

    void Insert(const char* ptr, uint32_t len, bool is_ro_arena,
                uint32_t hash_fnv32, uint16_t intern_id) noexcept {
        slots[SlotIndex(ptr, len)].Store(ptr, len, is_ro_arena, hash_fnv32, intern_id, cur_epoch16);
    }
};

} // namespace eng::algo
