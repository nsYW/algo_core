#pragma once
#include "var_simd_avx2.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace eng::algo {

struct alignas(32) Bitset256 {
    uint64_t w[4]{};

    void Clear() noexcept { w[0] = w[1] = w[2] = w[3] = 0ULL; }

    __forceinline void SetBit(uint32_t bit) noexcept {
        if (bit < 256u) w[bit >> 6] |= (1ULL << (bit & 63u));
    }

    __forceinline bool TestBit(uint32_t bit) const noexcept {
        return (bit < 256u) && ((w[bit >> 6] & (1ULL << (bit & 63u))) != 0ULL);
    }

    __forceinline void BloomInsert(uint64_t h) noexcept {
        SetBit(static_cast<uint32_t>(h & 255ULL));
        SetBit(static_cast<uint32_t>((h >> 8) & 255ULL));
    }

    __forceinline bool BloomMayContain(uint64_t h) const noexcept {
        return TestBit(static_cast<uint32_t>(h & 255ULL)) &&
               TestBit(static_cast<uint32_t>((h >> 8) & 255ULL));
    }

    __forceinline bool HasAllScalar(const Bitset256& req) const noexcept {
        uint64_t missing =
            (req.w[0] & ~w[0]) |
            (req.w[1] & ~w[1]) |
            (req.w[2] & ~w[2]) |
            (req.w[3] & ~w[3]);
        return missing == 0ULL;
    }
};

struct ScalarBitsetMatcher {
    __forceinline bool operator()(const Bitset256& state, const Bitset256& req) const noexcept {
        return state.HasAllScalar(req);
    }
};

using BitsetMatchFn = bool(*)(const uint64_t state4[4], const uint64_t req4[4]);

struct FnPtrBitsetMatcher {
    BitsetMatchFn fn = nullptr;
    __forceinline bool operator()(const Bitset256& state, const Bitset256& req) const noexcept {
        return fn ? fn(state.w, req.w) : state.HasAllScalar(req);
    }
};

struct KSwiEntry {
    Bitset256 req{};
    uint32_t  item_id = 0;
};

class KSwiIndex {
public:
    void Clear() { entries_.clear(); }
    void Reserve(size_t n) { entries_.reserve(n); }
    void Add(uint32_t item_id, const Bitset256& req) { entries_.push_back({req, item_id}); }
    size_t Size() const noexcept { return entries_.size(); }

    template <typename MatchPolicy, typename EmitFn>
    uint32_t QueryWith(const Bitset256& state, MatchPolicy&& matcher, EmitFn&& on_match) const {
        uint32_t matched = 0;
        for (const auto& e : entries_) {
            if (matcher(state, e.req)) {
                ++matched;
                on_match(e.item_id);
            }
        }
        return matched;
    }

    template <typename EmitFn>
    uint32_t Query(const Bitset256& state, BitsetMatchFn matcher, EmitFn&& on_match) const {
        if (!matcher) {
            return QueryWith(state, ScalarBitsetMatcher{}, static_cast<EmitFn&&>(on_match));
        }
        return QueryWith(state, FnPtrBitsetMatcher{matcher}, static_cast<EmitFn&&>(on_match));
    }

private:
    std::vector<KSwiEntry> entries_;
};

static_assert(sizeof(Bitset256) == 32u, "Bitset256 must be tightly packed 32 bytes for SoA layout");

// Zero-padding SoA index: stores tightly packed 32-byte req bitsets and 4-byte item IDs
// in parallel arrays and dispatches whole-batch AVX2/scalar queries with 1 vzerooupper.
class KSwiBitsetIndexSoA {
public:
    void Clear() noexcept {
        reqs_.clear();
        item_ids_.clear();
    }
    void Reserve(size_t n) {
        reqs_.reserve(n);
        item_ids_.reserve(n);
    }
    void Add(uint32_t item_id, const Bitset256& req) {
        reqs_.push_back(req);
        item_ids_.push_back(item_id);
    }
    size_t Size() const noexcept { return reqs_.size(); }
    const Bitset256* ReqsData() const noexcept { return reqs_.data(); }
    const uint32_t*  ItemIdsData() const noexcept { return item_ids_.data(); }

    uint32_t QueryBatch(const Bitset256& state, uint32_t* out_matched_ids) const noexcept {
        if (reqs_.empty()) return 0u;
        const uint64_t* packed = reinterpret_cast<const uint64_t*>(reqs_.data());
        if (::algo::bitset_simd::HasVarSimdAvx2()) {
            return ::algo::bitset_simd::QueryBitset256SoaBatchAvx2(
                state.w, packed, item_ids_.data(), reqs_.size(), out_matched_ids);
        }
        return ::algo::bitset_simd::QueryBitset256SoaBatchScalar(
            state.w, packed, item_ids_.data(), reqs_.size(), out_matched_ids);
    }

    template <typename EmitFn>
    uint32_t Query(const Bitset256& state, EmitFn&& on_match) const {
        if (reqs_.empty()) return 0u;
        const bool use_avx2 = ::algo::bitset_simd::HasVarSimdAvx2();
        constexpr size_t kChunk = 256u;
        uint32_t buf[kChunk];
        uint32_t total = 0u;
        const size_t n = reqs_.size();
        for (size_t off = 0u; off < n; off += kChunk) {
            const size_t len = (n - off < kChunk) ? (n - off) : kChunk;
            const uint64_t* packed = reinterpret_cast<const uint64_t*>(reqs_.data() + off);
            const uint32_t cnt = use_avx2
                ? ::algo::bitset_simd::QueryBitset256SoaBatchAvx2(state.w, packed, item_ids_.data() + off, len, buf)
                : ::algo::bitset_simd::QueryBitset256SoaBatchScalar(state.w, packed, item_ids_.data() + off, len, buf);
            for (uint32_t k = 0u; k < cnt; ++k) {
                on_match(buf[k]);
            }
            total += cnt;
        }
        return total;
    }

private:
    std::vector<Bitset256> reqs_;
    std::vector<uint32_t>  item_ids_;
};

}
