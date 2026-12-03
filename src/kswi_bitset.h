#pragma once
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

}
