#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace eng::algo {

namespace radix_heap_detail {

inline uint32_t BitWidth32(uint32_t x) noexcept {
    if (x == 0u) return 0u;
#if defined(_MSC_VER)
    unsigned long msb = 0;
    _BitScanReverse(&msb, static_cast<unsigned long>(x));
    return static_cast<uint32_t>(msb) + 1u;
#elif defined(__GNUC__) || defined(__clang__)
    return 32u - static_cast<uint32_t>(__builtin_clz(x));
#else
    uint32_t w = 0u;
    while (x != 0u) {
        x >>= 1;
        ++w;
    }
    return w;
#endif
}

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

} // namespace radix_heap_detail

// Monotone 33-bucket priority queue; precondition: pushed keys satisfy key >= LastPopped().
template <typename ValT>
class alignas(8) RadixHeap32 {
public:
    struct Entry {
        uint32_t key{};
        ValT     val{};
    };

    static constexpr uint32_t kNumBuckets = 33u;

    RadixHeap32() = default;

    void Clear() noexcept {
        last_popped_   = 0u;
        size_          = 0u;
        nonempty_mask_ = 0ULL;
        for (auto& b : buckets_) {
            b.clear();
        }
    }

    void ReservePerBucket(size_t cap) {
        for (auto& b : buckets_) {
            b.reserve(cap);
        }
    }

    [[nodiscard]] bool Empty() const noexcept { return size_ == 0u; }
    [[nodiscard]] size_t Size() const noexcept { return size_; }
    [[nodiscard]] uint32_t LastPopped() const noexcept { return last_popped_; }

    void Push(uint32_t key, ValT val) {
        const uint32_t b = BucketIndex(key, last_popped_);
        buckets_[b].push_back(Entry{key, std::move(val)});
        nonempty_mask_ |= (1ULL << b);
        ++size_;
    }

    Entry Pop() {
        if (size_ == 0u) return Entry{};

        if (buckets_[0].empty()) {
            const uint32_t b = radix_heap_detail::Ctz64(nonempty_mask_);
            auto& src        = buckets_[b];

            uint32_t new_last = (std::numeric_limits<uint32_t>::max)();
            for (const auto& e : src) {
                if (e.key < new_last) {
                    new_last = e.key;
                }
            }
            last_popped_ = new_last;

            // Rain-Down: every element in bucket b moves strictly to a bucket < b
            for (auto& e : src) {
                const uint32_t dst = BucketIndex(e.key, last_popped_);
                buckets_[dst].push_back(std::move(e));
                nonempty_mask_ |= (1ULL << dst);
            }
            src.clear();
            nonempty_mask_ &= ~(1ULL << b);
        }

        Entry out = std::move(buckets_[0].back());
        buckets_[0].pop_back();
        --size_;
        if (buckets_[0].empty()) {
            nonempty_mask_ &= ~1ULL;
        }
        return out;
    }

    Entry PopMin() { return Pop(); }

private:
    static uint32_t BucketIndex(uint32_t key, uint32_t last) noexcept {
        return radix_heap_detail::BitWidth32(key ^ last);
    }

    uint32_t                            last_popped_   = 0u;
    size_t                              size_          = 0u;
    uint64_t                            nonempty_mask_ = 0ULL;
    std::array<std::vector<Entry>, 33u> buckets_{};
};

// Zero-copy 16-way tournament loser tree with deterministic ascending stream-ID tie-break.
template <typename KeyT, typename ValT>
class alignas(8) LoserTree16 {
public:
    static constexpr uint32_t kMaxStreams = 16u;

    struct Entry {
        KeyT key{};
        ValT val{};
    };

    struct StreamView {
        const Entry* data  = nullptr;
        size_t       count = 0u;
        size_t       pos   = 0u;
    };

    LoserTree16() noexcept { Reset(); }

    void Reset() noexcept {
        active_mask_     = 0u;
        total_remaining_ = 0u;
        for (uint32_t i = 0u; i < kMaxStreams; ++i) {
            streams_[i]   = StreamView{};
            loser_idx_[i] = 0u;
        }
    }

    void SetStream(uint32_t stream_id, const Entry* data, size_t count) noexcept {
        if (stream_id >= kMaxStreams) return;
        streams_[stream_id] = StreamView{data, count, 0u};
        if (data != nullptr && count > 0u) {
            active_mask_ |= static_cast<uint16_t>(1u << stream_id);
        } else {
            active_mask_ &= static_cast<uint16_t>(~(1u << stream_id));
        }
    }

    void Build() noexcept {
        total_remaining_ = 0u;
        active_mask_     = 0u;
        for (uint32_t s = 0u; s < kMaxStreams; ++s) {
            if (streams_[s].data != nullptr && streams_[s].pos < streams_[s].count) {
                active_mask_ |= static_cast<uint16_t>(1u << s);
                total_remaining_ += (streams_[s].count - streams_[s].pos);
            }
        }

        uint32_t winners[kMaxStreams * 2u]{};
        for (uint32_t s = 0u; s < kMaxStreams; ++s) {
            winners[kMaxStreams + s] = s;
        }
        for (uint32_t p = kMaxStreams - 1u; p >= 1u; --p) {
            const uint32_t lhs = winners[p << 1];
            const uint32_t rhs = winners[(p << 1) | 1u];
            if (IsBetter(lhs, rhs)) {
                winners[p]    = lhs;
                loser_idx_[p] = rhs;
            } else {
                winners[p]    = rhs;
                loser_idx_[p] = lhs;
            }
        }
        loser_idx_[0] = winners[1];
    }

    [[nodiscard]] bool Empty() const noexcept { return active_mask_ == 0u; }
    [[nodiscard]] size_t Remaining() const noexcept { return total_remaining_; }
    [[nodiscard]] uint32_t WinnerStream() const noexcept { return loser_idx_[0]; }

    [[nodiscard]] const Entry& Peek() const noexcept {
        const uint32_t s = loser_idx_[0];
        return streams_[s].data[streams_[s].pos];
    }

    Entry Pop() noexcept {
        if (active_mask_ == 0u) return Entry{};

        const uint32_t s = loser_idx_[0];
        StreamView& sv   = streams_[s];
        const Entry out  = sv.data[sv.pos];
        ++sv.pos;
        --total_remaining_;
        if (sv.pos >= sv.count) {
            active_mask_ &= static_cast<uint16_t>(~(1u << s));
        }

        ReplayFromLeaf(s);
        return out;
    }

    template <typename EmitFn>
    size_t DrainAll(EmitFn&& emit_fn) {
        size_t emitted = 0u;
        while (active_mask_ != 0u) {
            const uint32_t s = loser_idx_[0];
            StreamView& sv   = streams_[s];
            emit_fn(sv.data[sv.pos]);
            ++sv.pos;
            --total_remaining_;
            ++emitted;
            if (sv.pos >= sv.count) {
                active_mask_ &= static_cast<uint16_t>(~(1u << s));
            }
            ReplayFromLeaf(s);
        }
        return emitted;
    }

    // Commit-Horizon streaming drain: emits all entries with key < horizon_key.
    template <typename EmitFn>
    size_t DrainBelowHorizon(const KeyT& horizon_key, EmitFn&& emit_fn) {
        size_t emitted = 0u;
        while (active_mask_ != 0u) {
            const uint32_t s = loser_idx_[0];
            StreamView& sv   = streams_[s];
            const Entry& cur = sv.data[sv.pos];
            if (!(cur.key < horizon_key)) break;
            emit_fn(cur);
            ++sv.pos;
            --total_remaining_;
            ++emitted;
            if (sv.pos >= sv.count) {
                active_mask_ &= static_cast<uint16_t>(~(1u << s));
            }
            ReplayFromLeaf(s);
        }
        return emitted;
    }

private:
    [[nodiscard]] bool HasMore(uint32_t s) const noexcept {
        return (active_mask_ & static_cast<uint16_t>(1u << s)) != 0u;
    }

    // Strict deterministic total order: active before exhausted, smaller key first,
    // ties broken by ascending stream index.
    [[nodiscard]] bool IsBetter(uint32_t a, uint32_t b) const noexcept {
        const bool ha = HasMore(a);
        const bool hb = HasMore(b);
        if (ha != hb) return ha;
        if (!ha) return a < b;
        const KeyT& ka = streams_[a].data[streams_[a].pos].key;
        const KeyT& kb = streams_[b].data[streams_[b].pos].key;
        if (ka < kb) return true;
        if (kb < ka) return false;
        return a < b;
    }

    void ReplayFromLeaf(uint32_t leaf_stream) noexcept {
        uint32_t winner = leaf_stream;
        for (uint32_t p = (leaf_stream + kMaxStreams) >> 1; p > 0u; p >>= 1) {
            if (IsBetter(loser_idx_[p], winner)) {
                const uint32_t tmp = loser_idx_[p];
                loser_idx_[p]      = winner;
                winner             = tmp;
            }
        }
        loser_idx_[0] = winner;
    }

    uint32_t   loser_idx_[kMaxStreams]{}; // 64 B compact tournament array
    StreamView streams_[kMaxStreams]{};
    size_t     total_remaining_ = 0u;
    uint16_t   active_mask_     = 0u;
    uint16_t   pad_[3]{};
};

} // namespace eng::algo
