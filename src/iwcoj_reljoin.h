#pragma once

#include "algo_bit_ops.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace eng::algo {

namespace iwcoj_detail {

using ::eng::algo::bits::Ctz64;

[[nodiscard]] inline size_t GallopLowerBound(const uint32_t* data, size_t pos, size_t n, uint32_t target) noexcept {
    if (pos >= n || data[pos] >= target) {
        return pos;
    }
    size_t step = 1;
    size_t lo = pos;
    size_t hi = pos + step;
    while (hi < n && data[hi] < target) {
        lo = hi;
        step <<= 1;
        hi = pos + step;
    }
    if (hi > n) {
        hi = n;
    }
    size_t left = lo + 1;
    size_t right = hi;
    while (left < right) {
        const size_t mid = left + ((right - left) >> 1);
        if (data[mid] < target) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left;
}

}

class IwcojAttrBitplanes {
public:
    void Initialize(uint32_t num_entities, uint32_t num_planes) {
        num_entities_ = num_entities;
        num_planes_ = num_planes;
        l0_words_per_plane_ = (num_entities + 63u) >> 6;
        l1_words_per_plane_ = (l0_words_per_plane_ + 63u) >> 6;
        l0_.assign(static_cast<size_t>(num_planes) * l0_words_per_plane_, 0ULL);
        l1_.assign(static_cast<size_t>(num_planes) * l1_words_per_plane_, 0ULL);
        plane_set_epoch_.assign(num_planes, 1ULL);
        plane_clear_epoch_.assign(num_planes, 1ULL);
    }

    inline bool Set(uint32_t plane, uint32_t entity) noexcept {
        if (plane >= num_planes_ || entity >= num_entities_) return false;
        const size_t w_idx = static_cast<size_t>(plane) * l0_words_per_plane_ + (entity >> 6);
        const uint64_t bit = 1ULL << (entity & 63u);
        if ((l0_[w_idx] & bit) != 0ULL) {
            return false;
        }
        l0_[w_idx] |= bit;
        const uint32_t l0_local = entity >> 6;
        const size_t l1_idx = static_cast<size_t>(plane) * l1_words_per_plane_ + (l0_local >> 6);
        l1_[l1_idx] |= (1ULL << (l0_local & 63u));
        ++plane_set_epoch_[plane];
        return true;
    }

    inline bool Clear(uint32_t plane, uint32_t entity) noexcept {
        if (plane >= num_planes_ || entity >= num_entities_) return false;
        const size_t w_idx = static_cast<size_t>(plane) * l0_words_per_plane_ + (entity >> 6);
        const uint64_t bit = 1ULL << (entity & 63u);
        if ((l0_[w_idx] & bit) == 0ULL) {
            return false;
        }
        l0_[w_idx] &= ~bit;
        if (l0_[w_idx] == 0ULL) {
            const uint32_t l0_local = entity >> 6;
            const size_t l1_idx = static_cast<size_t>(plane) * l1_words_per_plane_ + (l0_local >> 6);
            l1_[l1_idx] &= ~(1ULL << (l0_local & 63u));
        }
        ++plane_clear_epoch_[plane];
        return true;
    }

    [[nodiscard]] inline bool Test(uint32_t plane, uint32_t entity) const noexcept {
        if (plane >= num_planes_ || entity >= num_entities_) return false;
        const size_t w_idx = static_cast<size_t>(plane) * l0_words_per_plane_ + (entity >> 6);
        return (l0_[w_idx] & (1ULL << (entity & 63u))) != 0ULL;
    }

    [[nodiscard]] inline uint64_t ValidPlaneMask() const noexcept {
        return (num_planes_ >= 64u) ? ~0ULL : ((1ULL << num_planes_) - 1ULL);
    }

    [[nodiscard]] inline bool MatchesMask(uint32_t entity, uint64_t pos_mask, uint64_t neg_mask) const noexcept {
        if (entity >= num_entities_) {
            return false;
        }
        const uint64_t valid_mask = ValidPlaneMask();
        if ((pos_mask & ~valid_mask) != 0ULL) {
            return false;
        }
        const uint32_t word_off = entity >> 6;
        const uint64_t bit = 1ULL << (entity & 63u);
        uint64_t pm = pos_mask;
        while (pm != 0ULL) {
            const uint32_t p = iwcoj_detail::Ctz64(pm);
            pm &= (pm - 1ULL);
            if ((l0_[static_cast<size_t>(p) * l0_words_per_plane_ + word_off] & bit) == 0ULL) {
                return false;
            }
        }
        uint64_t nm = neg_mask & valid_mask;
        while (nm != 0ULL) {
            const uint32_t p = iwcoj_detail::Ctz64(nm);
            nm &= (nm - 1ULL);
            if ((l0_[static_cast<size_t>(p) * l0_words_per_plane_ + word_off] & bit) != 0ULL) {
                return false;
            }
        }
        return true;
    }

    template <typename Fn>
    inline void ForEachMatchingPos(uint64_t pos_mask, uint64_t neg_mask, Fn&& fn) const {
        const uint64_t valid_mask = ValidPlaneMask();
        if (pos_mask == 0ULL || num_entities_ == 0u || (pos_mask & ~valid_mask) != 0ULL) {
            return;
        }
        neg_mask &= valid_mask;
        const uint32_t p0 = iwcoj_detail::Ctz64(pos_mask);
        const uint64_t rem_pos = pos_mask & (pos_mask - 1ULL);
        const size_t p0_l1_base = static_cast<size_t>(p0) * l1_words_per_plane_;
        const size_t p0_l0_base = static_cast<size_t>(p0) * l0_words_per_plane_;

        for (uint32_t w1 = 0u; w1 < l1_words_per_plane_; ++w1) {
            uint64_t l1_bits = l1_[p0_l1_base + w1];
            if (l1_bits == 0ULL) {
                continue;
            }
            uint64_t pm = rem_pos;
            while (pm != 0ULL) {
                const uint32_t p = iwcoj_detail::Ctz64(pm);
                pm &= (pm - 1ULL);
                l1_bits &= l1_[static_cast<size_t>(p) * l1_words_per_plane_ + w1];
                if (l1_bits == 0ULL) {
                    break;
                }
            }
            while (l1_bits != 0ULL) {
                const uint32_t b1 = iwcoj_detail::Ctz64(l1_bits);
                l1_bits &= (l1_bits - 1ULL);
                const uint32_t l0_off = (w1 << 6) + b1;
                if (l0_off >= l0_words_per_plane_) {
                    break;
                }
                uint64_t l0_bits = l0_[p0_l0_base + l0_off];
                if (l0_bits == 0ULL) {
                    continue;
                }
                uint64_t pm0 = rem_pos;
                while (pm0 != 0ULL) {
                    const uint32_t p = iwcoj_detail::Ctz64(pm0);
                    pm0 &= (pm0 - 1ULL);
                    l0_bits &= l0_[static_cast<size_t>(p) * l0_words_per_plane_ + l0_off];
                    if (l0_bits == 0ULL) {
                        break;
                    }
                }
                if (l0_bits == 0ULL) {
                    continue;
                }
                uint64_t nm0 = neg_mask;
                while (nm0 != 0ULL) {
                    const uint32_t q = iwcoj_detail::Ctz64(nm0);
                    nm0 &= (nm0 - 1ULL);
                    l0_bits &= ~l0_[static_cast<size_t>(q) * l0_words_per_plane_ + l0_off];
                    if (l0_bits == 0ULL) {
                        break;
                    }
                }
                const uint32_t base_e = l0_off << 6;
                while (l0_bits != 0ULL) {
                    const uint32_t b0 = iwcoj_detail::Ctz64(l0_bits);
                    l0_bits &= (l0_bits - 1ULL);
                    const uint32_t e = base_e + b0;
                    if (e >= num_entities_) {
                        break;
                    }
                    fn(e);
                }
            }
        }
    }

    [[nodiscard]] inline uint64_t MonotoneTrueEpoch(uint64_t pos_mask, uint64_t neg_mask) const noexcept {
        const uint64_t valid_mask = ValidPlaneMask();
        if ((pos_mask & ~valid_mask) != 0ULL) {
            return 0ULL;
        }
        uint64_t acc = 0ULL;
        uint64_t pm = pos_mask;
        while (pm != 0ULL) {
            const uint32_t p = iwcoj_detail::Ctz64(pm);
            pm &= (pm - 1ULL);
            acc += plane_set_epoch_[p];
        }
        uint64_t nm = neg_mask & valid_mask;
        while (nm != 0ULL) {
            const uint32_t p = iwcoj_detail::Ctz64(nm);
            nm &= (nm - 1ULL);
            acc += plane_clear_epoch_[p];
        }
        return acc;
    }

    [[nodiscard]] uint32_t NumEntities() const noexcept { return num_entities_; }
    [[nodiscard]] uint32_t NumPlanes() const noexcept { return num_planes_; }

private:
    uint32_t num_entities_ = 0;
    uint32_t num_planes_ = 0;
    uint32_t l0_words_per_plane_ = 0;
    uint32_t l1_words_per_plane_ = 0;
    std::vector<uint64_t> l0_;
    std::vector<uint64_t> l1_;
    std::vector<uint64_t> plane_set_epoch_;
    std::vector<uint64_t> plane_clear_epoch_;
};

class IwcojRelIndex {
public:
    void Initialize(uint32_t num_u, uint32_t num_v, uint32_t reserve_deg = 8u) {
        num_u_ = num_u;
        num_v_ = num_v;
        edge_count_ = 0;
        insert_epoch_ = 1ULL;
        delete_epoch_ = 1ULL;
        fwd_.assign(num_u, {});
        rev_.assign(num_v, {});
        fwd_insert_epoch_.assign(num_u, 1u);
        if (reserve_deg > 0u) {
            for (auto& vec : fwd_) vec.reserve(reserve_deg);
            for (auto& vec : rev_) vec.reserve(reserve_deg);
        }
    }

    bool InsertEdge(uint32_t u, uint32_t v) {
        auto& f = fwd_[u];
        auto it = std::lower_bound(f.begin(), f.end(), v);
        if (it != f.end() && *it == v) {
            return false;
        }
        f.insert(it, v);
        auto& r = rev_[v];
        auto rit = std::lower_bound(r.begin(), r.end(), u);
        r.insert(rit, u);
        ++edge_count_;
        ++insert_epoch_;
        ++fwd_insert_epoch_[u];
        return true;
    }

    bool RemoveEdge(uint32_t u, uint32_t v) noexcept {
        auto& f = fwd_[u];
        auto it = std::lower_bound(f.begin(), f.end(), v);
        if (it == f.end() || *it != v) {
            return false;
        }
        f.erase(it);
        auto& r = rev_[v];
        auto rit = std::lower_bound(r.begin(), r.end(), u);
        if (rit != r.end() && *rit == u) {
            r.erase(rit);
        }
        --edge_count_;
        ++delete_epoch_;
        return true;
    }

    [[nodiscard]] inline bool HasEdge(uint32_t u, uint32_t v) const noexcept {
        const auto& f = fwd_[u];
        const auto& r = rev_[v];
        if (f.size() <= r.size()) {
            return std::binary_search(f.begin(), f.end(), v);
        }
        return std::binary_search(r.begin(), r.end(), u);
    }

    [[nodiscard]] inline const std::vector<uint32_t>& Fwd(uint32_t u) const noexcept { return fwd_[u]; }
    [[nodiscard]] inline const std::vector<uint32_t>& Rev(uint32_t v) const noexcept { return rev_[v]; }
    [[nodiscard]] inline uint64_t EdgeCount() const noexcept { return edge_count_; }
    [[nodiscard]] inline uint64_t InsertEpoch() const noexcept { return insert_epoch_; }
    [[nodiscard]] inline uint32_t FwdInsertEpoch(uint32_t u) const noexcept { return fwd_insert_epoch_[u]; }
    [[nodiscard]] inline uint64_t DeleteEpoch() const noexcept { return delete_epoch_; }
    [[nodiscard]] inline uint32_t NumU() const noexcept { return num_u_; }
    [[nodiscard]] inline uint32_t NumV() const noexcept { return num_v_; }

private:
    uint32_t num_u_ = 0;
    uint32_t num_v_ = 0;
    uint64_t edge_count_ = 0;
    uint64_t insert_epoch_ = 1ULL;
    uint64_t delete_epoch_ = 1ULL;
    std::vector<std::vector<uint32_t>> fwd_;
    std::vector<std::vector<uint32_t>> rev_;
    std::vector<uint32_t> fwd_insert_epoch_;
};

struct IwcojTriangle {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t z = 0;

    [[nodiscard]] bool operator==(const IwcojTriangle& o) const noexcept {
        return x == o.x && y == o.y && z == o.z;
    }
    [[nodiscard]] bool operator<(const IwcojTriangle& o) const noexcept {
        if (x != o.x) return x < o.x;
        if (y != o.y) return y < o.y;
        return z < o.z;
    }
};

struct IwcojPredSpec {
    uint64_t x_pos = 0ULL;
    uint64_t x_neg = 0ULL;
    uint64_t y_pos = 0ULL;
    uint64_t y_neg = 0ULL;
    uint64_t z_pos = 0ULL;
    uint64_t z_neg = 0ULL;
};

struct alignas(32) IwcojWitnessSlot {
    static constexpr uint8_t kUnknown = 0u;
    static constexpr uint8_t kTrueWitness = 1u;
    static constexpr uint8_t kFalseVerified = 2u;

    uint32_t witness_y = 0xFFFFFFFFu;
    uint32_t witness_z = 0xFFFFFFFFu;
    uint64_t false_monotone_epoch = 0ULL;
    uint8_t state = kUnknown;
    uint8_t pad0[7] = {0, 0, 0, 0, 0, 0, 0};
    uint64_t reserved = 0ULL;
};

static_assert(sizeof(IwcojWitnessSlot) == 32, "IwcojWitnessSlot must occupy exactly 32 B (2 slots / cache line).");

struct IwcojTelemetry {
    uint64_t witness_true_hits = 0;
    uint64_t witness_false_hits = 0;
    uint64_t witness_misses = 0;
    uint64_t leapfrog_intersections = 0;
    uint64_t delta_events_processed = 0;
    uint64_t delta_triangles_emitted = 0;

    void Reset() noexcept { *this = IwcojTelemetry{}; }
};

class IwcojEngine {
public:
    void Initialize(uint32_t num_entities, uint32_t num_attr_planes, uint32_t reserve_deg = 8u) {
        num_entities_ = num_entities;
        attrs_.Initialize(num_entities, num_attr_planes);
        r1_.Initialize(num_entities, num_entities, reserve_deg);
        r2_.Initialize(num_entities, num_entities, reserve_deg);
        r3_.Initialize(num_entities, num_entities, reserve_deg);
        tri_witness_.assign(num_entities, IwcojWitnessSlot{});
        path2_witness_.assign(num_entities, IwcojWitnessSlot{});
        tri_count_by_x_.assign(num_entities, 0LL);
        total_triangles_ = 0LL;
        pred_ = IwcojPredSpec{};
        telemetry_.Reset();
    }

    void SetTrianglePredicate(const IwcojPredSpec& spec) {
        pred_ = spec;
        const uint64_t valid_mask = attrs_.ValidPlaneMask();
        pred_.x_neg &= valid_mask;
        pred_.y_neg &= valid_mask;
        pred_.z_neg &= valid_mask;
        InvalidateAllWitnesses();
        RebuildMaterializedTriangleCounts();
    }

    template <typename Fn>
    void IntersectGallop(
        const std::vector<uint32_t>& a,
        const std::vector<uint32_t>& b,
        uint64_t pos_mask,
        uint64_t neg_mask,
        Fn&& fn) const {
        if (a.empty() || b.empty()) {
            return;
        }
        const uint64_t valid_mask = attrs_.ValidPlaneMask();
        if ((pos_mask & ~valid_mask) != 0ULL) {
            return;
        }
        neg_mask &= valid_mask;
        const std::vector<uint32_t>& small = (a.size() <= b.size()) ? a : b;
        const std::vector<uint32_t>& large = (a.size() <= b.size()) ? b : a;
        const uint32_t* s_ptr = small.data();
        const size_t s_len = small.size();
        const uint32_t* l_ptr = large.data();
        const size_t l_len = large.size();

        const bool has_filter = (pos_mask != 0ULL || neg_mask != 0ULL);
        size_t l_pos = 0;
        for (size_t i = 0; i < s_len && l_pos < l_len; ++i) {
            const uint32_t key = s_ptr[i];
            if (has_filter && !attrs_.MatchesMask(key, pos_mask, neg_mask)) {
                continue;
            }
            if (key < l_ptr[l_pos]) {
                continue;
            }
            l_pos = iwcoj_detail::GallopLowerBound(l_ptr, l_pos, l_len, key);
            if (l_pos < l_len && l_ptr[l_pos] == key) {
                fn(key);
                ++l_pos;
            }
        }
    }

    [[nodiscard]] uint32_t FindFirstIntersectionGallop(
        const std::vector<uint32_t>& a,
        const std::vector<uint32_t>& b,
        uint64_t pos_mask,
        uint64_t neg_mask) const noexcept {
        if (a.empty() || b.empty()) {
            return 0xFFFFFFFFu;
        }
        const uint64_t valid_mask = attrs_.ValidPlaneMask();
        if ((pos_mask & ~valid_mask) != 0ULL) {
            return 0xFFFFFFFFu;
        }
        neg_mask &= valid_mask;
        const std::vector<uint32_t>& small = (a.size() <= b.size()) ? a : b;
        const std::vector<uint32_t>& large = (a.size() <= b.size()) ? b : a;
        const uint32_t* s_ptr = small.data();
        const size_t s_len = small.size();
        const uint32_t* l_ptr = large.data();
        const size_t l_len = large.size();

        const bool has_filter = (pos_mask != 0ULL || neg_mask != 0ULL);
        size_t l_pos = 0;
        for (size_t i = 0; i < s_len && l_pos < l_len; ++i) {
            const uint32_t key = s_ptr[i];
            if (has_filter && !attrs_.MatchesMask(key, pos_mask, neg_mask)) {
                continue;
            }
            if (key < l_ptr[l_pos]) {
                continue;
            }
            l_pos = iwcoj_detail::GallopLowerBound(l_ptr, l_pos, l_len, key);
            if (l_pos < l_len && l_ptr[l_pos] == key) {
                return key;
            }
        }
        return 0xFFFFFFFFu;
    }

    [[nodiscard]] bool ExistsPath2Witness(uint32_t x) noexcept {
        if (!attrs_.MatchesMask(x, pred_.x_pos, pred_.x_neg)) {
            return false;
        }
        auto& slot = path2_witness_[x];
        if (slot.state == IwcojWitnessSlot::kTrueWitness) {
            const uint32_t wy = slot.witness_y;
            const uint32_t wz = slot.witness_z;
            if (attrs_.MatchesMask(wy, pred_.y_pos, pred_.y_neg) &&
                attrs_.MatchesMask(wz, pred_.z_pos, pred_.z_neg) &&
                r1_.HasEdge(x, wy) && r2_.HasEdge(wy, wz)) {
                ++telemetry_.witness_true_hits;
                return true;
            }
            slot.state = IwcojWitnessSlot::kUnknown;
        }

        const uint64_t cur_epoch = Path2MonotoneInsertEpoch(x);
        if (slot.state == IwcojWitnessSlot::kFalseVerified && slot.false_monotone_epoch == cur_epoch) {
            ++telemetry_.witness_false_hits;
            return false;
        }

        ++telemetry_.witness_misses;
        const auto& ys = r1_.Fwd(x);
        for (uint32_t y : ys) {
            if (!attrs_.MatchesMask(y, pred_.y_pos, pred_.y_neg)) {
                continue;
            }
            const auto& zs = r2_.Fwd(y);
            for (uint32_t z : zs) {
                if (attrs_.MatchesMask(z, pred_.z_pos, pred_.z_neg)) {
                    slot.witness_y = y;
                    slot.witness_z = z;
                    slot.state = IwcojWitnessSlot::kTrueWitness;
                    return true;
                }
            }
        }
        slot.state = IwcojWitnessSlot::kFalseVerified;
        slot.false_monotone_epoch = cur_epoch;
        return false;
    }

    [[nodiscard]] bool ExistsTriangleWitness(uint32_t x) noexcept {
        if (!attrs_.MatchesMask(x, pred_.x_pos, pred_.x_neg)) {
            return false;
        }
        auto& slot = tri_witness_[x];
        if (slot.state == IwcojWitnessSlot::kTrueWitness) {
            const uint32_t wy = slot.witness_y;
            const uint32_t wz = slot.witness_z;
            if (attrs_.MatchesMask(wy, pred_.y_pos, pred_.y_neg) &&
                attrs_.MatchesMask(wz, pred_.z_pos, pred_.z_neg) &&
                r1_.HasEdge(x, wy) && r3_.HasEdge(x, wz) && r2_.HasEdge(wy, wz)) {
                ++telemetry_.witness_true_hits;
                return true;
            }
            slot.state = IwcojWitnessSlot::kUnknown;
        }

        const uint64_t cur_epoch = TriangleMonotoneInsertEpoch(x);
        if (slot.state == IwcojWitnessSlot::kFalseVerified && slot.false_monotone_epoch == cur_epoch) {
            ++telemetry_.witness_false_hits;
            return false;
        }

        ++telemetry_.witness_misses;
        const auto& ys = r1_.Fwd(x);
        const auto& zs = r3_.Fwd(x);
        if (ys.empty() || zs.empty()) {
            slot.state = IwcojWitnessSlot::kFalseVerified;
            slot.false_monotone_epoch = cur_epoch;
            return false;
        }

        if (ys.size() <= zs.size()) {
            for (uint32_t y : ys) {
                if (!attrs_.MatchesMask(y, pred_.y_pos, pred_.y_neg)) {
                    continue;
                }
                ++telemetry_.leapfrog_intersections;
                const uint32_t z = FindFirstIntersectionGallop(r2_.Fwd(y), zs, pred_.z_pos, pred_.z_neg);
                if (z != 0xFFFFFFFFu) {
                    slot.witness_y = y;
                    slot.witness_z = z;
                    slot.state = IwcojWitnessSlot::kTrueWitness;
                    return true;
                }
            }
        } else {
            for (uint32_t z : zs) {
                if (!attrs_.MatchesMask(z, pred_.z_pos, pred_.z_neg)) {
                    continue;
                }
                ++telemetry_.leapfrog_intersections;
                const uint32_t y = FindFirstIntersectionGallop(r2_.Rev(z), ys, pred_.y_pos, pred_.y_neg);
                if (y != 0xFFFFFFFFu) {
                    slot.witness_y = y;
                    slot.witness_z = z;
                    slot.state = IwcojWitnessSlot::kTrueWitness;
                    return true;
                }
            }
        }

        slot.state = IwcojWitnessSlot::kFalseVerified;
        slot.false_monotone_epoch = cur_epoch;
        return false;
    }

    void EnumerateTrianglesWcoj(std::vector<IwcojTriangle>& out) const {
        out.clear();
        auto emit_for_x = [&](uint32_t x) {
            const auto& ys = r1_.Fwd(x);
            const auto& zs = r3_.Fwd(x);
            if (ys.empty() || zs.empty()) {
                return;
            }
            for (uint32_t y : ys) {
                if (!attrs_.MatchesMask(y, pred_.y_pos, pred_.y_neg)) {
                    continue;
                }
                IntersectGallop(r2_.Fwd(y), zs, pred_.z_pos, pred_.z_neg, [&](uint32_t z) {
                    out.push_back(IwcojTriangle{x, y, z});
                });
            }
        };
        if (pred_.x_pos != 0ULL) {
            attrs_.ForEachMatchingPos(pred_.x_pos, pred_.x_neg, emit_for_x);
        } else {
            for (uint32_t x = 0; x < num_entities_; ++x) {
                if (!attrs_.MatchesMask(x, 0ULL, pred_.x_neg)) {
                    continue;
                }
                emit_for_x(x);
            }
        }
    }

    template <typename DeltaFn>
    bool InsertR1(uint32_t x, uint32_t y, DeltaFn&& on_delta) {
        if (!r1_.InsertEdge(x, y)) return false;
        ++telemetry_.delta_events_processed;
        if (attrs_.MatchesMask(x, pred_.x_pos, pred_.x_neg) &&
            attrs_.MatchesMask(y, pred_.y_pos, pred_.y_neg)) {
            ++telemetry_.leapfrog_intersections;
            IntersectGallop(r2_.Fwd(y), r3_.Fwd(x), pred_.z_pos, pred_.z_neg, [&](uint32_t z) {
                ApplyTriangleDelta(x, y, z, +1, on_delta);
            });
        }
        return true;
    }

    template <typename DeltaFn>
    bool RemoveR1(uint32_t x, uint32_t y, DeltaFn&& on_delta) {
        if (!r1_.RemoveEdge(x, y)) return false;
        ++telemetry_.delta_events_processed;
        if (attrs_.MatchesMask(x, pred_.x_pos, pred_.x_neg) &&
            attrs_.MatchesMask(y, pred_.y_pos, pred_.y_neg)) {
            ++telemetry_.leapfrog_intersections;
            IntersectGallop(r2_.Fwd(y), r3_.Fwd(x), pred_.z_pos, pred_.z_neg, [&](uint32_t z) {
                ApplyTriangleDelta(x, y, z, -1, on_delta);
            });
        }
        return true;
    }

    template <typename DeltaFn>
    bool InsertR2(uint32_t y, uint32_t z, DeltaFn&& on_delta) {
        if (!r2_.InsertEdge(y, z)) return false;
        ++telemetry_.delta_events_processed;
        if (attrs_.MatchesMask(y, pred_.y_pos, pred_.y_neg) &&
            attrs_.MatchesMask(z, pred_.z_pos, pred_.z_neg)) {
            ++telemetry_.leapfrog_intersections;
            IntersectGallop(r1_.Rev(y), r3_.Rev(z), pred_.x_pos, pred_.x_neg, [&](uint32_t x) {
                ApplyTriangleDelta(x, y, z, +1, on_delta);
            });
        }
        return true;
    }

    template <typename DeltaFn>
    bool RemoveR2(uint32_t y, uint32_t z, DeltaFn&& on_delta) {
        if (!r2_.RemoveEdge(y, z)) return false;
        ++telemetry_.delta_events_processed;
        if (attrs_.MatchesMask(y, pred_.y_pos, pred_.y_neg) &&
            attrs_.MatchesMask(z, pred_.z_pos, pred_.z_neg)) {
            ++telemetry_.leapfrog_intersections;
            IntersectGallop(r1_.Rev(y), r3_.Rev(z), pred_.x_pos, pred_.x_neg, [&](uint32_t x) {
                ApplyTriangleDelta(x, y, z, -1, on_delta);
            });
        }
        return true;
    }

    template <typename DeltaFn>
    bool InsertR3(uint32_t x, uint32_t z, DeltaFn&& on_delta) {
        if (!r3_.InsertEdge(x, z)) return false;
        ++telemetry_.delta_events_processed;
        if (attrs_.MatchesMask(x, pred_.x_pos, pred_.x_neg) &&
            attrs_.MatchesMask(z, pred_.z_pos, pred_.z_neg)) {
            ++telemetry_.leapfrog_intersections;
            IntersectGallop(r1_.Fwd(x), r2_.Rev(z), pred_.y_pos, pred_.y_neg, [&](uint32_t y) {
                ApplyTriangleDelta(x, y, z, +1, on_delta);
            });
        }
        return true;
    }

    template <typename DeltaFn>
    bool RemoveR3(uint32_t x, uint32_t z, DeltaFn&& on_delta) {
        if (!r3_.RemoveEdge(x, z)) return false;
        ++telemetry_.delta_events_processed;
        if (attrs_.MatchesMask(x, pred_.x_pos, pred_.x_neg) &&
            attrs_.MatchesMask(z, pred_.z_pos, pred_.z_neg)) {
            ++telemetry_.leapfrog_intersections;
            IntersectGallop(r1_.Fwd(x), r2_.Rev(z), pred_.y_pos, pred_.y_neg, [&](uint32_t y) {
                ApplyTriangleDelta(x, y, z, -1, on_delta);
            });
        }
        return true;
    }

    template <typename DeltaFn>
    bool SetAttr(uint32_t plane, uint32_t e, bool value, DeltaFn&& on_delta) {
        const bool old_px = attrs_.MatchesMask(e, pred_.x_pos, pred_.x_neg);
        const bool old_py = attrs_.MatchesMask(e, pred_.y_pos, pred_.y_neg);
        const bool old_pz = attrs_.MatchesMask(e, pred_.z_pos, pred_.z_neg);

        const bool changed = value ? attrs_.Set(plane, e) : attrs_.Clear(plane, e);
        if (!changed) return false;
        ++telemetry_.delta_events_processed;

        const bool new_px = attrs_.MatchesMask(e, pred_.x_pos, pred_.x_neg);
        const bool new_py = attrs_.MatchesMask(e, pred_.y_pos, pred_.y_neg);
        const bool new_pz = attrs_.MatchesMask(e, pred_.z_pos, pred_.z_neg);

        auto match_x_old = [&](uint32_t u) noexcept { return (u == e) ? old_px : attrs_.MatchesMask(u, pred_.x_pos, pred_.x_neg); };
        auto match_y_old = [&](uint32_t u) noexcept { return (u == e) ? old_py : attrs_.MatchesMask(u, pred_.y_pos, pred_.y_neg); };
        auto match_z_old = [&](uint32_t u) noexcept { return (u == e) ? old_pz : attrs_.MatchesMask(u, pred_.z_pos, pred_.z_neg); };
        auto match_x_new = [&](uint32_t u) noexcept { return (u == e) ? new_px : attrs_.MatchesMask(u, pred_.x_pos, pred_.x_neg); };
        auto match_y_new = [&](uint32_t u) noexcept { return (u == e) ? new_py : attrs_.MatchesMask(u, pred_.y_pos, pred_.y_neg); };
        (void)match_x_old;

        if (new_px != old_px) {
            const int32_t sgn = new_px ? +1 : -1;
            const auto& ys = r1_.Fwd(e);
            const auto& zs = r3_.Fwd(e);
            if (!ys.empty() && !zs.empty()) {
                for (uint32_t y : ys) {
                    if (!match_y_old(y)) continue;
                    IntersectGallop(r2_.Fwd(y), zs, 0ULL, 0ULL, [&](uint32_t z) {
                        if (match_z_old(z)) ApplyTriangleDelta(e, y, z, sgn, on_delta);
                    });
                }
            }
        }
        if (new_py != old_py) {
            const int32_t sgn = new_py ? +1 : -1;
            const auto& xs = r1_.Rev(e);
            const auto& zs = r2_.Fwd(e);
            if (!xs.empty() && !zs.empty()) {
                for (uint32_t x : xs) {
                    if (!match_x_new(x)) continue;
                    IntersectGallop(r3_.Fwd(x), zs, 0ULL, 0ULL, [&](uint32_t z) {
                        if (match_z_old(z)) ApplyTriangleDelta(x, e, z, sgn, on_delta);
                    });
                }
            }
        }
        if (new_pz != old_pz) {
            const int32_t sgn = new_pz ? +1 : -1;
            const auto& xs = r3_.Rev(e);
            const auto& ys = r2_.Rev(e);
            if (!xs.empty() && !ys.empty()) {
                for (uint32_t x : xs) {
                    if (!match_x_new(x)) continue;
                    IntersectGallop(r1_.Fwd(x), ys, 0ULL, 0ULL, [&](uint32_t y) {
                        if (match_y_new(y)) ApplyTriangleDelta(x, y, e, sgn, on_delta);
                    });
                }
            }
        }
        return true;
    }

    bool InsertR1(uint32_t x, uint32_t y) { return InsertR1(x, y, [](uint32_t, uint32_t, uint32_t, int32_t) {}); }
    bool RemoveR1(uint32_t x, uint32_t y) { return RemoveR1(x, y, [](uint32_t, uint32_t, uint32_t, int32_t) {}); }
    bool InsertR2(uint32_t y, uint32_t z) { return InsertR2(y, z, [](uint32_t, uint32_t, uint32_t, int32_t) {}); }
    bool RemoveR2(uint32_t y, uint32_t z) { return RemoveR2(y, z, [](uint32_t, uint32_t, uint32_t, int32_t) {}); }
    bool InsertR3(uint32_t x, uint32_t z) { return InsertR3(x, z, [](uint32_t, uint32_t, uint32_t, int32_t) {}); }
    bool RemoveR3(uint32_t x, uint32_t z) { return RemoveR3(x, z, [](uint32_t, uint32_t, uint32_t, int32_t) {}); }
    bool SetAttr(uint32_t plane, uint32_t e, bool v) { return SetAttr(plane, e, v, [](uint32_t, uint32_t, uint32_t, int32_t) {}); }

    [[nodiscard]] int64_t TotalTriangles() const noexcept { return total_triangles_; }
    [[nodiscard]] int64_t TriangleCountForAnchor(uint32_t x) const noexcept { return tri_count_by_x_[x]; }
    [[nodiscard]] inline bool ExistsTriangleMaintained(uint32_t x) const noexcept { return tri_count_by_x_[x] > 0; }
    [[nodiscard]] const IwcojAttrBitplanes& Attrs() const noexcept { return attrs_; }
    [[nodiscard]] const IwcojRelIndex& R1() const noexcept { return r1_; }
    [[nodiscard]] const IwcojRelIndex& R2() const noexcept { return r2_; }
    [[nodiscard]] const IwcojRelIndex& R3() const noexcept { return r3_; }
    [[nodiscard]] const IwcojTelemetry& Telemetry() const noexcept { return telemetry_; }
    void ResetTelemetry() noexcept { telemetry_.Reset(); }

private:
    template <typename DeltaFn>
    inline void ApplyTriangleDelta(uint32_t x, uint32_t y, uint32_t z, int32_t sgn, DeltaFn&& on_delta) {
        tri_count_by_x_[x] += sgn;
        total_triangles_ += sgn;
        ++telemetry_.delta_triangles_emitted;
        if (sgn > 0) {
            auto& slot = tri_witness_[x];
            if (slot.state != IwcojWitnessSlot::kTrueWitness) {
                slot.witness_y = y;
                slot.witness_z = z;
                slot.state = IwcojWitnessSlot::kTrueWitness;
            }
        }
        on_delta(x, y, z, sgn);
    }

    [[nodiscard]] inline uint64_t Path2MonotoneInsertEpoch(uint32_t x) const noexcept {
        return static_cast<uint64_t>(r1_.FwdInsertEpoch(x)) + r2_.InsertEpoch() +
               attrs_.MonotoneTrueEpoch(pred_.y_pos, pred_.y_neg) +
               attrs_.MonotoneTrueEpoch(pred_.z_pos, pred_.z_neg);
    }

    [[nodiscard]] inline uint64_t TriangleMonotoneInsertEpoch(uint32_t x) const noexcept {
        return static_cast<uint64_t>(r1_.FwdInsertEpoch(x)) +
               static_cast<uint64_t>(r3_.FwdInsertEpoch(x)) +
               r2_.InsertEpoch() +
               attrs_.MonotoneTrueEpoch(pred_.y_pos, pred_.y_neg) +
               attrs_.MonotoneTrueEpoch(pred_.z_pos, pred_.z_neg);
    }

    void InvalidateAllWitnesses() noexcept {
        for (auto& s : tri_witness_) s.state = IwcojWitnessSlot::kUnknown;
        for (auto& s : path2_witness_) s.state = IwcojWitnessSlot::kUnknown;
    }

    void RebuildMaterializedTriangleCounts() {
        std::fill(tri_count_by_x_.begin(), tri_count_by_x_.end(), 0LL);
        total_triangles_ = 0LL;
        std::vector<IwcojTriangle> all;
        EnumerateTrianglesWcoj(all);
        for (const auto& t : all) {
            ++tri_count_by_x_[t.x];
            ++total_triangles_;
        }
    }

    uint32_t num_entities_ = 0;
    IwcojAttrBitplanes attrs_;
    IwcojRelIndex r1_;
    IwcojRelIndex r2_;
    IwcojRelIndex r3_;
    IwcojPredSpec pred_{};
    std::vector<IwcojWitnessSlot> tri_witness_;
    std::vector<IwcojWitnessSlot> path2_witness_;
    std::vector<int64_t> tri_count_by_x_;
    int64_t total_triangles_ = 0LL;
    IwcojTelemetry telemetry_{};
};

}
