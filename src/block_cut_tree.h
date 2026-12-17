#pragma once

#include "algo_bit_ops.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace algo_core {

namespace detail {

[[nodiscard]] inline uint32_t FloorLog2U32(uint32_t x) noexcept {
    return (x <= 1u) ? 0u : (static_cast<uint32_t>(std::bit_width(x)) - 1u);
}

} // namespace detail

template <size_t kArtWords = 8u>
class BlockCutTree {
public:
    static_assert(kArtWords >= 1u && kArtWords <= 32u, "kArtWords must be in [1, 32]");
    static constexpr size_t kMaxArtBits = kArtWords * 64u;

    struct ArtBitMask {
        uint64_t words[kArtWords]{};

        constexpr void Clear() noexcept {
            for (size_t w = 0u; w < kArtWords; ++w) words[w] = 0ULL;
        }

        constexpr void Set(uint32_t bit) noexcept {
            if (bit < kMaxArtBits) {
                words[bit >> 6] |= (1ULL << (bit & 63u));
            }
        }

        constexpr void Reset(uint32_t bit) noexcept {
            if (bit < kMaxArtBits) {
                words[bit >> 6] &= ~(1ULL << (bit & 63u));
            }
        }

        [[nodiscard]] constexpr bool Test(uint32_t bit) const noexcept {
            if (bit >= kMaxArtBits) return false;
            return ((words[bit >> 6] >> (bit & 63u)) & 1ULL) != 0ULL;
        }

        [[nodiscard]] constexpr bool Any() const noexcept {
            uint64_t acc = 0ULL;
            for (size_t w = 0u; w < kArtWords; ++w) acc |= words[w];
            return acc != 0ULL;
        }

        [[nodiscard]] constexpr bool Intersects(const ArtBitMask& other) const noexcept {
            uint64_t acc = 0ULL;
            for (size_t w = 0u; w < kArtWords; ++w) {
                acc |= (words[w] & other.words[w]);
            }
            return acc != 0ULL;
        }

        [[nodiscard]] constexpr uint32_t Popcount() const noexcept {
            uint32_t total = 0u;
            for (size_t w = 0u; w < kArtWords; ++w) {
                total += ::eng::algo::bits::Popcount64Swar(words[w]);
            }
            return total;
        }

        [[nodiscard]] constexpr bool operator==(const ArtBitMask& other) const noexcept {
            for (size_t w = 0u; w < kArtWords; ++w) {
                if (words[w] != other.words[w]) return false;
            }
            return true;
        }

        [[nodiscard]] constexpr bool operator!=(const ArtBitMask& other) const noexcept {
            return !(*this == other);
        }
    };
    static_assert(alignof(ArtBitMask) <= 8u);

    struct CoreTreeInfo {
        const uint8_t* is_core        = nullptr;
        const int32_t* core_root      = nullptr;
        const int32_t* pendant_dist   = nullptr;
        const int32_t* pendant_parent = nullptr;
        int32_t        core_count     = 0;
        int32_t        pendant_count  = 0;
    };

    void Reserve(int32_t max_n, int32_t max_m) {
        if (max_n <= 0) return;
        const size_t un      = static_cast<size_t>(max_n);
        const size_t um      = static_cast<size_t>(max_m > 0 ? max_m : 0);
        const size_t max_bct = un * 2u + 1u;
        const size_t max_eul = max_bct * 2u;
        const uint32_t max_k = (max_eul > 1u) ? (detail::FloorLog2U32(static_cast<uint32_t>(max_eul)) + 1u) : 1u;

        is_articulation_.reserve(un);
        art_id_.reserve(un);
        art_vertices_.reserve(un);
        comp_id_.reserve(un);
        vertex_primary_bcc_.reserve(un);
        edge_bcc_.reserve(um);
        is_bridge_.reserve(um);

        block_parent_vertex_.reserve(un);
        block_edge_count_.reserve(un);
        bct_parent_.reserve(max_bct);
        bct_depth_.reserve(max_bct);
        root_art_mask_.reserve(max_bct);
        first_occ_.reserve(max_bct);
        euler_.reserve(max_eul);
        rmq_st_.reserve(static_cast<size_t>(max_k) * max_eul);

        is_core_.reserve(un);
        core_root_.reserve(un);
        pendant_dist_.reserve(un);
        pendant_parent_.reserve(un);

        disc_.reserve(un);
        low_.reserve(un);
        dfs_parent_.reserve(un);
        child_count_.reserve(un);
        parent_block_.reserve(un);
        dfs_stack_.reserve(un);
        edge_stack_.reserve(um + 1u);
        bct_child_off_.reserve(max_bct + 1u);
        bct_child_dst_.reserve(max_bct);
        bct_child_cur_.reserve(max_bct);
        euler_stack_.reserve(max_bct);
        peel_deg_.reserve(un);
        peel_queue_.reserve(un);
        peel_order_.reserve(un);
    }

    void Clear() noexcept {
        num_nodes_      = 0;
        num_edges_      = 0;
        num_bcc_        = 0;
        num_art_        = 0;
        num_components_ = 0;
        num_bct_nodes_  = 0;
        rmq_levels_     = 0u;
        rmq_stride_     = 0u;
        core_count_     = 0;
        pendant_count_  = 0;
        is_core_.clear();
        core_root_.clear();
        pendant_dist_.clear();
        pendant_parent_.clear();
    }

    template <typename DstT>
    void Build(int32_t n, const int32_t* row_ptr, const DstT* col_idx) {
        Clear();
        if (n <= 0 || !row_ptr) return;
        const int32_t m = row_ptr[n];
        if (m < 0 || (m > 0 && !col_idx)) return;

        num_nodes_ = n;
        num_edges_ = m;
        const size_t un = static_cast<size_t>(n);
        const size_t um = static_cast<size_t>(m);

        is_articulation_.assign(un, 0u);
        art_id_.assign(un, -1);
        art_vertices_.clear();
        comp_id_.assign(un, -1);
        vertex_primary_bcc_.assign(un, -1);
        edge_bcc_.assign(um, -1);
        is_bridge_.assign(um, 0u);

        block_parent_vertex_.clear();
        block_edge_count_.clear();

        disc_.assign(un, 0);
        low_.assign(un, 0);
        dfs_parent_.assign(un, -1);
        child_count_.assign(un, 0);
        parent_block_.assign(un, -1);
        dfs_stack_.clear();
        edge_stack_.clear();

        int32_t timer = 0;
        for (int32_t root = 0; root < n; ++root) {
            if (disc_[static_cast<size_t>(root)] != 0) continue;

            const int32_t cid = num_components_++;
            disc_[static_cast<size_t>(root)] = low_[static_cast<size_t>(root)] = ++timer;
            dfs_parent_[static_cast<size_t>(root)] = -1;
            comp_id_[static_cast<size_t>(root)] = cid;
            dfs_stack_.push_back(DfsFrame{root, row_ptr[root], -1, 0u});

            while (!dfs_stack_.empty()) {
                DfsFrame& frame = dfs_stack_.back();
                const int32_t u = frame.u;

                if (frame.active_child != -1) {
                    const int32_t v = frame.active_child;
                    frame.active_child = -1;
                    if (low_[static_cast<size_t>(v)] < low_[static_cast<size_t>(u)]) {
                        low_[static_cast<size_t>(u)] = low_[static_cast<size_t>(v)];
                    }
                    if (low_[static_cast<size_t>(v)] >= disc_[static_cast<size_t>(u)]) {
                        if (dfs_parent_[static_cast<size_t>(u)] != -1) {
                            is_articulation_[static_cast<size_t>(u)] = 1u;
                        }
                        const int32_t b = num_bcc_++;
                        block_parent_vertex_.push_back(u);
                        int32_t ecnt = 0;
                        while (!edge_stack_.empty()) {
                            const EdgePair ep = edge_stack_.back();
                            edge_stack_.pop_back();
                            ++ecnt;
                            if (ep.u != u) parent_block_[static_cast<size_t>(ep.u)] = b;
                            if (ep.v != u) parent_block_[static_cast<size_t>(ep.v)] = b;
                            if (ep.u == u && ep.v == v) break;
                        }
                        block_edge_count_.push_back(ecnt);
                    }
                }

                const int32_t end_e = row_ptr[u + 1];
                bool pushed_child = false;
                while (frame.next_edge < end_e) {
                    const int32_t e = frame.next_edge++;
                    const int32_t v = static_cast<int32_t>(col_idx[e]);
                    if (v == u || v < 0 || v >= n) continue;
                    if (v == dfs_parent_[static_cast<size_t>(u)] && frame.skipped_parent == 0u) {
                        frame.skipped_parent = 1u;
                        continue;
                    }
                    if (disc_[static_cast<size_t>(v)] == 0) {
                        ++child_count_[static_cast<size_t>(u)];
                        disc_[static_cast<size_t>(v)] = low_[static_cast<size_t>(v)] = ++timer;
                        dfs_parent_[static_cast<size_t>(v)] = u;
                        comp_id_[static_cast<size_t>(v)] = cid;
                        edge_stack_.push_back(EdgePair{u, v});
                        frame.active_child = v;
                        dfs_stack_.push_back(DfsFrame{v, row_ptr[v], -1, 0u});
                        pushed_child = true;
                        break;
                    }
                    if (disc_[static_cast<size_t>(v)] < disc_[static_cast<size_t>(u)]) {
                        edge_stack_.push_back(EdgePair{u, v});
                        if (disc_[static_cast<size_t>(v)] < low_[static_cast<size_t>(u)]) {
                            low_[static_cast<size_t>(u)] = disc_[static_cast<size_t>(v)];
                        }
                    }
                }

                if (!pushed_child) {
                    if (dfs_parent_[static_cast<size_t>(u)] == -1 && child_count_[static_cast<size_t>(u)] >= 2) {
                        is_articulation_[static_cast<size_t>(u)] = 1u;
                    }
                    dfs_stack_.pop_back();
                }
            }
        }

        for (int32_t u = 0; u < n; ++u) {
            if (is_articulation_[static_cast<size_t>(u)] != 0u) {
                art_id_[static_cast<size_t>(u)] = num_art_++;
                art_vertices_.push_back(u);
            }
            if (parent_block_[static_cast<size_t>(u)] != -1) {
                vertex_primary_bcc_[static_cast<size_t>(u)] = parent_block_[static_cast<size_t>(u)];
            }
        }
        for (int32_t b = 0; b < num_bcc_; ++b) {
            const int32_t pv = block_parent_vertex_[static_cast<size_t>(b)];
            if (vertex_primary_bcc_[static_cast<size_t>(pv)] == -1) {
                vertex_primary_bcc_[static_cast<size_t>(pv)] = b;
            }
        }

        for (int32_t u = 0; u < n; ++u) {
            const int32_t bu = parent_block_[static_cast<size_t>(u)];
            const int32_t eb = row_ptr[u];
            const int32_t ee = row_ptr[u + 1];
            for (int32_t e = eb; e < ee; ++e) {
                const int32_t v = static_cast<int32_t>(col_idx[e]);
                if (v == u || v < 0 || v >= n) continue;
                int32_t b = -1;
                if (bu != -1 && (block_parent_vertex_[static_cast<size_t>(bu)] == v ||
                                 parent_block_[static_cast<size_t>(v)] == bu)) {
                    b = bu;
                } else {
                    const int32_t bv = parent_block_[static_cast<size_t>(v)];
                    if (bv != -1 && block_parent_vertex_[static_cast<size_t>(bv)] == u) {
                        b = bv;
                    }
                }
                edge_bcc_[static_cast<size_t>(e)] = b;
                if (b != -1 && block_edge_count_[static_cast<size_t>(b)] == 1) {
                    is_bridge_[static_cast<size_t>(e)] = 1u;
                }
            }
        }

        BuildBctEulerAndRmq();
        BuildCoreTreeInternal(n, row_ptr, col_idx);
    }

    template <typename DstT>
    static void PeelBridgePendants(int32_t n,
                                   const int32_t* row_ptr,
                                   const DstT* col_idx,
                                   uint8_t* out_is_core,
                                   int32_t* out_core_root,
                                   int32_t* out_pendant_dist,
                                   int32_t* out_pendant_parent,
                                   int32_t* out_core_count = nullptr,
                                   int32_t* out_pendant_count = nullptr) {
        if (n <= 0 || !row_ptr || !out_is_core || !out_core_root || !out_pendant_dist) return;
        if (row_ptr[n] < 0 || (row_ptr[n] > 0 && !col_idx)) return;
        const size_t un = static_cast<size_t>(n);
        std::vector<int32_t> deg(un, 0);
        std::vector<int32_t> queue;
        std::vector<int32_t> order;
        std::vector<int32_t> parent_tmp;
        int32_t* p_parent = out_pendant_parent;
        if (!p_parent) {
            parent_tmp.assign(un, -1);
            p_parent = parent_tmp.data();
        }
        queue.reserve(un);
        order.reserve(un);
        PeelBridgePendantsCore(n, row_ptr, col_idx, deg, queue, order,
                               out_is_core, out_core_root, out_pendant_dist, p_parent,
                               out_core_count, out_pendant_count);
    }

    template <typename DstT>
    [[nodiscard]] CoreTreeInfo BuildCoreTreeMask(int32_t n, const int32_t* row_ptr, const DstT* col_idx) {
        BuildCoreTreeInternal(n, row_ptr, col_idx);
        return GetCoreTreeInfo();
    }

    [[nodiscard]] CoreTreeInfo GetCoreTreeInfo() const noexcept {
        if (core_count_ + pendant_count_ == 0) {
            return CoreTreeInfo{};
        }
        return CoreTreeInfo{
            is_core_.empty() ? nullptr : is_core_.data(),
            core_root_.empty() ? nullptr : core_root_.data(),
            pendant_dist_.empty() ? nullptr : pendant_dist_.data(),
            pendant_parent_.empty() ? nullptr : pendant_parent_.data(),
            core_count_,
            pendant_count_
        };
    }

    [[nodiscard]] int32_t LcaBct(int32_t a, int32_t b) const noexcept {
        if (a < 0 || a >= num_bct_nodes_ || b < 0 || b >= num_bct_nodes_) return -1;
        const int32_t ca = (a < num_nodes_)
                               ? comp_id_[static_cast<size_t>(a)]
                               : comp_id_[static_cast<size_t>(block_parent_vertex_[static_cast<size_t>(a - num_nodes_)])];
        const int32_t cb = (b < num_nodes_)
                               ? comp_id_[static_cast<size_t>(b)]
                               : comp_id_[static_cast<size_t>(block_parent_vertex_[static_cast<size_t>(b - num_nodes_)])];
        if (ca != cb) return -1;
        return LcaBctUnchecked(a, b);
    }

    [[nodiscard]] ArtBitMask MandatoryArtMask(int32_t u, int32_t v) const noexcept {
        ArtBitMask res{};
        if (u < 0 || u >= num_nodes_ || v < 0 || v >= num_nodes_ || u == v) return res;
        if (comp_id_[static_cast<size_t>(u)] != comp_id_[static_cast<size_t>(v)]) return res;

        const int32_t lca = LcaBctUnchecked(u, v);
        const ArtBitMask& mu = root_art_mask_[static_cast<size_t>(u)];
        const ArtBitMask& mv = root_art_mask_[static_cast<size_t>(v)];
        for (size_t w = 0u; w < kArtWords; ++w) {
            res.words[w] = mu.words[w] ^ mv.words[w];
        }
        if (lca < num_nodes_) {
            const int32_t al = art_id_[static_cast<size_t>(lca)];
            if (al >= 0 && static_cast<size_t>(al) < kMaxArtBits) {
                res.Set(static_cast<uint32_t>(al));
            }
        }
        const int32_t au = art_id_[static_cast<size_t>(u)];
        if (au >= 0 && static_cast<size_t>(au) < kMaxArtBits) {
            res.Reset(static_cast<uint32_t>(au));
        }
        const int32_t av = art_id_[static_cast<size_t>(v)];
        if (av >= 0 && static_cast<size_t>(av) < kMaxArtBits) {
            res.Reset(static_cast<uint32_t>(av));
        }
        return res;
    }

    [[nodiscard]] ArtBitMask MandatoryArtMaskInclusive(int32_t u, int32_t v) const noexcept {
        ArtBitMask res{};
        if (u < 0 || u >= num_nodes_ || v < 0 || v >= num_nodes_) return res;
        if (comp_id_[static_cast<size_t>(u)] != comp_id_[static_cast<size_t>(v)]) return res;
        if (u == v) {
            const int32_t au = art_id_[static_cast<size_t>(u)];
            if (au >= 0 && static_cast<size_t>(au) < kMaxArtBits) {
                res.Set(static_cast<uint32_t>(au));
            }
            return res;
        }
        const int32_t lca = LcaBctUnchecked(u, v);
        const ArtBitMask& mu = root_art_mask_[static_cast<size_t>(u)];
        const ArtBitMask& mv = root_art_mask_[static_cast<size_t>(v)];
        for (size_t w = 0u; w < kArtWords; ++w) {
            res.words[w] = mu.words[w] ^ mv.words[w];
        }
        if (lca < num_nodes_) {
            const int32_t al = art_id_[static_cast<size_t>(lca)];
            if (al >= 0 && static_cast<size_t>(al) < kMaxArtBits) {
                res.Set(static_cast<uint32_t>(al));
            }
        }
        return res;
    }

    [[nodiscard]] bool IsSeparatedByBlockedArts(int32_t u,
                                                int32_t v,
                                                const ArtBitMask& blocked_art_mask,
                                                bool check_endpoints = false) const noexcept {
        if (u < 0 || u >= num_nodes_ || v < 0 || v >= num_nodes_) return true;
        if (comp_id_[static_cast<size_t>(u)] != comp_id_[static_cast<size_t>(v)]) return true;
        if (u == v) {
            if (!check_endpoints) return false;
            const int32_t au = art_id_[static_cast<size_t>(u)];
            return (au >= 0 && static_cast<size_t>(au) < kMaxArtBits) &&
                   blocked_art_mask.Test(static_cast<uint32_t>(au));
        }
        const ArtBitMask req = check_endpoints ? MandatoryArtMaskInclusive(u, v)
                                               : MandatoryArtMask(u, v);
        return req.Intersects(blocked_art_mask);
    }

    [[nodiscard]] int32_t PendantTreeDist(int32_t u, int32_t v) const noexcept {
        if (u < 0 || u >= num_nodes_ || v < 0 || v >= num_nodes_) return -1;
        if (static_cast<size_t>(u) >= is_core_.size() || static_cast<size_t>(v) >= is_core_.size()) return -1;
        if (u == v) return 0;
        if (core_root_[static_cast<size_t>(u)] != core_root_[static_cast<size_t>(v)]) return -1;
        const int32_t lca = LcaBctUnchecked(u, v);
        const int32_t d = bct_depth_[static_cast<size_t>(u)] +
                          bct_depth_[static_cast<size_t>(v)] -
                          2 * bct_depth_[static_cast<size_t>(lca)];
        return d >> 1;
    }

    [[nodiscard]] bool SameComponent(int32_t u, int32_t v) const noexcept {
        if (u < 0 || u >= num_nodes_ || v < 0 || v >= num_nodes_) return false;
        return comp_id_[static_cast<size_t>(u)] == comp_id_[static_cast<size_t>(v)];
    }

    [[nodiscard]] int32_t NumNodes() const noexcept { return num_nodes_; }
    [[nodiscard]] int32_t NumEdges() const noexcept { return num_edges_; }
    [[nodiscard]] int32_t NumBcc() const noexcept { return num_bcc_; }
    [[nodiscard]] int32_t NumArticulations() const noexcept { return num_art_; }
    [[nodiscard]] int32_t NumComponents() const noexcept { return num_components_; }
    [[nodiscard]] int32_t NumBctNodes() const noexcept { return num_bct_nodes_; }
    [[nodiscard]] bool HasOverflowArtPoints() const noexcept { return static_cast<size_t>(num_art_) > kMaxArtBits; }

    [[nodiscard]] bool IsArticulation(int32_t u) const noexcept {
        return (u >= 0 && u < num_nodes_) && is_articulation_[static_cast<size_t>(u)] != 0u;
    }
    [[nodiscard]] int32_t ArtId(int32_t u) const noexcept {
        return (u >= 0 && u < num_nodes_) ? art_id_[static_cast<size_t>(u)] : -1;
    }
    [[nodiscard]] int32_t ArtVertex(int32_t aid) const noexcept {
        return (aid >= 0 && aid < num_art_) ? art_vertices_[static_cast<size_t>(aid)] : -1;
    }
    [[nodiscard]] int32_t CompId(int32_t u) const noexcept {
        return (u >= 0 && u < num_nodes_) ? comp_id_[static_cast<size_t>(u)] : -1;
    }
    [[nodiscard]] int32_t EdgeBcc(int32_t e) const noexcept {
        return (e >= 0 && e < num_edges_) ? edge_bcc_[static_cast<size_t>(e)] : -1;
    }
    [[nodiscard]] bool IsBridge(int32_t e) const noexcept {
        return (e >= 0 && e < num_edges_) && is_bridge_[static_cast<size_t>(e)] != 0u;
    }
    [[nodiscard]] int32_t VertexPrimaryBcc(int32_t u) const noexcept {
        return (u >= 0 && u < num_nodes_) ? vertex_primary_bcc_[static_cast<size_t>(u)] : -1;
    }
    [[nodiscard]] int32_t BctParent(int32_t x) const noexcept {
        return (x >= 0 && x < num_bct_nodes_) ? bct_parent_[static_cast<size_t>(x)] : -1;
    }
    [[nodiscard]] int32_t BctDepth(int32_t x) const noexcept {
        return (x >= 0 && x < num_bct_nodes_) ? bct_depth_[static_cast<size_t>(x)] : -1;
    }
    [[nodiscard]] bool IsCoreVertex(int32_t u) const noexcept {
        return u >= 0 && static_cast<size_t>(u) < is_core_.size() && is_core_[static_cast<size_t>(u)] != 0u;
    }
    [[nodiscard]] int32_t CoreRoot(int32_t u) const noexcept {
        return (u >= 0 && static_cast<size_t>(u) < is_core_.size()) ? core_root_[static_cast<size_t>(u)] : -1;
    }
    [[nodiscard]] int32_t PendantDist(int32_t u) const noexcept {
        return (u >= 0 && static_cast<size_t>(u) < is_core_.size()) ? pendant_dist_[static_cast<size_t>(u)] : -1;
    }
    [[nodiscard]] int32_t PendantParent(int32_t u) const noexcept {
        return (u >= 0 && static_cast<size_t>(u) < is_core_.size()) ? pendant_parent_[static_cast<size_t>(u)] : -1;
    }
    [[nodiscard]] int32_t CoreCount() const noexcept { return core_count_; }
    [[nodiscard]] int32_t PendantCount() const noexcept { return pendant_count_; }

    [[nodiscard]] const uint8_t* IsArticulationData() const noexcept { return is_articulation_.data(); }
    [[nodiscard]] const int32_t* ArtIdData() const noexcept { return art_id_.data(); }
    [[nodiscard]] const int32_t* EdgeBccData() const noexcept { return edge_bcc_.data(); }
    [[nodiscard]] const uint8_t* IsBridgeData() const noexcept { return is_bridge_.data(); }
    [[nodiscard]] const int32_t* VertexPrimaryBccData() const noexcept { return vertex_primary_bcc_.data(); }
    [[nodiscard]] const int32_t* BctParentData() const noexcept { return bct_parent_.data(); }
    [[nodiscard]] const int32_t* BctDepthData() const noexcept { return bct_depth_.data(); }
    [[nodiscard]] const uint8_t* IsCoreData() const noexcept { return is_core_.data(); }
    [[nodiscard]] const int32_t* CoreRootData() const noexcept { return core_root_.data(); }
    [[nodiscard]] const int32_t* PendantDistData() const noexcept { return pendant_dist_.data(); }

private:
    struct DfsFrame {
        int32_t u;
        int32_t next_edge;
        int32_t active_child;
        uint8_t skipped_parent;
    };

    struct EdgePair {
        int32_t u;
        int32_t v;
    };

    struct EulerFrame {
        int32_t node;
        int32_t next_child;
    };

    [[nodiscard]] int32_t LcaBctUnchecked(int32_t a, int32_t b) const noexcept {
        int32_t l = first_occ_[static_cast<size_t>(a)];
        int32_t r = first_occ_[static_cast<size_t>(b)];
        if (l > r) std::swap(l, r);
        const uint32_t len = static_cast<uint32_t>(r - l + 1);
        const uint32_t k   = detail::FloorLog2U32(len);
        const int32_t* row = rmq_st_.data() + static_cast<size_t>(k) * static_cast<size_t>(rmq_stride_);
        const int32_t x    = row[static_cast<size_t>(l)];
        const int32_t y    = row[static_cast<size_t>(r) - (size_t{1} << k) + 1u];
        return (bct_depth_[static_cast<size_t>(x)] <= bct_depth_[static_cast<size_t>(y)]) ? x : y;
    }

    void BuildBctEulerAndRmq() {
        num_bct_nodes_ = num_nodes_ + num_bcc_;
        const size_t nb = static_cast<size_t>(num_bct_nodes_);

        bct_parent_.assign(nb, -1);
        for (int32_t u = 0; u < num_nodes_; ++u) {
            const int32_t pb = parent_block_[static_cast<size_t>(u)];
            if (pb != -1) {
                bct_parent_[static_cast<size_t>(u)] = num_nodes_ + pb;
            }
        }
        for (int32_t b = 0; b < num_bcc_; ++b) {
            bct_parent_[static_cast<size_t>(num_nodes_ + b)] = block_parent_vertex_[static_cast<size_t>(b)];
        }

        bct_child_off_.assign(nb + 1u, 0);
        for (int32_t x = 0; x < num_bct_nodes_; ++x) {
            const int32_t p = bct_parent_[static_cast<size_t>(x)];
            if (p != -1) {
                ++bct_child_off_[static_cast<size_t>(p) + 1u];
            }
        }
        for (int32_t x = 0; x < num_bct_nodes_; ++x) {
            bct_child_off_[static_cast<size_t>(x) + 1u] += bct_child_off_[static_cast<size_t>(x)];
        }
        bct_child_dst_.resize(static_cast<size_t>(bct_child_off_[nb]));
        bct_child_cur_.assign(bct_child_off_.begin(), bct_child_off_.begin() + static_cast<ptrdiff_t>(nb));
        for (int32_t x = 0; x < num_bct_nodes_; ++x) {
            const int32_t p = bct_parent_[static_cast<size_t>(x)];
            if (p != -1) {
                const int32_t pos = bct_child_cur_[static_cast<size_t>(p)]++;
                bct_child_dst_[static_cast<size_t>(pos)] = x;
            }
        }

        bct_depth_.assign(nb, 0);
        root_art_mask_.assign(nb, ArtBitMask{});
        first_occ_.assign(nb, -1);
        euler_.clear();
        euler_stack_.clear();

        for (int32_t root = 0; root < num_bct_nodes_; ++root) {
            if (bct_parent_[static_cast<size_t>(root)] != -1) continue;

            bct_depth_[static_cast<size_t>(root)] = 0;
            ArtBitMask rmask{};
            if (root < num_nodes_) {
                const int32_t aid = art_id_[static_cast<size_t>(root)];
                if (aid >= 0 && static_cast<size_t>(aid) < kMaxArtBits) {
                    rmask.Set(static_cast<uint32_t>(aid));
                }
            }
            root_art_mask_[static_cast<size_t>(root)] = rmask;
            first_occ_[static_cast<size_t>(root)] = static_cast<int32_t>(euler_.size());
            euler_.push_back(root);
            euler_stack_.push_back(EulerFrame{root, bct_child_off_[static_cast<size_t>(root)]});

            while (!euler_stack_.empty()) {
                EulerFrame& top = euler_stack_.back();
                const int32_t u = top.node;
                const int32_t ce = bct_child_off_[static_cast<size_t>(u) + 1u];
                if (top.next_child < ce) {
                    const int32_t c = bct_child_dst_[static_cast<size_t>(top.next_child++)];
                    bct_depth_[static_cast<size_t>(c)] = bct_depth_[static_cast<size_t>(u)] + 1;
                    ArtBitMask cmask = root_art_mask_[static_cast<size_t>(u)];
                    if (c < num_nodes_) {
                        const int32_t aid = art_id_[static_cast<size_t>(c)];
                        if (aid >= 0 && static_cast<size_t>(aid) < kMaxArtBits) {
                            cmask.Set(static_cast<uint32_t>(aid));
                        }
                    }
                    root_art_mask_[static_cast<size_t>(c)] = cmask;
                    first_occ_[static_cast<size_t>(c)] = static_cast<int32_t>(euler_.size());
                    euler_.push_back(c);
                    euler_stack_.push_back(EulerFrame{c, bct_child_off_[static_cast<size_t>(c)]});
                } else {
                    euler_stack_.pop_back();
                    if (!euler_stack_.empty()) {
                        euler_.push_back(euler_stack_.back().node);
                    }
                }
            }
        }

        const uint32_t m = static_cast<uint32_t>(euler_.size());
        if (m == 0u) return;
        rmq_stride_ = m;
        rmq_levels_ = detail::FloorLog2U32(m) + 1u;
        rmq_st_.resize(static_cast<size_t>(rmq_levels_) * static_cast<size_t>(rmq_stride_));
        std::memcpy(rmq_st_.data(), euler_.data(), static_cast<size_t>(m) * sizeof(int32_t));

        for (uint32_t k = 1u; k < rmq_levels_; ++k) {
            const uint32_t half = 1u << (k - 1u);
            const uint32_t span = half << 1u;
            const int32_t* prev = rmq_st_.data() + static_cast<size_t>(k - 1u) * static_cast<size_t>(rmq_stride_);
            int32_t* curr       = rmq_st_.data() + static_cast<size_t>(k) * static_cast<size_t>(rmq_stride_);
            const uint32_t limit = m - span + 1u;
            for (uint32_t i = 0u; i < limit; ++i) {
                const int32_t x = prev[i];
                const int32_t y = prev[i + half];
                curr[i] = (bct_depth_[static_cast<size_t>(x)] <= bct_depth_[static_cast<size_t>(y)]) ? x : y;
            }
        }
    }

    template <typename DstT>
    static void PeelBridgePendantsCore(int32_t n,
                                       const int32_t* row_ptr,
                                       const DstT* col_idx,
                                       std::vector<int32_t>& deg,
                                       std::vector<int32_t>& queue,
                                       std::vector<int32_t>& order,
                                       uint8_t* out_is_core,
                                       int32_t* out_core_root,
                                       int32_t* out_pendant_dist,
                                       int32_t* out_pendant_parent,
                                       int32_t* out_core_count,
                                       int32_t* out_pendant_count) {
        const size_t un = static_cast<size_t>(n);
        deg.assign(un, 0);
        queue.clear();
        order.clear();

        for (int32_t u = 0; u < n; ++u) {
            out_is_core[u]        = 1u;
            out_core_root[u]      = u;
            out_pendant_dist[u]   = 0;
            out_pendant_parent[u] = -1;

            int32_t d = 0;
            const int32_t eb = row_ptr[u];
            const int32_t ee = row_ptr[u + 1];
            for (int32_t e = eb; e < ee; ++e) {
                const int32_t v = static_cast<int32_t>(col_idx[e]);
                if (v != u && v >= 0 && v < n) ++d;
            }
            deg[static_cast<size_t>(u)] = d;
            if (d == 1) queue.push_back(u);
        }

        size_t qh = 0u;
        while (qh < queue.size()) {
            const int32_t u = queue[qh++];
            if (deg[static_cast<size_t>(u)] != 1) continue;

            int32_t p = -1;
            const int32_t eb = row_ptr[u];
            const int32_t ee = row_ptr[u + 1];
            for (int32_t e = eb; e < ee; ++e) {
                const int32_t v = static_cast<int32_t>(col_idx[e]);
                if (v != u && v >= 0 && v < n && out_is_core[v] != 0u) {
                    p = v;
                    break;
                }
            }
            if (p == -1) continue;

            out_is_core[u]        = 0u;
            out_pendant_parent[u] = p;
            deg[static_cast<size_t>(u)] = 0;
            order.push_back(u);

            const int32_t nd = --deg[static_cast<size_t>(p)];
            if (nd == 1) queue.push_back(p);
        }

        for (size_t i = order.size(); i > 0u; --i) {
            const int32_t u = order[i - 1u];
            const int32_t p = out_pendant_parent[u];
            out_core_root[u]    = out_core_root[p];
            out_pendant_dist[u] = out_pendant_dist[p] + 1;
        }

        const int32_t p_cnt = static_cast<int32_t>(order.size());
        const int32_t c_cnt = n - p_cnt;
        if (out_core_count) *out_core_count = c_cnt;
        if (out_pendant_count) *out_pendant_count = p_cnt;
    }

    template <typename DstT>
    void BuildCoreTreeInternal(int32_t n, const int32_t* row_ptr, const DstT* col_idx) {
        if (n <= 0 || !row_ptr || row_ptr[n] < 0 || (row_ptr[n] > 0 && !col_idx)) {
            is_core_.clear();
            core_root_.clear();
            pendant_dist_.clear();
            pendant_parent_.clear();
            core_count_ = 0;
            pendant_count_ = 0;
            return;
        }
        const size_t un = static_cast<size_t>(n);
        is_core_.resize(un);
        core_root_.resize(un);
        pendant_dist_.resize(un);
        pendant_parent_.resize(un);
        PeelBridgePendantsCore(n, row_ptr, col_idx, peel_deg_, peel_queue_, peel_order_,
                               is_core_.data(), core_root_.data(), pendant_dist_.data(), pendant_parent_.data(),
                               &core_count_, &pendant_count_);
    }

    int32_t  num_nodes_      = 0;
    int32_t  num_edges_      = 0;
    int32_t  num_bcc_        = 0;
    int32_t  num_art_        = 0;
    int32_t  num_components_ = 0;
    int32_t  num_bct_nodes_  = 0;
    uint32_t rmq_levels_     = 0u;
    uint32_t rmq_stride_     = 0u;
    int32_t  core_count_     = 0;
    int32_t  pendant_count_  = 0;

    std::vector<uint8_t>    is_articulation_;
    std::vector<int32_t>    art_id_;
    std::vector<int32_t>    art_vertices_;
    std::vector<int32_t>    comp_id_;
    std::vector<int32_t>    vertex_primary_bcc_;
    std::vector<int32_t>    edge_bcc_;
    std::vector<uint8_t>    is_bridge_;

    std::vector<int32_t>    block_parent_vertex_;
    std::vector<int32_t>    block_edge_count_;
    std::vector<int32_t>    bct_parent_;
    std::vector<int32_t>    bct_depth_;
    std::vector<ArtBitMask> root_art_mask_;
    std::vector<int32_t>    first_occ_;
    std::vector<int32_t>    euler_;
    std::vector<int32_t>    rmq_st_;

    std::vector<uint8_t>    is_core_;
    std::vector<int32_t>    core_root_;
    std::vector<int32_t>    pendant_dist_;
    std::vector<int32_t>    pendant_parent_;

    std::vector<int32_t>    disc_;
    std::vector<int32_t>    low_;
    std::vector<int32_t>    dfs_parent_;
    std::vector<int32_t>    child_count_;
    std::vector<int32_t>    parent_block_;
    std::vector<DfsFrame>   dfs_stack_;
    std::vector<EdgePair>   edge_stack_;
    std::vector<int32_t>    bct_child_off_;
    std::vector<int32_t>    bct_child_dst_;
    std::vector<int32_t>    bct_child_cur_;
    std::vector<EulerFrame> euler_stack_;
    std::vector<int32_t>    peel_deg_;
    std::vector<int32_t>    peel_queue_;
    std::vector<int32_t>    peel_order_;
};

} // namespace algo_core

namespace eng::algo {
template <size_t kArtWords = 8u>
using BlockCutTree = ::algo_core::BlockCutTree<kArtWords>;
} // namespace eng::algo
