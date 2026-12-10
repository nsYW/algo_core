#pragma once

#include "cch_graph.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace algo_core {

class WitnessSpanningForest {
public:
    struct AdjEntry {
        int32_t to      = 0;
        int32_t mult    = 1;  // Multiplicity for parallel undirected edges
        uint8_t is_tree = 0u; // 1 = spanning-forest witness edge, 0 = non-tree edge
    };

    WitnessSpanningForest() noexcept = default;
    explicit WitnessSpanningForest(int32_t n) { Reset(n); }

    void Clear() noexcept {
        num_nodes_      = 0;
        num_components_ = 0;
        bfs_gen_        = 0u;
        adj_.clear();
        comp_id_.clear();
        comp_size_.clear();
        free_comp_ids_.clear();
        seen_gen_.clear();
        seen_side_.clear();
        q1_.clear();
        q2_.clear();
    }

    bool Reset(int32_t n) {
        Clear();
        if (n <= 0) return false;
        const size_t un = static_cast<size_t>(n);
        num_nodes_      = n;
        num_components_ = n;
        adj_.assign(un, {});
        comp_id_.resize(un);
        comp_size_.assign(un, 1);
        for (int32_t i = 0; i < n; ++i) {
            comp_id_[static_cast<size_t>(i)] = i;
        }
        seen_gen_.assign(un, 0u);
        seen_side_.assign(un, 0u);
        return true;
    }

    bool Build(int32_t n, const CchUndirectedEdge* edges, size_t m) {
        if (!Reset(n)) return false;
        if (m > 0u && !edges) {
            Clear();
            return false;
        }
        for (size_t i = 0u; i < m; ++i) {
            const int32_t u = edges[i].u;
            const int32_t v = edges[i].v;
            if (u < 0 || u >= n || v < 0 || v >= n || u == v) continue;
            AddEdge(u, v);
        }
        return true;
    }

    bool Build(int32_t n, const std::vector<CchUndirectedEdge>& edges) {
        return Build(n, edges.empty() ? nullptr : edges.data(), edges.size());
    }

    [[nodiscard]] int32_t NodeCount() const noexcept { return num_nodes_; }
    [[nodiscard]] int32_t ComponentCount() const noexcept { return num_components_; }

    [[nodiscard]] int32_t ComponentId(int32_t u) const noexcept {
        if (u < 0 || u >= num_nodes_) return -1;
        return comp_id_[static_cast<size_t>(u)];
    }

    [[nodiscard]] bool Connected(int32_t u, int32_t v) const noexcept {
        if (u < 0 || u >= num_nodes_ || v < 0 || v >= num_nodes_) return false;
        return comp_id_[static_cast<size_t>(u)] == comp_id_[static_cast<size_t>(v)];
    }

    bool AddEdge(int32_t u, int32_t v) {
        if (u < 0 || u >= num_nodes_ || v < 0 || v >= num_nodes_ || u == v) return false;

        auto& au = adj_[static_cast<size_t>(u)];
        for (AdjEntry& e : au) {
            if (e.to == v) {
                ++e.mult;
                for (AdjEntry& rev : adj_[static_cast<size_t>(v)]) {
                    if (rev.to == u) {
                        ++rev.mult;
                        break;
                    }
                }
                return true;
            }
        }

        const int32_t cu = comp_id_[static_cast<size_t>(u)];
        const int32_t cv = comp_id_[static_cast<size_t>(v)];
        if (cu == cv) {
            au.push_back(AdjEntry{v, 1, 0u});
            adj_[static_cast<size_t>(v)].push_back(AdjEntry{u, 1, 0u});
            return true;
        }

        int32_t small_root = u;
        int32_t small_comp = cu;
        int32_t large_comp = cv;
        if (comp_size_[static_cast<size_t>(cu)] > comp_size_[static_cast<size_t>(cv)]) {
            small_root = v;
            small_comp = cv;
            large_comp = cu;
        }

        const uint32_t gen = NextGen();
        q1_.clear();
        seen_gen_[static_cast<size_t>(small_root)] = gen;
        comp_id_[static_cast<size_t>(small_root)]  = large_comp;
        q1_.push_back(small_root);
        for (size_t qi = 0u; qi < q1_.size(); ++qi) {
            const int32_t x = q1_[qi];
            for (const AdjEntry& e : adj_[static_cast<size_t>(x)]) {
                if (e.is_tree != 0u && seen_gen_[static_cast<size_t>(e.to)] != gen) {
                    seen_gen_[static_cast<size_t>(e.to)] = gen;
                    comp_id_[static_cast<size_t>(e.to)]  = large_comp;
                    q1_.push_back(e.to);
                }
            }
        }

        comp_size_[static_cast<size_t>(large_comp)] += comp_size_[static_cast<size_t>(small_comp)];
        comp_size_[static_cast<size_t>(small_comp)] = 0;
        free_comp_ids_.push_back(small_comp);
        --num_components_;

        au.push_back(AdjEntry{v, 1, 1u});
        adj_[static_cast<size_t>(v)].push_back(AdjEntry{u, 1, 1u});
        return true;
    }

    // O(1) for non-tree edges; O(min(|T_u|, |T_v|)) interleaved bidirectional BFS on tree cuts.
    bool RemoveEdge(int32_t u, int32_t v) {
        if (u < 0 || u >= num_nodes_ || v < 0 || v >= num_nodes_ || u == v) return false;

        auto&  au     = adj_[static_cast<size_t>(u)];
        size_t idx_u  = au.size();
        for (size_t i = 0u; i < au.size(); ++i) {
            if (au[i].to == v) {
                idx_u = i;
                break;
            }
        }
        if (idx_u == au.size()) return false;

        auto&  av    = adj_[static_cast<size_t>(v)];
        size_t idx_v = av.size();
        for (size_t i = 0u; i < av.size(); ++i) {
            if (av[i].to == u) {
                idx_v = i;
                break;
            }
        }
        if (idx_v == av.size()) return false;

        if (au[idx_u].mult > 1) {
            --au[idx_u].mult;
            --av[idx_v].mult;
            return true;
        }

        const bool was_tree = (au[idx_u].is_tree != 0u);
        au[idx_u]           = au.back();
        au.pop_back();
        av[idx_v]           = av.back();
        av.pop_back();

        if (!was_tree) return true;

        const uint32_t gen = NextGen();
        q1_.clear();
        q2_.clear();

        seen_gen_[static_cast<size_t>(u)]  = gen;
        seen_side_[static_cast<size_t>(u)] = 1u;
        q1_.push_back(u);

        seen_gen_[static_cast<size_t>(v)]  = gen;
        seen_side_[static_cast<size_t>(v)] = 2u;
        q2_.push_back(v);

        size_t head1 = 0u;
        size_t head2 = 0u;

        auto promote_edge = [&](int32_t a, int32_t b) {
            for (AdjEntry& e : adj_[static_cast<size_t>(a)]) {
                if (e.to == b) {
                    e.is_tree = 1u;
                    break;
                }
            }
            for (AdjEntry& e : adj_[static_cast<size_t>(b)]) {
                if (e.to == a) {
                    e.is_tree = 1u;
                    break;
                }
            }
        };

        while (head1 < q1_.size() && head2 < q2_.size()) {
            {
                const int32_t x = q1_[head1++];
                for (const AdjEntry& e : adj_[static_cast<size_t>(x)]) {
                    const int32_t y = e.to;
                    if (e.is_tree != 0u) {
                        if (seen_gen_[static_cast<size_t>(y)] != gen) {
                            seen_gen_[static_cast<size_t>(y)]  = gen;
                            seen_side_[static_cast<size_t>(y)] = 1u;
                            q1_.push_back(y);
                        }
                    } else if (seen_gen_[static_cast<size_t>(y)] == gen &&
                               seen_side_[static_cast<size_t>(y)] == 2u) {
                        promote_edge(x, y);
                        return true;
                    }
                }
            }
            if (head1 == q1_.size()) break;

            {
                const int32_t x = q2_[head2++];
                for (const AdjEntry& e : adj_[static_cast<size_t>(x)]) {
                    const int32_t y = e.to;
                    if (e.is_tree != 0u) {
                        if (seen_gen_[static_cast<size_t>(y)] != gen) {
                            seen_gen_[static_cast<size_t>(y)]  = gen;
                            seen_side_[static_cast<size_t>(y)] = 2u;
                            q2_.push_back(y);
                        }
                    } else if (seen_gen_[static_cast<size_t>(y)] == gen &&
                               seen_side_[static_cast<size_t>(y)] == 1u) {
                        promote_edge(x, y);
                        return true;
                    }
                }
            }
        }

        // The exhausted queue enumerated the entire smaller subtree.
        const bool                  side1_done = (head1 == q1_.size());
        const uint8_t               small_side = side1_done ? 1u : 2u;
        const std::vector<int32_t>& small_vec  = side1_done ? q1_ : q2_;

        for (int32_t x : small_vec) {
            for (const AdjEntry& e : adj_[static_cast<size_t>(x)]) {
                if (e.is_tree != 0u) continue;
                const int32_t y = e.to;
                if (seen_gen_[static_cast<size_t>(y)] != gen ||
                    seen_side_[static_cast<size_t>(y)] != small_side) {
                    promote_edge(x, y);
                    return true;
                }
            }
        }

        const int32_t old_comp = comp_id_[static_cast<size_t>(small_vec[0])];
        int32_t       new_comp = 0;
        if (!free_comp_ids_.empty()) {
            new_comp = free_comp_ids_.back();
            free_comp_ids_.pop_back();
        } else {
            new_comp = static_cast<int32_t>(comp_size_.size());
            comp_size_.push_back(0);
        }

        const int32_t small_sz = static_cast<int32_t>(small_vec.size());
        for (int32_t x : small_vec) {
            comp_id_[static_cast<size_t>(x)] = new_comp;
        }
        comp_size_[static_cast<size_t>(old_comp)] -= small_sz;
        comp_size_[static_cast<size_t>(new_comp)]  = small_sz;
        ++num_components_;
        return true;
    }

private:
    uint32_t NextGen() noexcept {
        ++bfs_gen_;
        if (bfs_gen_ == 0u) {
            std::fill(seen_gen_.begin(), seen_gen_.end(), 0u);
            bfs_gen_ = 1u;
        }
        return bfs_gen_;
    }

    int32_t                             num_nodes_      = 0;
    int32_t                             num_components_ = 0;
    uint32_t                            bfs_gen_        = 0u;
    std::vector<std::vector<AdjEntry>>  adj_;
    std::vector<int32_t>                comp_id_;
    std::vector<int32_t>                comp_size_;
    std::vector<int32_t>                free_comp_ids_;
    std::vector<uint32_t>               seen_gen_;
    std::vector<uint8_t>                seen_side_;
    std::vector<int32_t>                q1_;
    std::vector<int32_t>                q2_;
};

} // namespace algo_core

namespace eng::algo {
using ::algo_core::WitnessSpanningForest;
} // namespace eng::algo
