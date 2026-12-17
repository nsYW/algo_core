#pragma once

#include "flat_dary_heap.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <emmintrin.h>
#include <vector>

namespace algo_core {

struct CchUndirectedEdge {
    int32_t u = 0;
    int32_t v = 0;
};

struct CchEdgeDelta {
    size_t  orig_edge_idx = 0u;
    int64_t new_weight    = 0LL;
};

// Reusable O(visited) scratch workspace for zero-priority-queue elimination-tree queries.
struct CchQueryScratch {
    static constexpr int64_t kInf = (1LL << 60);

    std::vector<int64_t> dist_f;
    std::vector<int64_t> dist_b;
    std::vector<int32_t> visited_f;
    std::vector<int32_t> visited_b;

    void Prepare(int32_t num_nodes) {
        if (num_nodes <= 0) return;
        const size_t n = static_cast<size_t>(num_nodes);
        if (dist_f.size() < n) {
            dist_f.assign(n, kInf);
            dist_b.assign(n, kInf);
            visited_f.clear();
            visited_b.clear();
        }
    }

    void Reset() noexcept {
        for (int32_t v : visited_f) {
            dist_f[static_cast<size_t>(v)] = kInf;
        }
        for (int32_t v : visited_b) {
            dist_b[static_cast<size_t>(v)] = kInf;
        }
        visited_f.clear();
        visited_b.clear();
    }
};

// Metric-independent CCH topology built from an undirected graph.
struct CchHierarchy {
    static constexpr int64_t kInf = (1LL << 60);

    int32_t              num_nodes      = 0;
    size_t               num_orig_edges = 0u;
    std::vector<int32_t> rank;            // rank[orig_u] in [0, num_nodes)
    std::vector<int32_t> order;           // order[r] = orig_u
    std::vector<int32_t> parent;          // Elimination tree parent[r], or -1 at root
    std::vector<int32_t> up_head;         // [num_nodes + 1]
    std::vector<int32_t> up_src;          // [num_up_edges]: lower-rank endpoint of edge e
    std::vector<int32_t> up_target;       // [num_up_edges]: higher-rank endpoint (sorted ascending per node)
    std::vector<int32_t> down_head;       // [num_nodes + 1]
    std::vector<int32_t> down_src;        // [num_up_edges]: lower-rank neighbor (sorted ascending per node)
    std::vector<int32_t> down_up_edge;    // [num_up_edges]: matching index into up_target/up_weight
    std::vector<int32_t> orig_to_up_edge; // [num_orig_edges]: CCH up-edge index, or -1 if ignored
    std::vector<int32_t> up_orig_head;    // [num_up_edges + 1]
    std::vector<size_t>  up_orig_edges;   // CSR of original edge indices mapping to each CCH up-edge

    void Clear() noexcept {
        num_nodes      = 0;
        num_orig_edges = 0u;
        rank.clear();
        order.clear();
        parent.clear();
        up_head.clear();
        up_src.clear();
        up_target.clear();
        down_head.clear();
        down_src.clear();
        down_up_edge.clear();
        orig_to_up_edge.clear();
        up_orig_head.clear();
        up_orig_edges.clear();
    }

    [[nodiscard]] bool Valid() const noexcept { return num_nodes > 0 && static_cast<int32_t>(parent.size()) == num_nodes; }
    [[nodiscard]] size_t UpEdgeCount() const noexcept { return up_target.size(); }

    bool BuildFromUndirectedGraph(int32_t n,
                                  const CchUndirectedEdge* edges,
                                  size_t edge_count,
                                  const std::vector<int32_t>* custom_order = nullptr) {
        Clear();
        if (n <= 0) return false;
        if (edge_count > 0u && !edges) return false;
        if (custom_order && static_cast<int32_t>(custom_order->size()) != n) return false;

        num_nodes      = n;
        num_orig_edges = edge_count;
        const size_t un = static_cast<size_t>(n);

        std::vector<std::vector<int32_t>> cur_adj(un);
        for (size_t i = 0u; i < edge_count; ++i) {
            const int32_t u = edges[i].u;
            const int32_t v = edges[i].v;
            if (u < 0 || u >= n || v < 0 || v >= n || u == v) continue;
            cur_adj[static_cast<size_t>(u)].push_back(v);
            cur_adj[static_cast<size_t>(v)].push_back(u);
        }
        for (size_t u = 0u; u < un; ++u) {
            auto& a = cur_adj[u];
            std::sort(a.begin(), a.end());
            a.erase(std::unique(a.begin(), a.end()), a.end());
        }

        rank.assign(un, -1);
        order.assign(un, -1);
        std::vector<uint8_t> active(un, 1u);
        std::vector<std::vector<int32_t>> up_orig_nbrs(un);
        std::vector<uint32_t> seen_mark(un, 0u);
        uint32_t mark_gen = 0u;

        auto contract_vertex = [&](int32_t x, int32_t r) {
            rank[static_cast<size_t>(x)]  = r;
            order[static_cast<size_t>(r)] = x;
            active[static_cast<size_t>(x)] = 0u;

            auto& nx = cur_adj[static_cast<size_t>(x)];
            size_t write = 0u;
            for (size_t i = 0u; i < nx.size(); ++i) {
                const int32_t nb = nx[i];
                if (active[static_cast<size_t>(nb)] != 0u) {
                    nx[write++] = nb;
                }
            }
            nx.resize(write);
            up_orig_nbrs[static_cast<size_t>(x)] = nx;

            for (size_t i = 0u; i < nx.size(); ++i) {
                const int32_t a = nx[i];
                auto& na = cur_adj[static_cast<size_t>(a)];
                if (++mark_gen == 0u) {
                    std::fill(seen_mark.begin(), seen_mark.end(), 0u);
                    mark_gen = 1u;
                }
                seen_mark[static_cast<size_t>(a)] = mark_gen;
                size_t aw = 0u;
                for (size_t k = 0u; k < na.size(); ++k) {
                    const int32_t w = na[k];
                    if (active[static_cast<size_t>(w)] != 0u && seen_mark[static_cast<size_t>(w)] != mark_gen) {
                        seen_mark[static_cast<size_t>(w)] = mark_gen;
                        na[aw++] = w;
                    }
                }
                na.resize(aw);
                for (size_t j = 0u; j < nx.size(); ++j) {
                    const int32_t b = nx[j];
                    if (seen_mark[static_cast<size_t>(b)] != mark_gen) {
                        seen_mark[static_cast<size_t>(b)] = mark_gen;
                        na.push_back(b);
                    }
                }
            }
            nx.clear();
            nx.shrink_to_fit();
        };

        if (custom_order) {
            std::vector<uint8_t> seen(un, 0u);
            for (int32_t r = 0; r < n; ++r) {
                const int32_t x = (*custom_order)[static_cast<size_t>(r)];
                if (x < 0 || x >= n || seen[static_cast<size_t>(x)] != 0u) {
                    Clear();
                    return false;
                }
                seen[static_cast<size_t>(x)] = 1u;
            }
            for (int32_t r = 0; r < n; ++r) {
                contract_vertex((*custom_order)[static_cast<size_t>(r)], r);
            }
        } else {
            eng::algo::FlatDaryHeap<uint64_t, int32_t, 4> heap(un * 2u + 16u);
            for (int32_t u = 0; u < n; ++u) {
                const uint64_t key = (static_cast<uint64_t>(cur_adj[static_cast<size_t>(u)].size()) << 32) |
                                     static_cast<uint64_t>(static_cast<uint32_t>(u));
                heap.Push(key, u);
            }

            int32_t cur_rank = 0;
            while (!heap.Empty()) {
                const auto top = heap.Pop();
                const int32_t x = top.val;
                if (active[static_cast<size_t>(x)] == 0u) continue;

                // Lazy compaction: verify true active degree before contracting.
                auto& nx = cur_adj[static_cast<size_t>(x)];
                size_t write = 0u;
                for (size_t i = 0u; i < nx.size(); ++i) {
                    const int32_t nb = nx[i];
                    if (active[static_cast<size_t>(nb)] != 0u) {
                        nx[write++] = nb;
                    }
                }
                nx.resize(write);

                const uint64_t true_deg = static_cast<uint64_t>(nx.size());
                const uint64_t popped_deg = top.key >> 32;
                if (true_deg != popped_deg) {
                    const uint64_t nkey = (true_deg << 32) | static_cast<uint64_t>(static_cast<uint32_t>(x));
                    heap.Push(nkey, x);
                    continue;
                }

                contract_vertex(x, cur_rank++);

                // Push updated degrees for neighbors affected by x's elimination.
                for (int32_t a : up_orig_nbrs[static_cast<size_t>(x)]) {
                    const uint64_t a_deg = static_cast<uint64_t>(cur_adj[static_cast<size_t>(a)].size());
                    const uint64_t akey  = (a_deg << 32) | static_cast<uint64_t>(static_cast<uint32_t>(a));
                    heap.Push(akey, a);
                }
            }
        }

        up_head.assign(un + 1u, 0);
        parent.assign(un, -1);
        std::vector<int32_t> tmp_nbrs;
        for (int32_t r = 0; r < n; ++r) {
            up_head[static_cast<size_t>(r)] = static_cast<int32_t>(up_target.size());
            const int32_t orig_u = order[static_cast<size_t>(r)];
            const auto& nbrs = up_orig_nbrs[static_cast<size_t>(orig_u)];
            tmp_nbrs.clear();
            tmp_nbrs.reserve(nbrs.size());
            for (int32_t orig_v : nbrs) {
                const int32_t rv = rank[static_cast<size_t>(orig_v)];
                if (rv > r) tmp_nbrs.push_back(rv);
            }
            std::sort(tmp_nbrs.begin(), tmp_nbrs.end());
            tmp_nbrs.erase(std::unique(tmp_nbrs.begin(), tmp_nbrs.end()), tmp_nbrs.end());
            if (!tmp_nbrs.empty()) {
                parent[static_cast<size_t>(r)] = tmp_nbrs[0];
                for (int32_t rv : tmp_nbrs) {
                    up_src.push_back(r);
                    up_target.push_back(rv);
                }
            }
        }
        up_head[un] = static_cast<int32_t>(up_target.size());

        const size_t num_up = up_target.size();
        std::vector<int32_t> down_deg(un, 0);
        for (size_t e = 0u; e < num_up; ++e) {
            ++down_deg[static_cast<size_t>(up_target[e])];
        }
        down_head.assign(un + 1u, 0);
        for (size_t i = 0u; i < un; ++i) {
            down_head[i + 1u] = down_head[i] + down_deg[i];
        }
        down_src.resize(num_up);
        down_up_edge.resize(num_up);
        std::vector<int32_t> down_cur = down_head;
        for (int32_t r = 0; r < n; ++r) {
            const int32_t eb = up_head[static_cast<size_t>(r)];
            const int32_t ee = up_head[static_cast<size_t>(r) + 1u];
            for (int32_t e = eb; e < ee; ++e) {
                const int32_t w = up_target[static_cast<size_t>(e)];
                const int32_t pos = down_cur[static_cast<size_t>(w)]++;
                down_src[static_cast<size_t>(pos)]     = r;
                down_up_edge[static_cast<size_t>(pos)] = e;
            }
        }

        orig_to_up_edge.assign(edge_count, -1);
        std::vector<int32_t> up_orig_cnt(num_up, 0);
        for (size_t i = 0u; i < edge_count; ++i) {
            const int32_t u = edges[i].u;
            const int32_t v = edges[i].v;
            if (u < 0 || u >= n || v < 0 || v >= n || u == v) continue;
            const int32_t ru = rank[static_cast<size_t>(u)];
            const int32_t rv = rank[static_cast<size_t>(v)];
            const int32_t lo = (ru < rv) ? ru : rv;
            const int32_t hi = (ru < rv) ? rv : ru;
            const int32_t eb = up_head[static_cast<size_t>(lo)];
            const int32_t ee = up_head[static_cast<size_t>(lo) + 1u];
            const auto it = std::lower_bound(up_target.begin() + eb, up_target.begin() + ee, hi);
            if (it != up_target.begin() + ee && *it == hi) {
                const int32_t e_idx = static_cast<int32_t>(it - up_target.begin());
                orig_to_up_edge[i] = e_idx;
                ++up_orig_cnt[static_cast<size_t>(e_idx)];
            }
        }
        up_orig_head.assign(num_up + 1u, 0);
        for (size_t e = 0u; e < num_up; ++e) {
            up_orig_head[e + 1u] = up_orig_head[e] + up_orig_cnt[e];
        }
        up_orig_edges.resize(static_cast<size_t>(up_orig_head[num_up]));
        std::vector<int32_t> uo_cur = up_orig_head;
        for (size_t i = 0u; i < edge_count; ++i) {
            const int32_t e_idx = orig_to_up_edge[i];
            if (e_idx >= 0) {
                const int32_t pos = uo_cur[static_cast<size_t>(e_idx)]++;
                up_orig_edges[static_cast<size_t>(pos)] = i;
            }
        }
        return true;
    }

    bool BuildFromUndirectedGraph(int32_t n, const std::vector<CchUndirectedEdge>& edges) {
        return BuildFromUndirectedGraph(n, edges.empty() ? nullptr : edges.data(), edges.size(), nullptr);
    }

    bool BuildFromUndirectedGraph(int32_t n,
                                  const std::vector<CchUndirectedEdge>& edges,
                                  const std::vector<int32_t>& custom_order) {
        return BuildFromUndirectedGraph(n, edges.empty() ? nullptr : edges.data(), edges.size(), &custom_order);
    }

    bool BuildFromUndirectedGraphWithOrder(int32_t n,
                                           const std::vector<CchUndirectedEdge>& edges,
                                           const std::vector<int32_t>& custom_order) {
        return BuildFromUndirectedGraph(n, edges.empty() ? nullptr : edges.data(), edges.size(), &custom_order);
    }

    bool BuildFromUndirectedGraphWithOrder(int32_t n,
                                           const CchUndirectedEdge* edges,
                                           size_t edge_count,
                                           const std::vector<int32_t>& custom_order) {
        return BuildFromUndirectedGraph(n, edges, edge_count, &custom_order);
    }

    [[nodiscard]] int32_t EliminationTreeHeight() const noexcept {
        if (!Valid()) return 0;
        const size_t n = static_cast<size_t>(num_nodes);
        std::vector<int32_t> depth(n, 0);
        int32_t max_depth = 0;
        for (int32_t r = num_nodes - 1; r >= 0; --r) {
            const int32_t p = parent[static_cast<size_t>(r)];
            const int32_t d = (p >= 0) ? (depth[static_cast<size_t>(p)] + 1) : 1;
            depth[static_cast<size_t>(r)] = d;
            if (d > max_depth) max_depth = d;
        }
        return max_depth;
    }
};

// Metric overlay bound to a CchHierarchy supporting fast full Customize(),
// exact incremental CustomizeEdgeDelta(), and zero-PQ elimination-tree Query().
class CchMetric {
public:
    static constexpr int64_t kInf = CchHierarchy::kInf;

    CchMetric() noexcept = default;
    explicit CchMetric(const CchHierarchy& hier) noexcept : hier_(&hier) {}

    void Bind(const CchHierarchy& hier) noexcept {
        hier_                   = &hier;
        customized_             = false;
        perf_valid_             = false;
        perf_strictly_positive_ = false;
        orig_weights_.clear();
        base_weight_.clear();
        up_weight_.clear();
        perf_weight_.clear();
        edge_pruned_.clear();
        pruned_up_head_.clear();
        pruned_up_target_.clear();
        pruned_up_weight_.clear();
    }

    [[nodiscard]] bool IsCustomized() const noexcept { return customized_ && hier_ && hier_->Valid(); }
    [[nodiscard]] bool IsPerfect() const noexcept { return IsCustomized() && perf_valid_; }
    [[nodiscard]] const std::vector<int64_t>& UpWeights() const noexcept { return up_weight_; }
    [[nodiscard]] const std::vector<int64_t>& PerfWeights() const noexcept { return perf_weight_; }
    [[nodiscard]] size_t PrunedUpEdgeCount() const noexcept {
        return perf_valid_ ? pruned_up_target_.size() : (hier_ ? hier_->up_target.size() : 0u);
    }

    // Bottom-up basic CCH customization with lower-triangle relaxation.
    // All edge weights must be non-negative; values >= kInf represent blocked edges.
    bool Customize(const int64_t* edge_weights, size_t count) {
        customized_ = false;
        perf_valid_ = false;
        if (!hier_ || !hier_->Valid()) return false;
        if (count != hier_->num_orig_edges) return false;
        if (count > 0u && !edge_weights) return false;

        orig_weights_.resize(count);
        for (size_t i = 0u; i < count; ++i) {
            if (edge_weights[i] < 0LL) return false;
            orig_weights_[i] = (edge_weights[i] >= kInf) ? kInf : edge_weights[i];
        }

        const size_t num_up = hier_->up_target.size();
        base_weight_.assign(num_up, kInf);
        for (size_t e = 0u; e < num_up; ++e) {
            const int32_t ob = hier_->up_orig_head[e];
            const int32_t oe = hier_->up_orig_head[e + 1u];
            int64_t w = kInf;
            for (int32_t idx = ob; idx < oe; ++idx) {
                const int64_t cw = orig_weights_[hier_->up_orig_edges[static_cast<size_t>(idx)]];
                if (cw < w) w = cw;
            }
            base_weight_[e] = w;
        }
        up_weight_ = base_weight_;

        // Bottom-up lower-triangle relaxation: for every lower triangle (x, y, z) with x < y < z,
        // w(y, z) = min(w(y, z), w(x, y) + w(x, z)).
        const int32_t n = hier_->num_nodes;
        std::vector<int32_t> edge_from_x(static_cast<size_t>(n), -1);
        const int32_t* const up_head   = hier_->up_head.data();
        const int32_t* const up_target = hier_->up_target.data();
        int64_t* const up_w            = up_weight_.data();

        for (int32_t x = 0; x < n; ++x) {
            const int32_t xb = up_head[x];
            const int32_t xe = up_head[x + 1];
            if (xe - xb < 2) continue;

            for (int32_t e_xz = xb; e_xz < xe; ++e_xz) {
                edge_from_x[static_cast<size_t>(up_target[e_xz])] = e_xz;
            }
            for (int32_t e_xy = xb; e_xy < xe; ++e_xy) {
                const int64_t w_xy = up_w[e_xy];
                if (w_xy >= kInf) continue;
                const int32_t y  = up_target[e_xy];
                const int32_t yb = up_head[y];
                const int32_t ye = up_head[y + 1];
                for (int32_t e_yz = yb; e_yz < ye; ++e_yz) {
                    const int32_t z    = up_target[e_yz];
                    const int32_t e_xz = edge_from_x[static_cast<size_t>(z)];
                    if (e_xz >= 0) {
                        const int64_t w_xz = up_w[e_xz];
                        if (w_xz < kInf) {
                            const int64_t cand = w_xy + w_xz;
                            if (cand < up_w[e_yz]) {
                                up_w[e_yz] = cand;
                            }
                        }
                    }
                }
            }
            for (int32_t e_xz = xb; e_xz < xe; ++e_xz) {
                edge_from_x[static_cast<size_t>(up_target[e_xz])] = -1;
            }
        }

        customized_ = true;
        return true;
    }

    bool Customize(const std::vector<int64_t>& edge_weights) {
        return Customize(edge_weights.empty() ? nullptr : edge_weights.data(), edge_weights.size());
    }

    // Exact incremental customization after changing one original undirected edge weight.
    // Handles both weight decreases and weight increases in topological order of affected upper triangles,
    // remaining 100% bit-identical to full Customize().
    bool CustomizeEdgeDelta(size_t orig_edge_idx, int64_t new_weight) {
        if (!IsCustomized() || orig_edge_idx >= hier_->num_orig_edges || new_weight < 0LL) {
            return false;
        }
        const int64_t clamped = (new_weight >= kInf) ? kInf : new_weight;
        if (orig_weights_[orig_edge_idx] == clamped) return true;
        orig_weights_[orig_edge_idx] = clamped;
        perf_valid_ = false;

        const int32_t e0 = hier_->orig_to_up_edge[orig_edge_idx];
        if (e0 < 0) return true; // Self-loop or ignored edge

        // Recompute base weight for CCH arc e0 (handles parallel original edges).
        const int32_t ob = hier_->up_orig_head[static_cast<size_t>(e0)];
        const int32_t oe = hier_->up_orig_head[static_cast<size_t>(e0) + 1u];
        int64_t new_base = kInf;
        for (int32_t idx = ob; idx < oe; ++idx) {
            const int64_t cw = orig_weights_[hier_->up_orig_edges[static_cast<size_t>(idx)]];
            if (cw < new_base) new_base = cw;
        }
        const int64_t old_base = base_weight_[static_cast<size_t>(e0)];
        base_weight_[static_cast<size_t>(e0)] = new_base;

        // Fast exit: if base increased but current customized weight was strictly smaller
        // than old_base (dominated by a lower triangle), nothing can change.
        if (new_base >= old_base && up_weight_[static_cast<size_t>(e0)] < old_base) {
            return true;
        }

        // Propagate affected edges in strict topological order of (low_rank, high_rank).
        eng::algo::FlatDaryHeap<uint64_t, int32_t, 4> dirty(64u);
        auto push_edge = [&](int32_t e_idx) {
            const uint64_t lo = static_cast<uint64_t>(static_cast<uint32_t>(hier_->up_src[static_cast<size_t>(e_idx)]));
            const uint64_t hi = static_cast<uint64_t>(static_cast<uint32_t>(hier_->up_target[static_cast<size_t>(e_idx)]));
            dirty.Push((lo << 32) | hi, e_idx);
        };
        push_edge(e0);

        const int32_t* const up_head      = hier_->up_head.data();
        const int32_t* const up_target    = hier_->up_target.data();
        const int32_t* const down_head    = hier_->down_head.data();
        const int32_t* const down_src     = hier_->down_src.data();
        const int32_t* const down_up_edge = hier_->down_up_edge.data();
        int64_t* const up_w               = up_weight_.data();

#ifndef NDEBUG
        uint64_t prev_key = 0ULL;
        bool     has_prev = false;
#endif
        int32_t last_e = -1;
        while (!dirty.Empty()) {
            const auto popped = dirty.Pop();
#ifndef NDEBUG
            assert(!has_prev || popped.key >= prev_key);
            prev_key = popped.key;
            has_prev = true;
#endif
            const int32_t e = popped.val;
            if (e == last_e) continue;
            last_e = e;

            const int32_t y = hier_->up_src[static_cast<size_t>(e)];
            const int32_t z = up_target[e];

            // Recompute exact weight of (y, z) from base_weight[e] and all lower triangles (x, y, z).
            int64_t best = base_weight_[static_cast<size_t>(e)];
            int32_t dy = down_head[y];
            const int32_t dy_end = down_head[y + 1];
            int32_t dz = down_head[z];
            const int32_t dz_end = down_head[z + 1];
            while (dy < dy_end && dz < dz_end) {
                const int32_t xy = down_src[dy];
                const int32_t xz = down_src[dz];
                if (xy < xz) {
                    ++dy;
                } else if (xy > xz) {
                    ++dz;
                } else {
                    const int64_t w1 = up_w[down_up_edge[dy]];
                    const int64_t w2 = up_w[down_up_edge[dz]];
                    if (w1 < kInf && w2 < kInf) {
                        const int64_t cand = w1 + w2;
                        if (cand < best) best = cand;
                    }
                    ++dy;
                    ++dz;
                }
            }

            if (best == up_w[e]) continue;
            up_w[e] = best;

            // (a) Upper triangles (y, z, c) with c > z: relax top edge (z, c).
            int32_t iy = e + 1;
            const int32_t iy_end = up_head[y + 1];
            int32_t iz = up_head[z];
            const int32_t iz_end = up_head[z + 1];
            while (iy < iy_end && iz < iz_end) {
                const int32_t cy = up_target[iy];
                const int32_t cz = up_target[iz];
                if (cy < cz) {
                    ++iy;
                } else if (cy > cz) {
                    ++iz;
                } else {
                    push_edge(iz);
                    ++iy;
                    ++iz;
                }
            }

            // (b) Upper triangles (y, w, z) with y < w < z: relax top edge (w, z).
            int32_t wy = up_head[y];
            int32_t wz = down_head[z];
            const int32_t wz_end = down_head[z + 1];
            while (wy < e && wz < wz_end) {
                const int32_t ty = up_target[wy];
                const int32_t sz = down_src[wz];
                if (ty < sz) {
                    ++wy;
                } else if (ty > sz) {
                    ++wz;
                } else {
                    push_edge(down_up_edge[wz]);
                    ++wy;
                    ++wz;
                }
            }
        }
        return true;
    }

    // Top-down Perfect Witness Customization; preserves parent[] topology.
    // Strict < pruning prevents zero-weight cycles unless strictly_positive_weights is true.
    bool CustomizePerfect(bool strictly_positive_weights = false) {
        if (!IsCustomized()) return false;

        const int32_t n      = hier_->num_nodes;
        const size_t  num_up = hier_->up_target.size();
        perf_weight_         = up_weight_;
        edge_pruned_.assign(num_up, 0u);

        std::vector<int32_t> edge_from_x(static_cast<size_t>(n), -1);
        const int32_t* const up_head   = hier_->up_head.data();
        const int32_t* const up_target = hier_->up_target.data();
        const int64_t* const up_w      = up_weight_.data();
        int64_t* const       perf_w    = perf_weight_.data();
        uint8_t* const       pruned    = edge_pruned_.data();

        for (int32_t x = n - 1; x >= 0; --x) {
            const int32_t xb = up_head[x];
            const int32_t xe = up_head[x + 1];
            for (int32_t e = xb; e < xe; ++e) {
                if (up_w[e] >= kInf) {
                    pruned[e] = 1u;
                }
            }
            if (xe - xb < 2) continue;

            for (int32_t e_xz = xb; e_xz < xe; ++e_xz) {
                edge_from_x[static_cast<size_t>(up_target[e_xz])] = e_xz;
            }

            // Every triangle (x, y, z) with x < y < z has (y, z) in N+(y) with y > x
            // so perf_w[e_yz] is already finalized. Reads of up_w[xb..xe) are frozen.
            for (int32_t e_xy = xb; e_xy < xe; ++e_xy) {
                const int32_t y    = up_target[e_xy];
                const int64_t w_xy = up_w[e_xy];
                const int32_t yb   = up_head[y];
                const int32_t ye   = up_head[y + 1];
                for (int32_t e_yz = yb; e_yz < ye; ++e_yz) {
                    const int32_t z    = up_target[e_yz];
                    const int32_t e_xz = edge_from_x[static_cast<size_t>(z)];
                    if (e_xz < 0) continue;

                    const int64_t w_yz = perf_w[e_yz];
                    if (w_yz >= kInf) continue;

                    // Upper triangle witness for (x, y) via (x, z) + (y, z).
                    const int64_t w_xz = up_w[e_xz];
                    if (w_xz < kInf) {
                        const int64_t cand_xy = w_xz + w_yz;
                        if (cand_xy < perf_w[e_xy]) {
                            perf_w[e_xy] = cand_xy;
                        }
                        if (cand_xy < w_xy) {
                            pruned[e_xy] = 1u;
                        } else if (strictly_positive_weights && cand_xy <= w_xy && w_xz > 0LL && w_yz > 0LL) {
                            pruned[e_xy] = 1u;
                        }
                    }

                    // Intermediate triangle witness for (x, z) via (x, y) + (y, z).
                    if (w_xy < kInf) {
                        const int64_t cand_xz = w_xy + w_yz;
                        if (cand_xz < perf_w[e_xz]) {
                            perf_w[e_xz] = cand_xz;
                        }
                        if (cand_xz < w_xz) {
                            pruned[e_xz] = 1u;
                        } else if (strictly_positive_weights && cand_xz <= w_xz && w_xy > 0LL && w_yz > 0LL) {
                            pruned[e_xz] = 1u;
                        }
                    }
                }
            }

            for (int32_t e_xz = xb; e_xz < xe; ++e_xz) {
                edge_from_x[static_cast<size_t>(up_target[e_xz])] = -1;
            }
        }

        RebuildPrunedCsr();
        perf_strictly_positive_ = strictly_positive_weights;
        perf_valid_             = true;
        return true;
    }

    // 2-phase incremental batch delta customization (bottom-up min-heap + top-down max-heap)
    // with 5% dirty-edge / 2% batch-size stop-loss fallback to full linear customization.
    bool CustomizeBatchDelta(const CchEdgeDelta* deltas, size_t count) {
        if (!IsCustomized()) return false;
        if (count == 0u) return true;
        if (!deltas) return false;

        const size_t num_orig = hier_->num_orig_edges;
        for (size_t i = 0u; i < count; ++i) {
            if (deltas[i].orig_edge_idx >= num_orig || deltas[i].new_weight < 0LL) {
                return false;
            }
        }

        const bool was_perf      = perf_valid_;
        const bool was_strict    = perf_strictly_positive_;
        std::vector<int32_t> touched_up_edges;
        touched_up_edges.reserve(count);

        for (size_t i = 0u; i < count; ++i) {
            const size_t  idx     = deltas[i].orig_edge_idx;
            const int64_t clamped = (deltas[i].new_weight >= kInf) ? kInf : deltas[i].new_weight;
            if (orig_weights_[idx] == clamped) continue;
            orig_weights_[idx] = clamped;
            const int32_t e0   = hier_->orig_to_up_edge[idx];
            if (e0 >= 0) {
                touched_up_edges.push_back(e0);
            }
        }
        if (touched_up_edges.empty()) return true;

        std::sort(touched_up_edges.begin(), touched_up_edges.end());
        touched_up_edges.erase(std::unique(touched_up_edges.begin(), touched_up_edges.end()),
                               touched_up_edges.end());

        // Stop-loss: large batch (> 2% of original edges) goes straight to linear full pass.
        if (num_orig >= 100u && count * 50u > num_orig) {
            if (!RunFullBasicFromCurrentOrigWeights()) return false;
            if (was_perf) {
                return CustomizePerfect(was_strict);
            }
            return true;
        }

        const size_t num_up     = hier_->up_target.size();
        const size_t stop_limit = (num_up / 20u > 64u) ? (num_up / 20u) : 64u;

        // Bottom-up min-heap on (lo_rank, hi_rank).
        eng::algo::FlatDaryHeap<uint64_t, int32_t, 4> dirty_up(touched_up_edges.size() * 2u + 32u);
        auto push_up = [&](int32_t e_idx) {
            const uint64_t lo = static_cast<uint64_t>(static_cast<uint32_t>(hier_->up_src[static_cast<size_t>(e_idx)]));
            const uint64_t hi = static_cast<uint64_t>(static_cast<uint32_t>(hier_->up_target[static_cast<size_t>(e_idx)]));
            dirty_up.Push((lo << 32) | hi, e_idx);
        };

        for (int32_t e0 : touched_up_edges) {
            const int32_t ob = hier_->up_orig_head[static_cast<size_t>(e0)];
            const int32_t oe = hier_->up_orig_head[static_cast<size_t>(e0) + 1u];
            int64_t new_base = kInf;
            for (int32_t idx = ob; idx < oe; ++idx) {
                const int64_t cw = orig_weights_[hier_->up_orig_edges[static_cast<size_t>(idx)]];
                if (cw < new_base) new_base = cw;
            }
            const int64_t old_base                 = base_weight_[static_cast<size_t>(e0)];
            base_weight_[static_cast<size_t>(e0)]  = new_base;
            if (new_base >= old_base && up_weight_[static_cast<size_t>(e0)] < old_base) {
                continue;
            }
            push_up(e0);
        }

        const int32_t* const up_head      = hier_->up_head.data();
        const int32_t* const up_src       = hier_->up_src.data();
        const int32_t* const up_target    = hier_->up_target.data();
        const int32_t* const down_head    = hier_->down_head.data();
        const int32_t* const down_src     = hier_->down_src.data();
        const int32_t* const down_up_edge = hier_->down_up_edge.data();
        int64_t* const       up_w         = up_weight_.data();

        std::vector<int32_t> changed_basic;
        size_t phase1_pops = 0u;
        int32_t last_e     = -1;
#ifndef NDEBUG
        uint64_t prev_up_key = 0ULL;
        bool     has_prev_up = false;
#endif

        while (!dirty_up.Empty()) {
            const auto popped = dirty_up.Pop();
#ifndef NDEBUG
            assert(!has_prev_up || popped.key >= prev_up_key);
            prev_up_key = popped.key;
            has_prev_up = true;
#endif
            const int32_t e = popped.val;
            if (e == last_e) continue;
            last_e = e;

            if (++phase1_pops > stop_limit) {
                if (!RunFullBasicFromCurrentOrigWeights()) return false;
                if (was_perf) {
                    return CustomizePerfect(was_strict);
                }
                return true;
            }

            const int32_t y      = up_src[e];
            const int32_t z      = up_target[e];
            int64_t       best   = base_weight_[static_cast<size_t>(e)];
            int32_t       dy     = down_head[y];
            const int32_t dy_end = down_head[y + 1];
            int32_t       dz     = down_head[z];
            const int32_t dz_end = down_head[z + 1];
            while (dy < dy_end && dz < dz_end) {
                const int32_t xy = down_src[dy];
                const int32_t xz = down_src[dz];
                if (xy < xz) {
                    ++dy;
                } else if (xy > xz) {
                    ++dz;
                } else {
                    const int64_t w1 = up_w[down_up_edge[dy]];
                    const int64_t w2 = up_w[down_up_edge[dz]];
                    if (w1 < kInf && w2 < kInf) {
                        const int64_t cand = w1 + w2;
                        if (cand < best) best = cand;
                    }
                    ++dy;
                    ++dz;
                }
            }

            if (best == up_w[e]) continue;
            up_w[e] = best;
            changed_basic.push_back(e);

            // (a) Upper triangles (y, z, c) with c > z: relax top edge (z, c).
            int32_t       iy     = e + 1;
            const int32_t iy_end = up_head[y + 1];
            int32_t       iz     = up_head[z];
            const int32_t iz_end = up_head[z + 1];
            while (iy < iy_end && iz < iz_end) {
                const int32_t cy = up_target[iy];
                const int32_t cz = up_target[iz];
                if (cy < cz) {
                    ++iy;
                } else if (cy > cz) {
                    ++iz;
                } else {
                    push_up(iz);
                    ++iy;
                    ++iz;
                }
            }

            // (b) Upper triangles (y, w, z) with y < w < z: relax top edge (w, z).
            int32_t       wy     = up_head[y];
            int32_t       wz     = down_head[z];
            const int32_t wz_end = down_head[z + 1];
            while (wy < e && wz < wz_end) {
                const int32_t ty = up_target[wy];
                const int32_t sz = down_src[wz];
                if (ty < sz) {
                    ++wy;
                } else if (ty > sz) {
                    ++wz;
                } else {
                    push_up(down_up_edge[wz]);
                    ++wy;
                    ++wz;
                }
            }
        }

        if (!was_perf || changed_basic.empty()) {
            return true;
        }

        // Top-down max-heap on (lo_rank, hi_rank) for Perfect Witness update.
        eng::algo::FlatDaryHeap<uint64_t, int32_t, 4> dirty_down(changed_basic.size() * 4u + 64u);
        auto push_down = [&](int32_t e_idx) {
            const uint64_t lo = static_cast<uint64_t>(static_cast<uint32_t>(up_src[e_idx]));
            const uint64_t hi = static_cast<uint64_t>(static_cast<uint32_t>(up_target[e_idx]));
            dirty_down.Push(~((lo << 32) | hi), e_idx);
        };

        // Every basic weight change on (a, b) affects all outgoing edges (a, y) from a.
        std::vector<int32_t> seed_nodes;
        seed_nodes.reserve(changed_basic.size());
        for (int32_t e : changed_basic) {
            seed_nodes.push_back(up_src[e]);
        }
        std::sort(seed_nodes.begin(), seed_nodes.end());
        seed_nodes.erase(std::unique(seed_nodes.begin(), seed_nodes.end()), seed_nodes.end());
        for (int32_t a : seed_nodes) {
            const int32_t ab = up_head[a];
            const int32_t ae = up_head[a + 1];
            for (int32_t e = ab; e < ae; ++e) {
                push_down(e);
            }
        }

        int64_t* const perf_w    = perf_weight_.data();
        uint8_t* const pruned    = edge_pruned_.data();
        size_t         p2_pops   = 0u;
        int32_t        last_p2_e = -1;
        bool           need_csr  = false;
#ifndef NDEBUG
        uint64_t prev_down_key = 0ULL;
        bool     has_prev_down = false;
#endif

        while (!dirty_down.Empty()) {
            const auto popped = dirty_down.Pop();
#ifndef NDEBUG
            assert(!has_prev_down || popped.key >= prev_down_key);
            prev_down_key = popped.key;
            has_prev_down = true;
#endif
            const int32_t e = popped.val;
            if (e == last_p2_e) continue;
            last_p2_e = e;

            if (++p2_pops > stop_limit) {
                return CustomizePerfect(was_strict);
            }

            const int32_t x       = up_src[e];
            const int32_t y       = up_target[e];
            const int64_t w_xy    = up_w[e];
            int64_t       new_p   = w_xy;
            uint8_t       new_prn = (w_xy >= kInf) ? 1u : 0u;

            // (1) Intermediate triangles (x, w, y) with x < w < y: merge N+(x)[< y] and N-(y).
            int32_t       ix     = up_head[x];
            int32_t       dy     = down_head[y];
            const int32_t dy_end = down_head[y + 1];
            while (ix < e && dy < dy_end) {
                const int32_t wx = up_target[ix];
                const int32_t wy = down_src[dy];
                if (wx < wy) {
                    ++ix;
                } else if (wx > wy) {
                    ++dy;
                } else {
                    const int64_t w1 = up_w[ix];
                    const int64_t w2 = perf_w[down_up_edge[dy]];
                    if (w1 < kInf && w2 < kInf) {
                        const int64_t cand = w1 + w2;
                        if (cand < new_p) new_p = cand;
                        if (cand < w_xy) {
                            new_prn = 1u;
                        } else if (was_strict && cand <= w_xy && w1 > 0LL && w2 > 0LL) {
                            new_prn = 1u;
                        }
                    }
                    ++ix;
                    ++dy;
                }
            }

            // (2) Upper triangles (x, y, z) with x < y < z: merge N+(x)[> y] and N+(y).
            int32_t       ix2    = e + 1;
            const int32_t ix_end = up_head[x + 1];
            int32_t       iy     = up_head[y];
            const int32_t iy_end = up_head[y + 1];
            while (ix2 < ix_end && iy < iy_end) {
                const int32_t zx = up_target[ix2];
                const int32_t zy = up_target[iy];
                if (zx < zy) {
                    ++ix2;
                } else if (zx > zy) {
                    ++iy;
                } else {
                    const int64_t w1 = up_w[ix2];
                    const int64_t w2 = perf_w[iy];
                    if (w1 < kInf && w2 < kInf) {
                        const int64_t cand = w1 + w2;
                        if (cand < new_p) new_p = cand;
                        if (cand < w_xy) {
                            new_prn = 1u;
                        } else if (was_strict && cand <= w_xy && w1 > 0LL && w2 > 0LL) {
                            new_prn = 1u;
                        }
                    }
                    ++ix2;
                    ++iy;
                }
            }

            if (new_prn != pruned[e]) {
                pruned[e] = new_prn;
                need_csr  = true;
            }
            if (new_p != perf_w[e]) {
                perf_w[e] = new_p;
                need_csr  = true;

                // Propagate downward to all common lower neighbors v in N-(x) intersect N-(y).
                int32_t       dx     = down_head[x];
                const int32_t dx_end = down_head[x + 1];
                int32_t       dy2    = down_head[y];
                const int32_t dy2_en = down_head[y + 1];
                while (dx < dx_end && dy2 < dy2_en) {
                    const int32_t vx = down_src[dx];
                    const int32_t vy = down_src[dy2];
                    if (vx < vy) {
                        ++dx;
                    } else if (vx > vy) {
                        ++dy2;
                    } else {
                        push_down(down_up_edge[dx]);
                        push_down(down_up_edge[dy2]);
                        ++dx;
                        ++dy2;
                    }
                }
            }
        }

        if (need_csr) {
            RebuildPrunedCsr();
        }
        return true;
    }

    bool CustomizeBatchDelta(const std::vector<CchEdgeDelta>& deltas) {
        return CustomizeBatchDelta(deltas.empty() ? nullptr : deltas.data(), deltas.size());
    }

    // Zero-priority-queue elimination-tree shortest-path distance query between original nodes u and v.
    // Returns kInf if unreachable or invalid.
    [[nodiscard]] int64_t Query(int32_t orig_u, int32_t orig_v, CchQueryScratch& scratch) const noexcept {
        if (!IsCustomized()) return kInf;
        const int32_t n = hier_->num_nodes;
        if (orig_u < 0 || orig_u >= n || orig_v < 0 || orig_v >= n) return kInf;
        if (orig_u == orig_v) return 0LL;

        scratch.Prepare(n);
        const int32_t s = hier_->rank[static_cast<size_t>(orig_u)];
        const int32_t t = hier_->rank[static_cast<size_t>(orig_v)];

        const int32_t* const parent    = hier_->parent.data();
        const int32_t* const up_head   = perf_valid_ ? pruned_up_head_.data()   : hier_->up_head.data();
        const int32_t* const up_target = perf_valid_ ? pruned_up_target_.data() : hier_->up_target.data();
        const int64_t* const up_w      = perf_valid_ ? pruned_up_weight_.data() : up_weight_.data();
        int64_t* const df              = scratch.dist_f.data();
        int64_t* const db              = scratch.dist_b.data();

        // Forward upward elimination-tree walk from s.
        df[s] = 0LL;
        scratch.visited_f.push_back(s);
        for (int32_t u = s; u != -1; u = parent[u]) {
            const int64_t du = df[u];
            if (du >= kInf) continue;
            const int32_t eb = up_head[u];
            const int32_t ee = up_head[u + 1];
            for (int32_t e = eb; e < ee; ++e) {
                const int64_t ew = up_w[e];
                if (ew >= kInf) continue;
                const int32_t w  = up_target[e];
                const int64_t nd = du + ew;
                if (nd < df[w]) {
                    if (df[w] == kInf) scratch.visited_f.push_back(w);
                    df[w] = nd;
                }
            }
        }

        // Backward upward elimination-tree walk from t with exact incumbent pruning.
        int64_t best = kInf;
        db[t] = 0LL;
        scratch.visited_b.push_back(t);
        for (int32_t u = t; u != -1; u = parent[u]) {
            const int64_t du = db[u];
            if (du >= best) continue;
            const int64_t fwd_u = df[u];
            if (fwd_u < kInf && fwd_u + du < best) {
                best = fwd_u + du;
            }
            const int32_t eb = up_head[u];
            const int32_t ee = up_head[u + 1];
            for (int32_t e = eb; e < ee; ++e) {
                const int64_t ew = up_w[e];
                if (ew >= kInf) continue;
                const int64_t nd = du + ew;
                if (nd >= best) continue;
                const int32_t w = up_target[e];
                if (nd < db[w]) {
                    if (db[w] == kInf) scratch.visited_b.push_back(w);
                    db[w] = nd;
                }
            }
        }

        scratch.Reset();
        return best;
    }

private:
    bool RunFullBasicFromCurrentOrigWeights() {
        const size_t num_up = hier_->up_target.size();
        base_weight_.assign(num_up, kInf);
        for (size_t e = 0u; e < num_up; ++e) {
            const int32_t ob = hier_->up_orig_head[e];
            const int32_t oe = hier_->up_orig_head[e + 1u];
            int64_t w = kInf;
            for (int32_t idx = ob; idx < oe; ++idx) {
                const int64_t cw = orig_weights_[hier_->up_orig_edges[static_cast<size_t>(idx)]];
                if (cw < w) w = cw;
            }
            base_weight_[e] = w;
        }
        up_weight_ = base_weight_;

        const int32_t n = hier_->num_nodes;
        std::vector<int32_t> edge_from_x(static_cast<size_t>(n), -1);
        const int32_t* const up_head   = hier_->up_head.data();
        const int32_t* const up_target = hier_->up_target.data();
        int64_t* const       up_w      = up_weight_.data();

        for (int32_t x = 0; x < n; ++x) {
            const int32_t xb = up_head[x];
            const int32_t xe = up_head[x + 1];
            if (xe - xb < 2) continue;
            for (int32_t e_xz = xb; e_xz < xe; ++e_xz) {
                edge_from_x[static_cast<size_t>(up_target[e_xz])] = e_xz;
            }
            for (int32_t e_xy = xb; e_xy < xe; ++e_xy) {
                const int64_t w_xy = up_w[e_xy];
                if (w_xy >= kInf) continue;
                const int32_t y  = up_target[e_xy];
                const int32_t yb = up_head[y];
                const int32_t ye = up_head[y + 1];
                for (int32_t e_yz = yb; e_yz < ye; ++e_yz) {
                    const int32_t z    = up_target[e_yz];
                    const int32_t e_xz = edge_from_x[static_cast<size_t>(z)];
                    if (e_xz >= 0) {
                        const int64_t w_xz = up_w[e_xz];
                        if (w_xz < kInf) {
                            const int64_t cand = w_xy + w_xz;
                            if (cand < up_w[e_yz]) {
                                up_w[e_yz] = cand;
                            }
                        }
                    }
                }
            }
            for (int32_t e_xz = xb; e_xz < xe; ++e_xz) {
                edge_from_x[static_cast<size_t>(up_target[e_xz])] = -1;
            }
        }
        customized_ = true;
        perf_valid_ = false;
        return true;
    }

    void RebuildPrunedCsr() {
        const int32_t n = hier_->num_nodes;
        const size_t un = static_cast<size_t>(n);
        pruned_up_head_.assign(un + 1u, 0);
        pruned_up_target_.clear();
        pruned_up_weight_.clear();
        pruned_up_target_.reserve(hier_->up_target.size());
        pruned_up_weight_.reserve(hier_->up_target.size());

        const int32_t* const up_head   = hier_->up_head.data();
        const int32_t* const up_target = hier_->up_target.data();
        const int64_t* const perf_w    = perf_weight_.data();
        const uint8_t* const pruned    = edge_pruned_.data();

        for (int32_t u = 0; u < n; ++u) {
            pruned_up_head_[static_cast<size_t>(u)] = static_cast<int32_t>(pruned_up_target_.size());
            const int32_t eb = up_head[u];
            const int32_t ee = up_head[u + 1];
            for (int32_t e = eb; e < ee; ++e) {
                if (pruned[e] == 0u && perf_w[e] < kInf) {
                    pruned_up_target_.push_back(up_target[e]);
                    pruned_up_weight_.push_back(perf_w[e]);
                }
            }
        }
        pruned_up_head_[un] = static_cast<int32_t>(pruned_up_target_.size());
    }

    const CchHierarchy*  hier_                   = nullptr;
    bool                 customized_             = false;
    bool                 perf_valid_             = false;
    bool                 perf_strictly_positive_ = false;
    std::vector<int64_t> orig_weights_;
    std::vector<int64_t> base_weight_;
    std::vector<int64_t> up_weight_;
    std::vector<int64_t> perf_weight_;
    std::vector<uint8_t> edge_pruned_;
    std::vector<int32_t> pruned_up_head_;
    std::vector<int32_t> pruned_up_target_;
    std::vector<int64_t> pruned_up_weight_;
};

// 8-lane packed int32_t weight vector (4-byte aligned, zero alignas(16+) on stack).
struct CchEdgeWeights8 {
    int32_t w[8]{};
};
static_assert(sizeof(CchEdgeWeights8) == 32u);
static_assert(alignof(CchEdgeWeights8) <= 8u);

// Reusable scratch workspace for 8-lane simultaneous CCH queries (8-byte stack safe).
struct CchMultiQueryScratch8 {
    static constexpr int32_t kInf32 = 0x3FFFFFFF;

    std::vector<CchEdgeWeights8> dist_f;
    std::vector<CchEdgeWeights8> dist_b;
    std::vector<int32_t>         visited_f;
    std::vector<int32_t>         visited_b;
    std::vector<uint8_t>         in_f;
    std::vector<uint8_t>         in_b;

    void Prepare(int32_t num_nodes) {
        if (num_nodes <= 0) return;
        const size_t n = static_cast<size_t>(num_nodes);
        if (dist_f.size() < n) {
            CchEdgeWeights8 inf_vec{};
            for (int k = 0; k < 8; ++k) inf_vec.w[k] = kInf32;
            dist_f.assign(n, inf_vec);
            dist_b.assign(n, inf_vec);
            in_f.assign(n, 0u);
            in_b.assign(n, 0u);
            visited_f.clear();
            visited_b.clear();
        }
    }

    void Reset() noexcept {
        const __m128i vinf = _mm_set1_epi32(kInf32);
        for (int32_t v : visited_f) {
            int32_t* p = dist_f[static_cast<size_t>(v)].w;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p), vinf);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 4), vinf);
            in_f[static_cast<size_t>(v)] = 0u;
        }
        for (int32_t v : visited_b) {
            int32_t* p = dist_b[static_cast<size_t>(v)].w;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p), vinf);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 4), vinf);
            in_b[static_cast<size_t>(v)] = 0u;
        }
        visited_f.clear();
        visited_b.clear();
    }
};

// 8-lane simultaneous CCH metric using baseline SSE2 4-wide signed min.
// kInf32 = 0x3FFFFFFF guarantees kInf32 + kInf32 = 0x7FFFFFFE <= INT32_MAX,
// making min(cur, w1 + w2) completely branchless and overflow-free.
class CchMultiMetric8 {
public:
    static constexpr int32_t kInf32 = 0x3FFFFFFF;

    CchMultiMetric8() noexcept = default;
    explicit CchMultiMetric8(const CchHierarchy& hier) noexcept : hier_(&hier) {}

    void Bind(const CchHierarchy& hier) noexcept {
        hier_       = &hier;
        customized_ = false;
        perf_valid_ = false;
        up_weights_.clear();
        perf_weights_.clear();
    }

    [[nodiscard]] bool IsCustomized() const noexcept { return customized_ && hier_ && hier_->Valid(); }
    [[nodiscard]] bool IsPerfect() const noexcept { return IsCustomized() && perf_valid_; }

    [[nodiscard]] const std::vector<CchEdgeWeights8>& UpWeights() const noexcept { return up_weights_; }
    [[nodiscard]] const std::vector<CchEdgeWeights8>& PerfWeights() const noexcept { return perf_weights_; }

    // Baseline SSE2 4-wide signed 32-bit min (pure SSE2 cmp+and+andnot+or).
    [[nodiscard]] static inline __m128i Sse2MinEpi32(__m128i a, __m128i b) noexcept {
        const __m128i mask = _mm_cmplt_epi32(a, b);
        return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
    }

    // Branchless, overflow-free 8-lane relaxation: dst[k] = min(dst[k], a[k] + b[k]).
    static inline void Relax8(int32_t* dst, const int32_t* a, const int32_t* b) noexcept {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst));
        const __m128i m0 = Sse2MinEpi32(d0, _mm_add_epi32(a0, b0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), m0);

        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 4));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 4));
        const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 4));
        const __m128i m1 = Sse2MinEpi32(d1, _mm_add_epi32(a1, b1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4), m1);
    }

    // Customize all 8 lanes from 8 parallel original-edge weight arrays.
    // All weights must be >= 0; values >= kInf32 are clamped to kInf32.
    bool Customize(const std::array<const int32_t*, 8>& lane_weights, size_t count) {
        customized_ = false;
        perf_valid_ = false;
        if (!hier_ || !hier_->Valid()) return false;
        if (count != hier_->num_orig_edges) return false;
        for (int k = 0; k < 8; ++k) {
            if (count > 0u && !lane_weights[static_cast<size_t>(k)]) return false;
        }

        std::vector<CchEdgeWeights8> orig_w(count);
        for (size_t i = 0u; i < count; ++i) {
            for (int k = 0; k < 8; ++k) {
                const int32_t v = lane_weights[static_cast<size_t>(k)][i];
                if (v < 0) return false;
                orig_w[i].w[k] = (v >= kInf32) ? kInf32 : v;
            }
        }
        return CustomizeFromPacked(orig_w.empty() ? nullptr : orig_w.data(), count);
    }

    bool CustomizeFromPacked(const CchEdgeWeights8* orig_weights, size_t count) {
        customized_ = false;
        perf_valid_ = false;
        if (!hier_ || !hier_->Valid()) return false;
        if (count != hier_->num_orig_edges) return false;
        if (count > 0u && !orig_weights) return false;

        for (size_t i = 0u; i < count; ++i) {
            for (int k = 0; k < 8; ++k) {
                if (orig_weights[i].w[k] < 0) return false;
            }
        }

        const size_t num_up = hier_->up_target.size();
        CchEdgeWeights8 inf_vec{};
        for (int k = 0; k < 8; ++k) inf_vec.w[k] = kInf32;
        up_weights_.assign(num_up, inf_vec);

        for (size_t e = 0u; e < num_up; ++e) {
            const int32_t ob = hier_->up_orig_head[e];
            const int32_t oe = hier_->up_orig_head[e + 1u];
            CchEdgeWeights8 acc = inf_vec;
            for (int32_t idx = ob; idx < oe; ++idx) {
                const CchEdgeWeights8& cw = orig_weights[hier_->up_orig_edges[static_cast<size_t>(idx)]];
                for (int k = 0; k < 8; ++k) {
                    if (cw.w[k] < 0) return false;
                    const int32_t clamped = (cw.w[k] >= kInf32) ? kInf32 : cw.w[k];
                    if (clamped < acc.w[k]) acc.w[k] = clamped;
                }
            }
            up_weights_[e] = acc;
        }

        const int32_t n = hier_->num_nodes;
        std::vector<int32_t> edge_from_x(static_cast<size_t>(n), -1);
        const int32_t* const up_head   = hier_->up_head.data();
        const int32_t* const up_target = hier_->up_target.data();
        CchEdgeWeights8* const up_w    = up_weights_.data();

        for (int32_t x = 0; x < n; ++x) {
            const int32_t xb = up_head[x];
            const int32_t xe = up_head[x + 1];
            if (xe - xb < 2) continue;

            for (int32_t e_xz = xb; e_xz < xe; ++e_xz) {
                edge_from_x[static_cast<size_t>(up_target[e_xz])] = e_xz;
            }
            for (int32_t e_xy = xb; e_xy < xe; ++e_xy) {
                const int32_t y  = up_target[e_xy];
                const int32_t yb = up_head[y];
                const int32_t ye = up_head[y + 1];
                for (int32_t e_yz = yb; e_yz < ye; ++e_yz) {
                    const int32_t z    = up_target[e_yz];
                    const int32_t e_xz = edge_from_x[static_cast<size_t>(z)];
                    if (e_xz >= 0) {
                        Relax8(up_w[e_yz].w, up_w[e_xy].w, up_w[e_xz].w);
                    }
                }
            }
            for (int32_t e_xz = xb; e_xz < xe; ++e_xz) {
                edge_from_x[static_cast<size_t>(up_target[e_xz])] = -1;
            }
        }

        customized_ = true;
        return true;
    }

    // Exact 8-lane top-down Perfect Witness Customization using baseline SSE2.
    bool CustomizePerfect() {
        if (!IsCustomized()) return false;
        perf_weights_ = up_weights_;

        const int32_t n = hier_->num_nodes;
        std::vector<int32_t> edge_from_x(static_cast<size_t>(n), -1);
        const int32_t* const         up_head   = hier_->up_head.data();
        const int32_t* const         up_target = hier_->up_target.data();
        const CchEdgeWeights8* const up_w      = up_weights_.data();
        CchEdgeWeights8* const       perf_w    = perf_weights_.data();

        for (int32_t x = n - 1; x >= 0; --x) {
            const int32_t xb = up_head[x];
            const int32_t xe = up_head[x + 1];
            if (xe - xb < 2) continue;

            for (int32_t e_xz = xb; e_xz < xe; ++e_xz) {
                edge_from_x[static_cast<size_t>(up_target[e_xz])] = e_xz;
            }
            for (int32_t e_xy = xb; e_xy < xe; ++e_xy) {
                const int32_t y  = up_target[e_xy];
                const int32_t yb = up_head[y];
                const int32_t ye = up_head[y + 1];
                for (int32_t e_yz = yb; e_yz < ye; ++e_yz) {
                    const int32_t z    = up_target[e_yz];
                    const int32_t e_xz = edge_from_x[static_cast<size_t>(z)];
                    if (e_xz >= 0) {
                        Relax8(perf_w[e_xy].w, up_w[e_xz].w, perf_w[e_yz].w);
                        Relax8(perf_w[e_xz].w, up_w[e_xy].w, perf_w[e_yz].w);
                    }
                }
            }
            for (int32_t e_xz = xb; e_xz < xe; ++e_xz) {
                edge_from_x[static_cast<size_t>(up_target[e_xz])] = -1;
            }
        }

        perf_valid_ = true;
        return true;
    }

    // Simultaneous 8-lane elimination-tree shortest-path query.
    void QueryAll8(int32_t orig_u, int32_t orig_v, int32_t out_dist[8], CchMultiQueryScratch8& scratch) const noexcept {
        if (!out_dist) return;
        for (int k = 0; k < 8; ++k) out_dist[k] = kInf32;
        if (!IsCustomized()) return;
        const int32_t n = hier_->num_nodes;
        if (orig_u < 0 || orig_u >= n || orig_v < 0 || orig_v >= n) return;
        if (orig_u == orig_v) {
            for (int k = 0; k < 8; ++k) out_dist[k] = 0;
            return;
        }

        scratch.Prepare(n);
        const int32_t s = hier_->rank[static_cast<size_t>(orig_u)];
        const int32_t t = hier_->rank[static_cast<size_t>(orig_v)];

        const int32_t* const         parent    = hier_->parent.data();
        const int32_t* const         up_head   = hier_->up_head.data();
        const int32_t* const         up_target = hier_->up_target.data();
        const CchEdgeWeights8* const up_w      = perf_valid_ ? perf_weights_.data() : up_weights_.data();
        CchEdgeWeights8* const       df        = scratch.dist_f.data();
        CchEdgeWeights8* const       db        = scratch.dist_b.data();

        const __m128i vzero = _mm_setzero_si128();
        _mm_storeu_si128(reinterpret_cast<__m128i*>(df[s].w), vzero);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(df[s].w + 4), vzero);
        scratch.in_f[static_cast<size_t>(s)] = 1u;
        scratch.visited_f.push_back(s);

        for (int32_t u = s; u != -1; u = parent[u]) {
            const int32_t eb = up_head[u];
            const int32_t ee = up_head[u + 1];
            for (int32_t e = eb; e < ee; ++e) {
                const int32_t w = up_target[e];
                if (scratch.in_f[static_cast<size_t>(w)] == 0u) {
                    scratch.in_f[static_cast<size_t>(w)] = 1u;
                    scratch.visited_f.push_back(w);
                }
                Relax8(df[w].w, df[u].w, up_w[e].w);
            }
        }

        _mm_storeu_si128(reinterpret_cast<__m128i*>(db[t].w), vzero);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(db[t].w + 4), vzero);
        scratch.in_b[static_cast<size_t>(t)] = 1u;
        scratch.visited_b.push_back(t);

        for (int32_t u = t; u != -1; u = parent[u]) {
            Relax8(out_dist, df[u].w, db[u].w);
            const int32_t eb = up_head[u];
            const int32_t ee = up_head[u + 1];
            for (int32_t e = eb; e < ee; ++e) {
                const int32_t w = up_target[e];
                if (scratch.in_b[static_cast<size_t>(w)] == 0u) {
                    scratch.in_b[static_cast<size_t>(w)] = 1u;
                    scratch.visited_b.push_back(w);
                }
                Relax8(db[w].w, db[u].w, up_w[e].w);
            }
        }

        scratch.Reset();
    }

private:
    const CchHierarchy*          hier_       = nullptr;
    bool                         customized_ = false;
    bool                         perf_valid_ = false;
    std::vector<CchEdgeWeights8> up_weights_;
    std::vector<CchEdgeWeights8> perf_weights_;
};

} // namespace algo_core

namespace eng::algo {
using ::algo_core::CchUndirectedEdge;
using ::algo_core::CchEdgeDelta;
using ::algo_core::CchQueryScratch;
using ::algo_core::CchHierarchy;
using ::algo_core::CchMetric;
using ::algo_core::CchEdgeWeights8;
using ::algo_core::CchMultiQueryScratch8;
using ::algo_core::CchMultiMetric8;
} // namespace eng::algo
