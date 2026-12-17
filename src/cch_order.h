#pragma once

#include "cch_graph.h"
#include "flat_dary_heap.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace algo_core {

struct CchCoord2D {
    int32_t x = 0;
    int32_t y = 0;
};
static_assert(sizeof(CchCoord2D) == 8u);
static_assert(alignof(CchCoord2D) <= 8u);

namespace detail {

// Unit-capacity vertex-split Dinic (v_in=2v, v_out=2v+1, SRC=2k, SNK=2k+1).
// Internal arcs have cap=1 (or kInfCap when locked); external arcs have cap=kInfCap for 1-to-1 vertex cuts.
class VertexSplitDinic {
public:
    struct Arc {
        int32_t to  = 0;
        int32_t rev = 0;
        int32_t cap = 0;
    };

    int32_t k          = 0;
    int32_t src        = 0;
    int32_t snk        = 0;
    int32_t inf_cap    = 0;
    int32_t total_flow = 0;

    std::vector<std::vector<Arc>> adj;
    std::vector<int32_t>          internal_arc_idx; // index in adj[2*v] of (v_in -> v_out)
    std::vector<int32_t>          level;
    std::vector<size_t>           iter;
    std::vector<int32_t>          bfs_q;
    std::vector<uint8_t>          in_src;
    std::vector<uint8_t>          in_snk;
    std::vector<uint8_t>          rev_vis;

    void Init(int32_t num_local, const std::vector<std::vector<int32_t>>& local_adj) {
        k          = num_local;
        src        = 2 * k;
        snk        = 2 * k + 1;
        inf_cap    = k + 2;
        total_flow = 0;

        const size_t n2 = static_cast<size_t>(2 * k + 2);
        adj.assign(n2, {});
        internal_arc_idx.assign(static_cast<size_t>(k), 0);
        level.assign(n2, -1);
        iter.assign(n2, 0u);
        bfs_q.clear();
        bfs_q.reserve(n2);
        in_src.assign(static_cast<size_t>(k), 0u);
        in_snk.assign(static_cast<size_t>(k), 0u);
        rev_vis.assign(n2, 0u);

        for (int32_t v = 0; v < k; ++v) {
            const int32_t vin  = 2 * v;
            const int32_t vout = 2 * v + 1;
            const size_t  deg  = local_adj[static_cast<size_t>(v)].size();
            adj[static_cast<size_t>(vin)].reserve(deg + 2u);
            adj[static_cast<size_t>(vout)].reserve(deg + 2u);
            internal_arc_idx[static_cast<size_t>(v)] = static_cast<int32_t>(adj[static_cast<size_t>(vin)].size());
            AddArc(vin, vout, 1);
        }

        for (int32_t u = 0; u < k; ++u) {
            const int32_t uout = 2 * u + 1;
            for (int32_t v : local_adj[static_cast<size_t>(u)]) {
                AddArc(uout, 2 * v, inf_cap);
            }
        }
    }

    void AddArc(int32_t from, int32_t to, int32_t cap) {
        const int32_t fwd_idx = static_cast<int32_t>(adj[static_cast<size_t>(from)].size());
        const int32_t rev_idx = static_cast<int32_t>(adj[static_cast<size_t>(to)].size());
        adj[static_cast<size_t>(from)].push_back(Arc{to, rev_idx, cap});
        adj[static_cast<size_t>(to)].push_back(Arc{from, fwd_idx, 0});
    }

    void LockSource(int32_t v) {
        if (in_src[static_cast<size_t>(v)] != 0u) return;
        in_src[static_cast<size_t>(v)] = 1u;
        const int32_t vin = 2 * v;
        adj[static_cast<size_t>(vin)][static_cast<size_t>(internal_arc_idx[static_cast<size_t>(v)])].cap += inf_cap;
        AddArc(src, vin, inf_cap);
    }

    void LockSink(int32_t v) {
        if (in_snk[static_cast<size_t>(v)] != 0u) return;
        in_snk[static_cast<size_t>(v)] = 1u;
        const int32_t vin  = 2 * v;
        const int32_t vout = 2 * v + 1;
        adj[static_cast<size_t>(vin)][static_cast<size_t>(internal_arc_idx[static_cast<size_t>(v)])].cap += inf_cap;
        AddArc(vout, snk, inf_cap);
    }

    bool BfsReachSource() {
        std::fill(level.begin(), level.end(), -1);
        bfs_q.clear();
        level[static_cast<size_t>(src)] = 0;
        bfs_q.push_back(src);
        for (size_t qi = 0u; qi < bfs_q.size(); ++qi) {
            const int32_t u  = bfs_q[qi];
            const int32_t lu = level[static_cast<size_t>(u)];
            for (const Arc& e : adj[static_cast<size_t>(u)]) {
                if (e.cap > 0 && level[static_cast<size_t>(e.to)] < 0) {
                    level[static_cast<size_t>(e.to)] = lu + 1;
                    bfs_q.push_back(e.to);
                }
            }
        }
        return level[static_cast<size_t>(snk)] >= 0;
    }

    int32_t DfsPush(int32_t u, int32_t pushed) {
        if (pushed == 0 || u == snk) return pushed;
        auto& au = adj[static_cast<size_t>(u)];
        for (size_t& cid = iter[static_cast<size_t>(u)]; cid < au.size(); ++cid) {
            Arc& e = au[cid];
            if (e.cap <= 0 || level[static_cast<size_t>(e.to)] != level[static_cast<size_t>(u)] + 1) {
                continue;
            }
            const int32_t lim = (pushed < e.cap) ? pushed : e.cap;
            const int32_t tr  = DfsPush(e.to, lim);
            if (tr > 0) {
                e.cap -= tr;
                adj[static_cast<size_t>(e.to)][static_cast<size_t>(e.rev)].cap += tr;
                return tr;
            }
        }
        return 0;
    }

    // Saturates max-flow up to flow_limit. Returns true if saturated below flow_limit.
    bool PushToSaturation(int32_t flow_limit) {
        while (total_flow < flow_limit && BfsReachSource()) {
            std::fill(iter.begin(), iter.end(), 0u);
            while (total_flow < flow_limit) {
                const int32_t pushed = DfsPush(src, flow_limit - total_flow);
                if (pushed == 0) break;
                total_flow += pushed;
            }
        }
        if (total_flow >= flow_limit) return false;
        // Final level[] from last BfsReachSource() already holds residual reachability from src.
        return true;
    }

    // Computes backward reachability from snk in the residual graph into rev_vis[].
    void BfsReachSink() {
        std::fill(rev_vis.begin(), rev_vis.end(), static_cast<uint8_t>(0u));
        bfs_q.clear();
        rev_vis[static_cast<size_t>(snk)] = 1u;
        bfs_q.push_back(snk);
        for (size_t qi = 0u; qi < bfs_q.size(); ++qi) {
            const int32_t u = bfs_q[qi];
            for (const Arc& e : adj[static_cast<size_t>(u)]) {
                // Reverse arc from e.to -> u has residual capacity iff adj[e.to][e.rev].cap > 0.
                if (rev_vis[static_cast<size_t>(e.to)] == 0u &&
                    adj[static_cast<size_t>(e.to)][static_cast<size_t>(e.rev)].cap > 0) {
                    rev_vis[static_cast<size_t>(e.to)] = 1u;
                    bfs_q.push_back(e.to);
                }
            }
        }
    }
};

// Deterministic Minimum-Degree ordering on a local subgraph, emitting original vertex IDs.
inline void EmitMinimumDegreeSubgraph(const std::vector<int32_t>& sub_nodes,
                                      const std::vector<std::vector<int32_t>>& local_adj,
                                      std::vector<int32_t>& out_order) {
    const int32_t k = static_cast<int32_t>(sub_nodes.size());
    if (k <= 0) return;
    if (k == 1) {
        out_order.push_back(sub_nodes[0]);
        return;
    }

    const size_t uk = static_cast<size_t>(k);
    std::vector<std::vector<int32_t>> cur = local_adj;
    std::vector<uint8_t>              active(uk, 1u);
    std::vector<uint32_t>             seen(uk, 0u);
    uint32_t                          mark = 0u;

    eng::algo::FlatDaryHeap<uint64_t, int32_t, 4> heap(uk * 2u + 8u);
    for (int32_t u = 0; u < k; ++u) {
        const uint64_t deg = static_cast<uint64_t>(cur[static_cast<size_t>(u)].size());
        const uint64_t key = (deg << 32) | static_cast<uint64_t>(static_cast<uint32_t>(sub_nodes[static_cast<size_t>(u)]));
        heap.Push(key, u);
    }

    std::vector<int32_t> live_nbrs;
    while (!heap.Empty()) {
        const auto    top = heap.Pop();
        const int32_t x   = top.val;
        if (active[static_cast<size_t>(x)] == 0u) continue;

        auto& nx = cur[static_cast<size_t>(x)];
        size_t w = 0u;
        for (size_t i = 0u; i < nx.size(); ++i) {
            if (active[static_cast<size_t>(nx[i])] != 0u) {
                nx[w++] = nx[i];
            }
        }
        nx.resize(w);

        const uint64_t true_deg = static_cast<uint64_t>(w);
        if (true_deg != (top.key >> 32)) {
            const uint64_t nkey = (true_deg << 32) |
                                  static_cast<uint64_t>(static_cast<uint32_t>(sub_nodes[static_cast<size_t>(x)]));
            heap.Push(nkey, x);
            continue;
        }

        active[static_cast<size_t>(x)] = 0u;
        out_order.push_back(sub_nodes[static_cast<size_t>(x)]);
        live_nbrs = nx;

        for (size_t i = 0u; i < live_nbrs.size(); ++i) {
            const int32_t a  = live_nbrs[i];
            auto&         na = cur[static_cast<size_t>(a)];
            if (++mark == 0u) {
                std::fill(seen.begin(), seen.end(), 0u);
                mark = 1u;
            }
            seen[static_cast<size_t>(a)] = mark;
            size_t aw = 0u;
            for (size_t t = 0u; t < na.size(); ++t) {
                const int32_t nb = na[t];
                if (active[static_cast<size_t>(nb)] != 0u && seen[static_cast<size_t>(nb)] != mark) {
                    seen[static_cast<size_t>(nb)] = mark;
                    na[aw++] = nb;
                }
            }
            na.resize(aw);
            for (size_t j = 0u; j < live_nbrs.size(); ++j) {
                const int32_t b = live_nbrs[j];
                if (seen[static_cast<size_t>(b)] != mark) {
                    seen[static_cast<size_t>(b)] = mark;
                    na.push_back(b);
                }
            }
            const uint64_t akey = (static_cast<uint64_t>(na.size()) << 32) |
                                  static_cast<uint64_t>(static_cast<uint32_t>(sub_nodes[static_cast<size_t>(a)]));
            heap.Push(akey, a);
        }
        nx.clear();
    }
}

inline void BuildGlobalAdj(int32_t n,
                           const CchUndirectedEdge* edges,
                           size_t m,
                           std::vector<std::vector<int32_t>>& adj) {
    const size_t un = static_cast<size_t>(n);
    adj.assign(un, {});
    for (size_t i = 0u; i < m; ++i) {
        const int32_t u = edges[i].u;
        const int32_t v = edges[i].v;
        if (u < 0 || u >= n || v < 0 || v >= n || u == v) continue;
        adj[static_cast<size_t>(u)].push_back(v);
        adj[static_cast<size_t>(v)].push_back(u);
    }
    for (size_t u = 0u; u < un; ++u) {
        auto& a = adj[u];
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    }
}

inline void ExtractComponents(const std::vector<int32_t>& sub_nodes,
                              const std::vector<std::vector<int32_t>>& global_adj,
                              std::vector<int32_t>& global_to_local,
                              std::vector<std::vector<int32_t>>& out_components) {
    out_components.clear();
    const int32_t k = static_cast<int32_t>(sub_nodes.size());
    for (int32_t i = 0; i < k; ++i) {
        global_to_local[static_cast<size_t>(sub_nodes[static_cast<size_t>(i)])] = i;
    }

    std::vector<uint8_t> vis(static_cast<size_t>(k), 0u);
    std::vector<int32_t> q;
    for (int32_t i = 0; i < k; ++i) {
        if (vis[static_cast<size_t>(i)] != 0u) continue;
        std::vector<int32_t> comp;
        q.clear();
        vis[static_cast<size_t>(i)] = 1u;
        q.push_back(sub_nodes[static_cast<size_t>(i)]);
        for (size_t qi = 0u; qi < q.size(); ++qi) {
            const int32_t u = q[qi];
            comp.push_back(u);
            for (int32_t v : global_adj[static_cast<size_t>(u)]) {
                const int32_t lv = global_to_local[static_cast<size_t>(v)];
                if (lv >= 0 && vis[static_cast<size_t>(lv)] == 0u) {
                    vis[static_cast<size_t>(lv)] = 1u;
                    q.push_back(v);
                }
            }
        }
        std::sort(comp.begin(), comp.end());
        out_components.push_back(std::move(comp));
    }

    for (int32_t i = 0; i < k; ++i) {
        global_to_local[static_cast<size_t>(sub_nodes[static_cast<size_t>(i)])] = -1;
    }
}

inline void BuildLocalAdj(const std::vector<int32_t>& sub_nodes,
                          const std::vector<std::vector<int32_t>>& global_adj,
                          std::vector<int32_t>& global_to_local,
                          std::vector<std::vector<int32_t>>& local_adj) {
    const int32_t k = static_cast<int32_t>(sub_nodes.size());
    for (int32_t i = 0; i < k; ++i) {
        global_to_local[static_cast<size_t>(sub_nodes[static_cast<size_t>(i)])] = i;
    }
    local_adj.assign(static_cast<size_t>(k), {});
    for (int32_t i = 0; i < k; ++i) {
        const int32_t u = sub_nodes[static_cast<size_t>(i)];
        auto& dst       = local_adj[static_cast<size_t>(i)];
        for (int32_t v : global_adj[static_cast<size_t>(u)]) {
            const int32_t lv = global_to_local[static_cast<size_t>(v)];
            if (lv >= 0) dst.push_back(lv);
        }
    }
    for (int32_t i = 0; i < k; ++i) {
        global_to_local[static_cast<size_t>(sub_nodes[static_cast<size_t>(i)])] = -1;
    }
}

// BFS distances from `start` on a connected local graph; returns farthest vertex (tie-break lowest ID).
inline int32_t LocalBfsDist(int32_t start,
                            const std::vector<std::vector<int32_t>>& local_adj,
                            std::vector<int32_t>& dist) {
    const int32_t k = static_cast<int32_t>(local_adj.size());
    dist.assign(static_cast<size_t>(k), -1);
    std::vector<int32_t> q;
    q.reserve(static_cast<size_t>(k));
    dist[static_cast<size_t>(start)] = 0;
    q.push_back(start);
    int32_t farthest      = start;
    int32_t farthest_dist = 0;
    for (size_t qi = 0u; qi < q.size(); ++qi) {
        const int32_t u  = q[qi];
        const int32_t du = dist[static_cast<size_t>(u)];
        if (du > farthest_dist || (du == farthest_dist && u < farthest)) {
            farthest_dist = du;
            farthest      = u;
        }
        for (int32_t v : local_adj[static_cast<size_t>(u)]) {
            if (dist[static_cast<size_t>(v)] < 0) {
                dist[static_cast<size_t>(v)] = du + 1;
                q.push_back(v);
            }
        }
    }
    return farthest;
}

// Finds a balanced vertex separator using deterministic FlowCutter (unit-capacity Dinic + piercing).
// Returns true if a non-trivial separator `out_sep` (local indices) is found.
inline bool FindFlowCutterSeparator(const std::vector<std::vector<int32_t>>& local_adj,
                                    uint32_t num_pairs,
                                    int32_t imbal_pm,
                                    std::vector<int32_t>& out_sep) {
    out_sep.clear();
    const int32_t k = static_cast<int32_t>(local_adj.size());
    if (k <= 4) return false;

    // Max allowed side size: floor(k * (500 + imbal_pm / 2) / 1000).
    // For imbalance = 0.33 (imbal_pm = 330), max_side = floor(0.665 * k).
    int32_t max_side = static_cast<int32_t>((static_cast<int64_t>(k) * (500 + imbal_pm / 2)) / 1000);
    if (max_side < (k + 1) / 2) max_side = (k + 1) / 2;
    if (max_side >= k - 1) max_side = k - 2;
    int32_t min_side = k - max_side;
    if (min_side < 1) min_side = 1;

    const uint32_t pairs = (num_pairs == 0u) ? 1u : ((num_pairs > 32u) ? 32u : num_pairs);

    // Deterministic pseudo-peripheral seeding via well-spaced seeds + 2-sweep BFS.
    std::vector<std::pair<int32_t, int32_t>> st_pairs;
    st_pairs.reserve(pairs);
    std::vector<int32_t> dist_s;
    std::vector<int32_t> dist_t;
    for (uint32_t p = 0u; p < pairs; ++p) {
        const int32_t seed = static_cast<int32_t>((static_cast<uint64_t>(p) * static_cast<uint64_t>(k)) / pairs);
        const int32_t s    = LocalBfsDist(seed, local_adj, dist_s);
        const int32_t t    = LocalBfsDist(s, local_adj, dist_s);
        if (s == t || dist_s[static_cast<size_t>(t)] < 2) continue;
        const int32_t lo = (s < t) ? s : t;
        const int32_t hi = (s < t) ? t : s;
        bool dup = false;
        for (const auto& ex : st_pairs) {
            if (ex.first == lo && ex.second == hi) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            st_pairs.push_back({lo, hi});
        }
    }
    if (st_pairs.empty()) return false;

    bool                 have_balanced  = false;
    int32_t              best_cut_size  = k + 1;
    int32_t              best_max_side  = k + 1;
    std::vector<int32_t> best_sep;

    // Fallback best unbalanced cut (minimizes |C| * k / min(|A|, |B|)).
    bool                 have_fallback  = false;
    int64_t              best_fb_score  = std::numeric_limits<int64_t>::max();
    std::vector<int32_t> fallback_sep;

    VertexSplitDinic     dinic;
    std::vector<int32_t> side_a;
    std::vector<int32_t> cut_c;
    std::vector<int32_t> side_bp;
    std::vector<int32_t> cut_cp;
    std::vector<int32_t> candidates;

    auto is_adj_to_set = [&](int32_t v, const std::vector<uint8_t>& mark) -> bool {
        if (mark[static_cast<size_t>(v)] != 0u) return true;
        for (int32_t nb : local_adj[static_cast<size_t>(v)]) {
            if (mark[static_cast<size_t>(nb)] != 0u) return true;
        }
        return false;
    };

    auto record_cut = [&](int32_t sz_a, int32_t sz_b, const std::vector<int32_t>& cut) {
        const int32_t c_sz = static_cast<int32_t>(cut.size());
        if (c_sz <= 0 || sz_a <= 0 || sz_b <= 0) return;
        const int32_t mx = (sz_a > sz_b) ? sz_a : sz_b;
        const int32_t mn = (sz_a < sz_b) ? sz_a : sz_b;
        if (mx <= max_side) {
            if (!have_balanced || c_sz < best_cut_size || (c_sz == best_cut_size && mx < best_max_side)) {
                have_balanced = true;
                best_cut_size = c_sz;
                best_max_side = mx;
                best_sep      = cut;
            }
        } else if (!have_balanced) {
            const int64_t score = (static_cast<int64_t>(c_sz) * static_cast<int64_t>(k) * 16LL) / static_cast<int64_t>(mn);
            if (!have_fallback || score < best_fb_score) {
                have_fallback = true;
                best_fb_score = score;
                fallback_sep  = cut;
            }
        }
    };

    for (const auto& pr : st_pairs) {
        const int32_t s = pr.first;
        const int32_t t = pr.second;
        LocalBfsDist(s, local_adj, dist_s);
        LocalBfsDist(t, local_adj, dist_t);

        dinic.Init(k, local_adj);
        dinic.LockSource(s);
        dinic.LockSink(t);

        const int32_t max_steps = k;
        for (int32_t step = 0; step < max_steps; ++step) {
            const int32_t flow_cap = have_balanced ? best_cut_size : (k - 1);
            if (!dinic.PushToSaturation(flow_cap)) {
                break; // Flow already >= best known balanced cut size.
            }

            // Source-side min-cut (A, C, B) directly from dinic.level[].
            side_a.clear();
            cut_c.clear();
            int32_t sz_b = 0;
            for (int32_t v = 0; v < k; ++v) {
                const bool in_r  = dinic.level[static_cast<size_t>(2 * v)] >= 0;
                const bool out_r = dinic.level[static_cast<size_t>(2 * v + 1)] >= 0;
                if (out_r) {
                    side_a.push_back(v);
                } else if (in_r) {
                    cut_c.push_back(v);
                } else {
                    ++sz_b;
                }
            }
            const int32_t sz_a = static_cast<int32_t>(side_a.size());
            record_cut(sz_a, sz_b, cut_c);

            // Sink-side min-cut (A', C', B') from backward residual BFS.
            dinic.BfsReachSink();
            side_bp.clear();
            cut_cp.clear();
            int32_t sz_ap = 0;
            for (int32_t v = 0; v < k; ++v) {
                const bool in_rt  = dinic.rev_vis[static_cast<size_t>(2 * v)] != 0u;
                const bool out_rt = dinic.rev_vis[static_cast<size_t>(2 * v + 1)] != 0u;
                if (in_rt) {
                    side_bp.push_back(v);
                } else if (out_rt) {
                    cut_cp.push_back(v);
                } else {
                    ++sz_ap;
                }
            }
            const int32_t sz_bp = static_cast<int32_t>(side_bp.size());
            record_cut(sz_ap, sz_bp, cut_cp);

            // If both sides already satisfy balance, no further piercing needed for this pair.
            if ((sz_a <= max_side && sz_b <= max_side) || (sz_ap <= max_side && sz_bp <= max_side)) {
                break;
            }

            // Grow the smaller side: absorb its interior and pierce its cut frontier.
            const bool grow_src = (sz_a <= sz_bp);
            auto try_pierce = [&](bool on_source) -> bool {
                const auto& interior = on_source ? side_a : side_bp;
                const auto& frontier = on_source ? cut_c : cut_cp;
                const auto& opp_set  = on_source ? dinic.in_snk : dinic.in_src;
                const auto& opp_dist = on_source ? dist_t : dist_s;
                const auto& own_dist = on_source ? dist_s : dist_t;
                const int32_t cur_sz = static_cast<int32_t>(interior.size());

                for (int32_t u : interior) {
                    if (!is_adj_to_set(u, opp_set)) {
                        if (on_source) dinic.LockSource(u);
                        else dinic.LockSink(u);
                    }
                }

                candidates.clear();
                for (int32_t p : frontier) {
                    if (!is_adj_to_set(p, opp_set)) {
                        candidates.push_back(p);
                    }
                }
                if (candidates.empty()) return false;

                // Sort candidates: prefer non-augmenting (outside opposite reach), farthest from opposite terminal,
                // closest to own terminal, lowest local ID.
                std::sort(candidates.begin(), candidates.end(), [&](int32_t a, int32_t b) {
                    const int32_t da = opp_dist[static_cast<size_t>(a)] - own_dist[static_cast<size_t>(a)];
                    const int32_t db = opp_dist[static_cast<size_t>(b)] - own_dist[static_cast<size_t>(b)];
                    if (da != db) return da > db;
                    if (opp_dist[static_cast<size_t>(a)] != opp_dist[static_cast<size_t>(b)]) {
                        return opp_dist[static_cast<size_t>(a)] > opp_dist[static_cast<size_t>(b)];
                    }
                    return a < b;
                });

                // Adaptive step size: pierce 1 vertex near balance, small batch when far from balance.
                int32_t pierce_cnt = 1;
                if (k > 256 && cur_sz * 2 < min_side) {
                    const int32_t gap = min_side - cur_sz;
                    const int32_t c_n = static_cast<int32_t>(candidates.size());
                    pierce_cnt        = c_n / 4;
                    if (pierce_cnt > gap / 6) pierce_cnt = gap / 6;
                    if (pierce_cnt < 1) pierce_cnt = 1;
                    if (pierce_cnt > c_n) pierce_cnt = c_n;
                }
                for (int32_t i = 0; i < pierce_cnt; ++i) {
                    if (on_source) dinic.LockSource(candidates[static_cast<size_t>(i)]);
                    else dinic.LockSink(candidates[static_cast<size_t>(i)]);
                }
                return true;
            };

            if (!try_pierce(grow_src)) {
                if (!try_pierce(!grow_src)) {
                    break;
                }
            }
        }
    }

    if (have_balanced) {
        out_sep = std::move(best_sep);
        return true;
    }
    if (have_fallback) {
        out_sep = std::move(fallback_sep);
        return true;
    }
    return false;
}

// Finds a balanced vertex separator using 4-axis (x, y, x+y, x-y) InertialFlow Dinic.
inline bool FindInertialFlowSeparator(const std::vector<int32_t>& sub_nodes,
                                      const std::vector<std::vector<int32_t>>& local_adj,
                                      const CchCoord2D* coords,
                                      int32_t imbal_pm,
                                      std::vector<int32_t>& out_sep) {
    out_sep.clear();
    const int32_t k = static_cast<int32_t>(sub_nodes.size());
    if (k <= 4 || !coords) return false;

    int32_t side_sz = static_cast<int32_t>((static_cast<int64_t>(k) * imbal_pm) / 1000);
    if (side_sz < 1) side_sz = 1;
    if (side_sz * 2 >= k) side_sz = (k - 1) / 2;
    if (side_sz < 1) return false;

    std::vector<int32_t> order(static_cast<size_t>(k));
    std::vector<int64_t> proj(static_cast<size_t>(k));
    std::vector<uint8_t> is_t(static_cast<size_t>(k), 0u);
    std::vector<int32_t> cur_cut;

    bool                 have_best = false;
    int32_t              best_sz   = k + 1;
    int32_t              best_max  = k + 1;
    std::vector<int32_t> best_sep;

    VertexSplitDinic dinic;

    for (int axis = 0; axis < 4; ++axis) {
        for (int32_t i = 0; i < k; ++i) {
            order[static_cast<size_t>(i)] = i;
            const CchCoord2D c = coords[sub_nodes[static_cast<size_t>(i)]];
            const int64_t    x = static_cast<int64_t>(c.x);
            const int64_t    y = static_cast<int64_t>(c.y);
            if (axis == 0) proj[static_cast<size_t>(i)] = x;
            else if (axis == 1) proj[static_cast<size_t>(i)] = y;
            else if (axis == 2) proj[static_cast<size_t>(i)] = x + y;
            else proj[static_cast<size_t>(i)] = x - y;
        }

        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const int64_t pa = proj[static_cast<size_t>(a)];
            const int64_t pb = proj[static_cast<size_t>(b)];
            if (pa != pb) return pa < pb;
            return sub_nodes[static_cast<size_t>(a)] < sub_nodes[static_cast<size_t>(b)];
        });

        // Skip degenerate axis where all projections are equal.
        if (proj[static_cast<size_t>(order.front())] == proj[static_cast<size_t>(order.back())]) {
            continue;
        }

        std::fill(is_t.begin(), is_t.end(), static_cast<uint8_t>(0u));
        for (int32_t i = k - side_sz; i < k; ++i) {
            is_t[static_cast<size_t>(order[static_cast<size_t>(i)])] = 1u;
        }

        dinic.Init(k, local_adj);
        int32_t locked_s = 0;
        for (int32_t i = 0; i < side_sz; ++i) {
            const int32_t u = order[static_cast<size_t>(i)];
            // Demote source vertex if directly adjacent to a sink vertex (e.g. long sea-lane / wormhole).
            bool touches_t = false;
            for (int32_t nb : local_adj[static_cast<size_t>(u)]) {
                if (is_t[static_cast<size_t>(nb)] != 0u) {
                    touches_t = true;
                    break;
                }
            }
            if (!touches_t) {
                dinic.LockSource(u);
                ++locked_s;
            }
        }
        int32_t locked_t = 0;
        for (int32_t i = k - side_sz; i < k; ++i) {
            dinic.LockSink(order[static_cast<size_t>(i)]);
            ++locked_t;
        }
        if (locked_s == 0 || locked_t == 0) continue;

        const int32_t flow_cap = have_best ? best_sz : (k - 1);
        if (!dinic.PushToSaturation(flow_cap)) continue;

        cur_cut.clear();
        int32_t sz_a = 0;
        int32_t sz_b = 0;
        for (int32_t v = 0; v < k; ++v) {
            const bool in_r  = dinic.level[static_cast<size_t>(2 * v)] >= 0;
            const bool out_r = dinic.level[static_cast<size_t>(2 * v + 1)] >= 0;
            if (out_r) {
                ++sz_a;
            } else if (in_r) {
                cur_cut.push_back(v);
            } else {
                ++sz_b;
            }
        }
        const int32_t c_sz = static_cast<int32_t>(cur_cut.size());
        const int32_t mx   = (sz_a > sz_b) ? sz_a : sz_b;
        if (c_sz > 0 && sz_a > 0 && sz_b > 0) {
            if (!have_best || c_sz < best_sz || (c_sz == best_sz && mx < best_max)) {
                have_best = true;
                best_sz   = c_sz;
                best_max  = mx;
                best_sep  = cur_cut;
            }
        }
    }

    if (have_best) {
        out_sep = std::move(best_sep);
        return true;
    }
    return false;
}

// Recursive nested dissection driver.
// Emits child components first (lower contraction rank), separator vertices last (higher rank).
inline void NestedDissectionRecurse(const std::vector<int32_t>& sub_nodes,
                                    const std::vector<std::vector<int32_t>>& global_adj,
                                    std::vector<int32_t>& global_to_local,
                                    const CchCoord2D* coords,
                                    uint32_t num_pairs,
                                    int32_t imbal_pm,
                                    std::vector<int32_t>& out_order) {
    static constexpr int32_t kBaseCaseLimit = 64;
    const int32_t            k              = static_cast<int32_t>(sub_nodes.size());
    if (k <= 0) return;

    std::vector<std::vector<int32_t>> comps;
    ExtractComponents(sub_nodes, global_adj, global_to_local, comps);
    if (comps.size() > 1u) {
        for (const auto& c : comps) {
            NestedDissectionRecurse(c, global_adj, global_to_local, coords, num_pairs, imbal_pm, out_order);
        }
        return;
    }

    std::vector<std::vector<int32_t>> local_adj;
    BuildLocalAdj(sub_nodes, global_adj, global_to_local, local_adj);

    if (k <= kBaseCaseLimit) {
        EmitMinimumDegreeSubgraph(sub_nodes, local_adj, out_order);
        return;
    }

    std::vector<int32_t> sep_local;
    bool                 found = false;
    if (coords) {
        found = FindInertialFlowSeparator(sub_nodes, local_adj, coords, imbal_pm, sep_local);
        if (!found) {
            found = FindFlowCutterSeparator(local_adj, 2u, 330, sep_local);
        }
    } else {
        found = FindFlowCutterSeparator(local_adj, num_pairs, imbal_pm, sep_local);
    }

    if (!found || sep_local.empty() || static_cast<int32_t>(sep_local.size()) >= k) {
        EmitMinimumDegreeSubgraph(sub_nodes, local_adj, out_order);
        return;
    }

    std::vector<uint8_t> in_sep(static_cast<size_t>(k), 0u);
    std::vector<int32_t> sep_orig;
    sep_orig.reserve(sep_local.size());
    for (int32_t lv : sep_local) {
        in_sep[static_cast<size_t>(lv)] = 1u;
        sep_orig.push_back(sub_nodes[static_cast<size_t>(lv)]);
    }
    std::sort(sep_orig.begin(), sep_orig.end());

    std::vector<int32_t> rem_orig;
    rem_orig.reserve(static_cast<size_t>(k) - sep_orig.size());
    for (int32_t i = 0; i < k; ++i) {
        if (in_sep[static_cast<size_t>(i)] == 0u) {
            rem_orig.push_back(sub_nodes[static_cast<size_t>(i)]);
        }
    }

    // Recurse on V_s \ S first (lower contraction ranks).
    if (!rem_orig.empty()) {
        NestedDissectionRecurse(rem_orig, global_adj, global_to_local, coords, num_pairs, imbal_pm, out_order);
    }

    // Emit separator S last (higher contraction ranks), ordered deterministically by induced MD.
    std::vector<std::vector<int32_t>> sep_local_adj;
    BuildLocalAdj(sep_orig, global_adj, global_to_local, sep_local_adj);
    EmitMinimumDegreeSubgraph(sep_orig, sep_local_adj, out_order);
}

} // namespace detail

// 100% integer deterministic FlowCutter nested dissection ordering.
// Output `out_order[r]` is the original vertex ID contracted at rank `r` (0..n-1).
inline bool ComputeFlowCutterOrder(int32_t n,
                                   const CchUndirectedEdge* edges,
                                   size_t m,
                                   std::vector<int32_t>& out_order,
                                   uint32_t num_pairs = 8u,
                                   double imbalance   = 0.33) {
    out_order.clear();
    if (n <= 0) return false;
    if (m > 0u && !edges) return false;

    double clamped = std::isnan(imbalance) ? 0.33 : imbalance;
    if (!(clamped >= 0.02)) clamped = 0.02;
    if (!(clamped <= 0.49)) clamped = 0.49;
    const int32_t imbal_pm = static_cast<int32_t>(clamped * 1000.0 + 0.5);

    std::vector<std::vector<int32_t>> global_adj;
    detail::BuildGlobalAdj(n, edges, m, global_adj);

    std::vector<int32_t> all_nodes(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) all_nodes[static_cast<size_t>(i)] = i;

    std::vector<int32_t> global_to_local(static_cast<size_t>(n), -1);
    out_order.reserve(static_cast<size_t>(n));
    detail::NestedDissectionRecurse(all_nodes, global_adj, global_to_local, nullptr, num_pairs, imbal_pm, out_order);
    return static_cast<int32_t>(out_order.size()) == n;
}

inline bool ComputeFlowCutterOrder(int32_t n,
                                   const std::vector<CchUndirectedEdge>& edges,
                                   std::vector<int32_t>& out_order,
                                   uint32_t num_pairs = 8u,
                                   double imbalance   = 0.33) {
    return ComputeFlowCutterOrder(n, edges.empty() ? nullptr : edges.data(), edges.size(), out_order, num_pairs, imbalance);
}

// 4-axis (x, y, x+y, x-y) integer InertialFlow nested dissection ordering.
// Output `out_order[r]` is the original vertex ID contracted at rank `r` (0..n-1).
inline bool ComputeInertialFlowOrder(int32_t n,
                                     const CchUndirectedEdge* edges,
                                     size_t m,
                                     const CchCoord2D* coords,
                                     std::vector<int32_t>& out_order,
                                     double imbalance = 0.34) {
    out_order.clear();
    if (n <= 0 || !coords) return false;
    if (m > 0u && !edges) return false;

    double clamped = std::isnan(imbalance) ? 0.34 : imbalance;
    if (!(clamped >= 0.05)) clamped = 0.05;
    if (!(clamped <= 0.45)) clamped = 0.45;
    const int32_t imbal_pm = static_cast<int32_t>(clamped * 1000.0 + 0.5);

    std::vector<std::vector<int32_t>> global_adj;
    detail::BuildGlobalAdj(n, edges, m, global_adj);

    std::vector<int32_t> all_nodes(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) all_nodes[static_cast<size_t>(i)] = i;

    std::vector<int32_t> global_to_local(static_cast<size_t>(n), -1);
    out_order.reserve(static_cast<size_t>(n));
    detail::NestedDissectionRecurse(all_nodes, global_adj, global_to_local, coords, 2u, imbal_pm, out_order);
    return static_cast<int32_t>(out_order.size()) == n;
}

inline bool ComputeInertialFlowOrder(int32_t n,
                                     const std::vector<CchUndirectedEdge>& edges,
                                     const std::vector<CchCoord2D>& coords,
                                     std::vector<int32_t>& out_order,
                                     double imbalance = 0.34) {
    if (static_cast<int32_t>(coords.size()) != n) {
        out_order.clear();
        return false;
    }
    return ComputeInertialFlowOrder(
        n, edges.empty() ? nullptr : edges.data(), edges.size(), coords.data(), out_order, imbalance);
}

} // namespace algo_core

namespace eng::algo {
using ::algo_core::CchCoord2D;
using ::algo_core::ComputeFlowCutterOrder;
using ::algo_core::ComputeInertialFlowOrder;
} // namespace eng::algo
