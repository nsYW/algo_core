#pragma once

#include "flat_dary_heap.h"

#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(_M_X64) || defined(__SSE2__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define ALGO_CORE_ALT_HAS_SSE2 1
#else
#define ALGO_CORE_ALT_HAS_SSE2 0
#endif

namespace algo_core {

struct AltDirectedEdge {
    int32_t dst    = 0;
    int64_t weight = 0LL;
};

template <uint32_t MaxLandmarks = 8u>
struct AltLandmarks {
    static_assert(MaxLandmarks >= 1u && MaxLandmarks <= 64u,
                  "AltLandmarks MaxLandmarks must be in [1, 64]");

    static constexpr int64_t  kInf         = (1LL << 60);
    static constexpr uint32_t kStride      = (MaxLandmarks + 3u) & ~3u;
    static constexpr int32_t  kInf32       = 0x7FFFFFFF;
    static constexpr int64_t  kMaxFinite32 = 0x7FFFFFFELL;

    int32_t              num_primary_nodes = 0;
    int32_t              total_nodes       = 0;
    int32_t              num_landmarks     = 0;
    bool                 valid             = false;
    uint32_t             active_stride_    = 0u;
    bool                 use_i32_nm_       = true;
    // Node-major distance tables: [u * kStride + k], keeping all landmarks for node u
    // packed into 1-2 contiguous cache lines for baseline SSE2 SIMD lower-bound queries.
    std::vector<int32_t> fwd_nm_;   // dist(L_k -> u)
    std::vector<int32_t> rev_nm_;   // dist(u -> L_k)
    // Lazy 64-bit node-major fallback used only if any finite graph distance exceeds INT32_MAX - 1.
    std::vector<int64_t> fwd_nm64_;
    std::vector<int64_t> rev_nm64_;

    void Clear() noexcept {
        num_primary_nodes = 0;
        total_nodes       = 0;
        num_landmarks     = 0;
        valid             = false;
        active_stride_    = 0u;
        use_i32_nm_       = true;
        fwd_nm_.clear();
        rev_nm_.clear();
        fwd_nm64_.clear();
        rev_nm64_.clear();
    }

    static void RunLowerBoundDijkstra(int32_t node_count,
                                      int32_t src,
                                      const int32_t* off,
                                      const AltDirectedEdge* edges,
                                      int64_t* out_dist) noexcept {
        for (int32_t i = 0; i < node_count; ++i) {
            out_dist[i] = kInf;
        }
        if (src < 0 || src >= node_count || !off) return;

        eng::algo::FlatDaryHeap<int64_t, int32_t, 4> heap(static_cast<size_t>(node_count));
        out_dist[src] = 0LL;
        heap.Push(0LL, src);

        while (!heap.Empty()) {
            const auto top = heap.Pop();
            const int64_t d = top.key;
            const int32_t u = top.val;
            if (d != out_dist[u]) continue;
            const int32_t eb = off[u];
            const int32_t ee = off[u + 1];
            if (eb < ee && !edges) continue;
            for (int32_t e = eb; e < ee; ++e) {
                const int32_t v  = edges[e].dst;
                const int64_t w  = edges[e].weight;
                if (w < 0LL || w >= kInf || d >= kInf - w || v < 0 || v >= node_count) continue;
                const int64_t nd = d + w;
                if (nd < out_dist[v]) {
                    out_dist[v] = nd;
                    heap.Push(nd, v);
                }
            }
        }
    }

    // Builds up to MaxLandmarks directed landmarks using highest-degree seed + farthest-point selection.
    // Landmarks are chosen from [0, primary_nodes); distances are computed over [0, total_node_count).
    int32_t Build(int32_t primary_nodes,
                  int32_t total_node_count,
                  const int32_t* fwd_off,
                  const AltDirectedEdge* fwd_edges) noexcept {
        Clear();
        if (primary_nodes <= 0 || total_node_count < primary_nodes || !fwd_off) return 0;
        const int32_t total_edges = fwd_off[total_node_count];
        if (total_edges < 0 || (total_edges > 0 && !fwd_edges)) return 0;

        num_primary_nodes = primary_nodes;
        total_nodes       = total_node_count;

        const size_t tn = static_cast<size_t>(total_node_count);
        const size_t pn = static_cast<size_t>(primary_nodes);

        std::vector<int32_t> rev_deg(tn, 0);
        for (int32_t u = 0; u < total_node_count; ++u) {
            const int32_t eb = fwd_off[u];
            const int32_t ee = fwd_off[u + 1];
            for (int32_t e = eb; e < ee; ++e) {
                const int32_t v = fwd_edges[e].dst;
                if (v >= 0 && v < total_node_count) {
                    ++rev_deg[static_cast<size_t>(v)];
                }
            }
        }
        std::vector<int32_t> rev_off(tn + 1u, 0);
        for (size_t i = 0u; i < tn; ++i) {
            rev_off[i + 1u] = rev_off[i] + rev_deg[i];
        }
        std::vector<AltDirectedEdge> rev_edges(static_cast<size_t>(rev_off[tn]));
        std::vector<int32_t> rev_cur = rev_off;
        for (int32_t u = 0; u < total_node_count; ++u) {
            const int32_t eb = fwd_off[u];
            const int32_t ee = fwd_off[u + 1];
            for (int32_t e = eb; e < ee; ++e) {
                const int32_t v = fwd_edges[e].dst;
                if (v >= 0 && v < total_node_count) {
                    const int32_t pos = rev_cur[static_cast<size_t>(v)]++;
                    rev_edges[static_cast<size_t>(pos)] = AltDirectedEdge{u, fwd_edges[e].weight};
                }
            }
        }

        const int32_t max_k = (primary_nodes < static_cast<int32_t>(MaxLandmarks))
                                  ? primary_nodes
                                  : static_cast<int32_t>(MaxLandmarks);
        fwd_nm_.assign(tn * static_cast<size_t>(kStride), kInf32);
        rev_nm_.assign(tn * static_cast<size_t>(kStride), kInf32);
        use_i32_nm_ = true;

        std::vector<int64_t> tmp_fwd(tn, kInf);
        std::vector<int64_t> tmp_rev(tn, kInf);
        std::vector<int64_t> min_dist(pn, kInf);
        std::vector<uint8_t> used(pn, 0u);

        int32_t seed     = 0;
        int32_t best_deg = -1;
        for (int32_t u = 0; u < primary_nodes; ++u) {
            const int32_t deg = fwd_off[u + 1] - fwd_off[u];
            if (deg > best_deg) {
                best_deg = deg;
                seed     = u;
            }
        }

        int32_t built_k = 0;
        int32_t cur_lm  = seed;
        const AltDirectedEdge* const rev_edge_ptr = rev_edges.empty() ? nullptr : rev_edges.data();

        for (int32_t k = 0; k < max_k; ++k) {
            if (cur_lm < 0 || cur_lm >= primary_nodes || used[static_cast<size_t>(cur_lm)] != 0u) break;
            used[static_cast<size_t>(cur_lm)] = 1u;

            int64_t* const df = tmp_fwd.data();
            int64_t* const dr = tmp_rev.data();
            RunLowerBoundDijkstra(total_node_count, cur_lm, fwd_off, fwd_edges, df);
            RunLowerBoundDijkstra(total_node_count, cur_lm, rev_off.data(), rev_edge_ptr, dr);

            if (use_i32_nm_) {
                bool overflow32 = false;
                for (size_t u = 0u; u < tn; ++u) {
                    if ((df[u] < kInf && df[u] > kMaxFinite32) ||
                        (dr[u] < kInf && dr[u] > kMaxFinite32)) {
                        overflow32 = true;
                        break;
                    }
                }
                if (overflow32) {
                    fwd_nm64_.assign(tn * static_cast<size_t>(kStride), kInf);
                    rev_nm64_.assign(tn * static_cast<size_t>(kStride), kInf);
                    for (size_t u = 0u; u < tn; ++u) {
                        const size_t base = u * static_cast<size_t>(kStride);
                        for (int32_t prev_k = 0; prev_k < built_k; ++prev_k) {
                            const int32_t pf = fwd_nm_[base + static_cast<size_t>(prev_k)];
                            const int32_t pr = rev_nm_[base + static_cast<size_t>(prev_k)];
                            fwd_nm64_[base + static_cast<size_t>(prev_k)] = (pf == kInf32) ? kInf : static_cast<int64_t>(pf);
                            rev_nm64_[base + static_cast<size_t>(prev_k)] = (pr == kInf32) ? kInf : static_cast<int64_t>(pr);
                        }
                    }
                    fwd_nm_.clear();
                    rev_nm_.clear();
                    use_i32_nm_ = false;
                }
            }

            if (use_i32_nm_) {
                for (size_t u = 0u; u < tn; ++u) {
                    const size_t idx = u * static_cast<size_t>(kStride) + static_cast<size_t>(k);
                    fwd_nm_[idx] = (df[u] >= kInf) ? kInf32 : static_cast<int32_t>(df[u]);
                    rev_nm_[idx] = (dr[u] >= kInf) ? kInf32 : static_cast<int32_t>(dr[u]);
                }
            } else {
                for (size_t u = 0u; u < tn; ++u) {
                    const size_t idx = u * static_cast<size_t>(kStride) + static_cast<size_t>(k);
                    fwd_nm64_[idx] = df[u];
                    rev_nm64_[idx] = dr[u];
                }
            }
            ++built_k;

            for (int32_t u = 0; u < primary_nodes; ++u) {
                const int64_t d = (df[u] < dr[u]) ? df[u] : dr[u];
                if (d < min_dist[static_cast<size_t>(u)]) {
                    min_dist[static_cast<size_t>(u)] = d;
                }
            }

            int32_t next_finite  = -1;
            int64_t best_finite  = -1LL;
            int32_t next_unreach = -1;
            for (int32_t u = 0; u < primary_nodes; ++u) {
                if (used[static_cast<size_t>(u)] != 0u) continue;
                const int64_t md = min_dist[static_cast<size_t>(u)];
                if (md < kInf) {
                    if (md > best_finite) {
                        best_finite = md;
                        next_finite = u;
                    }
                } else if (next_unreach < 0) {
                    const int32_t deg = fwd_off[u + 1] - fwd_off[u];
                    if (deg > 0) next_unreach = u;
                }
            }
            cur_lm = (next_finite >= 0 && best_finite > 0LL)
                         ? next_finite
                         : ((next_unreach >= 0) ? next_unreach : next_finite);
        }

        num_landmarks = built_k;
        active_stride_ = (static_cast<uint32_t>(built_k) + 3u) & ~3u;
        valid         = (built_k > 0);
        return built_k;
    }

    int32_t Build(int32_t primary_nodes,
                  int32_t total_node_count,
                  const std::vector<int32_t>& fwd_off,
                  const std::vector<AltDirectedEdge>& fwd_edges) noexcept {
        if (primary_nodes <= 0 || total_node_count < primary_nodes ||
            fwd_off.size() < static_cast<size_t>(total_node_count) + 1u) {
            Clear();
            return 0;
        }
        const int32_t total_edges = fwd_off[static_cast<size_t>(total_node_count)];
        if (total_edges < 0 || static_cast<size_t>(total_edges) > fwd_edges.size()) {
            Clear();
            return 0;
        }
        return Build(primary_nodes,
                     total_node_count,
                     fwd_off.data(),
                     fwd_edges.empty() ? nullptr : fwd_edges.data());
    }

#if ALGO_CORE_ALT_HAS_SSE2
    // Exact branchless baseline SSE2 signed 32-bit max (no SSE4.1 _mm_max_epi32 required).
    [[nodiscard]] static __forceinline __m128i Sse2MaxEpi32(__m128i a, __m128i b) noexcept {
        const __m128i gt = _mm_cmpgt_epi32(a, b);
        return _mm_or_si128(_mm_and_si128(gt, a), _mm_andnot_si128(gt, b));
    }
#endif

    // Admissible & consistent directed ALT lower bound for dist(u -> goal).
    // Returns kInf when landmark reachability provably implies goal is unreachable from u.
    [[nodiscard]] __forceinline int64_t ComputeLowerBound(int32_t u, int32_t goal) const noexcept {
        if (!valid || u == goal) return 0LL;
        if (u < 0 || u >= total_nodes || goal < 0 || goal >= total_nodes) return 0LL;

        const size_t u_off = static_cast<size_t>(u) * static_cast<size_t>(kStride);
        const size_t g_off = static_cast<size_t>(goal) * static_cast<size_t>(kStride);

        if (use_i32_nm_) {
            const int32_t* const uf = fwd_nm_.data() + u_off;
            const int32_t* const gf = fwd_nm_.data() + g_off;
            const int32_t* const ur = rev_nm_.data() + u_off;
            const int32_t* const gr = rev_nm_.data() + g_off;

#if ALGO_CORE_ALT_HAS_SSE2
            const __m128i vinf = _mm_set1_epi32(kInf32);
            __m128i vmax       = _mm_setzero_si128();
            __m128i vunreach   = _mm_setzero_si128();

            for (uint32_t k = 0u; k < active_stride_; k += 4u) {
                const __m128i vu_f = _mm_loadu_si128(reinterpret_cast<const __m128i*>(uf + k));
                const __m128i vg_f = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gf + k));
                const __m128i vu_r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ur + k));
                const __m128i vg_r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gr + k));

                // Forward unreachable: dg_f == kInf32 && du_f < kInf32
                const __m128i unreach_f = _mm_andnot_si128(_mm_cmpeq_epi32(vu_f, vinf),
                                                           _mm_cmpeq_epi32(vg_f, vinf));
                // Reverse unreachable: dg_r < kInf32 && du_r == kInf32
                const __m128i unreach_r = _mm_andnot_si128(_mm_cmpeq_epi32(vg_r, vinf),
                                                           _mm_cmpeq_epi32(vu_r, vinf));
                vunreach = _mm_or_si128(vunreach, _mm_or_si128(unreach_f, unreach_r));

                // All stored entries are in [0, kInf32], so a - b never overflows signed int32_t.
                // Any unreachable non-terminal lane yields <= 0 and is dominated by vmax >= 0.
                const __m128i diff_f = _mm_sub_epi32(vg_f, vu_f);
                const __m128i diff_r = _mm_sub_epi32(vu_r, vg_r);
                vmax = Sse2MaxEpi32(vmax, Sse2MaxEpi32(diff_f, diff_r));
            }

            if (_mm_movemask_epi8(vunreach) != 0) {
                return kInf;
            }
            const __m128i shuf1 = _mm_shuffle_epi32(vmax, _MM_SHUFFLE(1, 0, 3, 2));
            vmax                = Sse2MaxEpi32(vmax, shuf1);
            const __m128i shuf2 = _mm_shuffle_epi32(vmax, _MM_SHUFFLE(2, 3, 0, 1));
            vmax                = Sse2MaxEpi32(vmax, shuf2);
            return static_cast<int64_t>(_mm_cvtsi128_si32(vmax));
#else
            int32_t h32 = 0;
            for (int32_t k = 0; k < num_landmarks; ++k) {
                const int32_t dg_f = gf[k];
                const int32_t du_f = uf[k];
                if (dg_f < kInf32) {
                    if (du_f < kInf32) {
                        const int32_t diff = dg_f - du_f;
                        if (diff > h32) h32 = diff;
                    }
                } else if (du_f < kInf32) {
                    return kInf;
                }

                const int32_t dg_r = gr[k];
                const int32_t du_r = ur[k];
                if (dg_r < kInf32) {
                    if (du_r < kInf32) {
                        const int32_t diff = du_r - dg_r;
                        if (diff > h32) h32 = diff;
                    } else {
                        return kInf;
                    }
                }
            }
            return static_cast<int64_t>(h32);
#endif
        }

        int64_t h = 0LL;
        const int64_t* const uf64 = fwd_nm64_.data() + u_off;
        const int64_t* const gf64 = fwd_nm64_.data() + g_off;
        const int64_t* const ur64 = rev_nm64_.data() + u_off;
        const int64_t* const gr64 = rev_nm64_.data() + g_off;

        for (int32_t k = 0; k < num_landmarks; ++k) {
            const int64_t dg_f = gf64[k];
            const int64_t du_f = uf64[k];
            if (dg_f < kInf) {
                if (du_f < kInf) {
                    const int64_t diff = dg_f - du_f;
                    if (diff > h) h = diff;
                }
            } else if (du_f < kInf) {
                return kInf;
            }

            const int64_t dg_r = gr64[k];
            const int64_t du_r = ur64[k];
            if (dg_r < kInf) {
                if (du_r < kInf) {
                    const int64_t diff = du_r - dg_r;
                    if (diff > h) h = diff;
                } else {
                    return kInf;
                }
            }
        }
        return h;
    }
};

struct AltAStarKey {
    int64_t f_score  = 0LL;
    int64_t g_score  = 0LL;
    int32_t depth    = 0;
    uint8_t tie_prio = 0u;
    uint8_t pad[3]{};

    __forceinline bool operator<(const AltAStarKey& o) const noexcept {
        if (f_score != o.f_score) return f_score < o.f_score;
        if (g_score != o.g_score) return g_score < o.g_score;
        if (tie_prio != o.tie_prio) return tie_prio < o.tie_prio;
        return depth < o.depth;
    }
};

// Reusable indexed 4-ary A* scratch workspace with O(1) epoch reset (TLS-safe, no alignas).
struct AltAStarScratch {
    static constexpr uint8_t kUnvisited = 0u;
    static constexpr uint8_t kOpen      = 1u;
    static constexpr uint8_t kClosed    = 2u;

    using HeapType  = eng::algo::Indexed4AryHeap<AltAStarKey, uint32_t>;
    using HeapEntry = HeapType::Entry;

    bool                         in_use = false;
    HeapType                     open_heap;
    eng::algo::EpochArray<uint8_t> node_state;
    eng::algo::EpochArray<int64_t> g_cost;
    eng::algo::EpochArray<int32_t> parent_id;
    eng::algo::EpochArray<int32_t> depth;

    bool Prepare(uint32_t total_nodes) noexcept {
        if (total_nodes == 0u) return false;
        const size_t n = static_cast<size_t>(total_nodes);
        if (node_state.Size() < n) {
            node_state.Resize(n);
            g_cost.Resize(n);
            parent_id.Resize(n);
            depth.Resize(n);
            open_heap.ResizeIndex(n);
            open_heap.ReserveHeap(n + 16u);
        }
        open_heap.BeginEpoch();
        node_state.BeginEpoch();
        g_cost.BeginEpoch();
        parent_id.BeginEpoch();
        depth.BeginEpoch();
        return true;
    }

    [[nodiscard]] __forceinline uint8_t GetState(uint32_t id) const noexcept {
        return node_state.GetOr(id, kUnvisited);
    }

    __forceinline void SetClosed(uint32_t id) noexcept {
        node_state.Set(id, kClosed);
    }

    __forceinline bool PushOrDecrease(uint32_t id,
                                      int64_t f_val,
                                      int64_t g_val,
                                      int32_t d_val,
                                      uint8_t tie_prio = 0u,
                                      int32_t parent = -1) {
        const AltAStarKey key{f_val, g_val, d_val, tie_prio, {0u, 0u, 0u}};
        if (!open_heap.PushOrDecrease(id, key)) {
            return false;
        }
        node_state.Set(id, kOpen);
        g_cost.Set(id, g_val);
        parent_id.Set(id, parent);
        depth.Set(id, d_val);
        return true;
    }

    [[nodiscard]] __forceinline bool Empty() const noexcept { return open_heap.Empty(); }
    [[nodiscard]] __forceinline HeapEntry PopMin() noexcept { return open_heap.Pop(); }
};

} // namespace algo_core

namespace eng::algo {
using ::algo_core::AltDirectedEdge;
using ::algo_core::AltLandmarks;
using ::algo_core::AltAStarKey;
using ::algo_core::AltAStarScratch;
} // namespace eng::algo
