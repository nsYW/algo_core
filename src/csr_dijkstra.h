#pragma once

#include "flat_dary_heap.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace algo_core {

using ::eng::algo::EpochArray;

struct CsrEdge64 {
    int64_t  w        = 0LL;
    uint32_t to       = 0u;
    uint32_t reserved = 0u;
};

struct CsrGraph {
    const uint32_t*  offsets   = nullptr;
    const CsrEdge64* edges     = nullptr;
    uint32_t         num_nodes = 0u;
    uint32_t         num_edges = 0u;

    [[nodiscard]] __forceinline bool HasValidBounds() const noexcept {
        return offsets != nullptr && (num_edges == 0u || edges != nullptr) &&
               offsets[0] == 0u && offsets[num_nodes] == num_edges;
    }

    [[nodiscard]] bool Valid() const noexcept {
        if (!HasValidBounds()) return false;
        for (uint32_t u = 0; u < num_nodes; ++u) {
            if (offsets[u] > offsets[u + 1u]) return false;
        }
        return true;
    }
};

struct CsrGraphData {
    std::vector<uint32_t>  offsets;
    std::vector<CsrEdge64> edges;

    void Clear() noexcept {
        offsets.clear();
        edges.clear();
    }

    [[nodiscard]] CsrGraph View() const noexcept {
        const uint32_t n = (offsets.size() > 1u) ? static_cast<uint32_t>(offsets.size() - 1u) : 0u;
        return CsrGraph{
            offsets.empty() ? nullptr : offsets.data(),
            edges.empty() ? nullptr : edges.data(),
            n,
            static_cast<uint32_t>(edges.size())
        };
    }
};

struct CsrDijkstraScratch {
    struct HeapItem {
        int64_t  dist = 0LL;
        uint32_t hops = 0u;
        uint32_t node = 0u;
    };

    uint32_t              epoch = 0u;
    std::vector<uint32_t> seen_epoch;
    std::vector<uint8_t>  settled;
    std::vector<int64_t>  dist;
    std::vector<uint32_t> hops;
    std::vector<int32_t>  heap_pos;
    std::vector<HeapItem> heap;

    static __forceinline bool Better(const HeapItem& a, const HeapItem& b) noexcept {
        return (a.dist < b.dist) || (a.dist == b.dist && a.hops < b.hops);
    }

    void EnsureCapacity(uint32_t num_nodes) {
        const size_t n = static_cast<size_t>(num_nodes);
        if (seen_epoch.size() < n) {
            seen_epoch.assign(n, 0u);
            settled.resize(n);
            dist.resize(n);
            hops.resize(n);
            heap_pos.resize(n);
            heap.resize(n);
            epoch = 0u;
        }
    }

    uint32_t NextEpoch() noexcept {
        ++epoch;
        if (epoch == 0u) {
            if (!seen_epoch.empty()) {
                std::memset(seen_epoch.data(), 0, seen_epoch.size() * sizeof(uint32_t));
            }
            epoch = 1u;
        }
        return epoch;
    }

    __forceinline void SiftUp(int32_t pos) noexcept {
        HeapItem* const h    = heap.data();
        int32_t* const  hpos = heap_pos.data();
        const HeapItem  item = h[pos];
        while (pos > 0) {
            const int32_t parent = (pos - 1) >> 2;
            if (!Better(item, h[parent])) break;
            h[pos] = h[parent];
            hpos[h[pos].node] = pos;
            pos = parent;
        }
        h[pos] = item;
        hpos[item.node] = pos;
    }

    __forceinline HeapItem PopMin(int32_t& heap_sz) noexcept {
        HeapItem* const h    = heap.data();
        int32_t* const  hpos = heap_pos.data();
        const HeapItem  top  = h[0];
        const int32_t   sz   = --heap_sz;
        if (sz > 0) {
            const HeapItem last = h[sz];
            int32_t pos = 0;
            for (;;) {
                const int32_t c0 = (pos << 2) + 1;
                if (c0 >= sz) break;
                int32_t best = c0;
                const int32_t c_end = (c0 + 4 < sz) ? (c0 + 4) : sz;
                for (int32_t c = c0 + 1; c < c_end; ++c) {
                    if (Better(h[c], h[best])) {
                        best = c;
                    }
                }
                if (!Better(h[best], last)) break;
                h[pos] = h[best];
                hpos[h[pos].node] = pos;
                pos = best;
            }
            h[pos] = last;
            hpos[last.node] = pos;
        }
        hpos[top.node] = -1;
        return top;
    }

    __forceinline void PushOrDecrease(uint32_t node, int64_t d, uint32_t hcnt, int32_t& heap_sz) noexcept {
        const int32_t cur = heap_pos[node];
        if (cur >= 0) {
            heap[static_cast<size_t>(cur)].dist = d;
            heap[static_cast<size_t>(cur)].hops = hcnt;
            SiftUp(cur);
        } else {
            const int32_t pos = heap_sz++;
            heap[static_cast<size_t>(pos)] = HeapItem{d, hcnt, node};
            heap_pos[node] = pos;
            SiftUp(pos);
        }
    }

    [[nodiscard]] __forceinline bool Reached(uint32_t node) const noexcept {
        return epoch != 0u && node < seen_epoch.size() && seen_epoch[node] == epoch;
    }

    [[nodiscard]] __forceinline int64_t Dist(uint32_t node) const noexcept {
        return dist[node];
    }

    [[nodiscard]] __forceinline uint32_t Hops(uint32_t node) const noexcept {
        return hops[node];
    }
};

inline bool RunCsrDijkstraFrom(const CsrGraph& g,
                               uint32_t src,
                               const uint8_t* target_mask,
                               int32_t target_count,
                               CsrDijkstraScratch& s,
                               bool only_targets_gt_src = false,
                               uint32_t* out_epoch = nullptr) noexcept {
    const auto fail = [&]() noexcept {
        s.NextEpoch();
        if (out_epoch) *out_epoch = 0u;
        return false;
    };
    if (src >= g.num_nodes || !g.HasValidBounds()) return fail();

    s.EnsureCapacity(g.num_nodes);
    const uint32_t ep = s.NextEpoch();
    if (out_epoch) *out_epoch = ep;

    uint32_t* const seen     = s.seen_epoch.data();
    uint8_t* const  settled  = s.settled.data();
    int64_t* const  dist     = s.dist.data();
    uint32_t* const hops     = s.hops.data();
    int32_t* const  heap_pos = s.heap_pos.data();

    seen[src]     = ep;
    settled[src]  = 0u;
    dist[src]     = 0LL;
    hops[src]     = 0u;
    heap_pos[src] = -1;

    if (target_mask != nullptr && target_count <= 0) {
        return true;
    }

    int32_t remaining = (target_mask != nullptr) ? target_count : -1;
    int32_t heap_sz   = 0;
    s.PushOrDecrease(src, 0LL, 0u, heap_sz);

    const uint32_t* const  csr_off   = g.offsets;
    const CsrEdge64* const csr_edges = g.edges;
    const uint32_t         num_nodes = g.num_nodes;

    while (heap_sz > 0) {
        const CsrDijkstraScratch::HeapItem top = s.PopMin(heap_sz);
        const uint32_t u = top.node;
        if (settled[u]) continue;
        settled[u] = 1u;

        if (remaining > 0 && target_mask[u] != 0u && (!only_targets_gt_src || u > src)) {
            if (--remaining == 0) break;
        }

        const uint32_t e_beg  = csr_off[u];
        const uint32_t e_end  = csr_off[u + 1u];
        if (e_beg > e_end || e_end > g.num_edges) return fail();
        const int64_t  u_dist = top.dist;
        const uint32_t nh     = top.hops + 1u;

        for (uint32_t e = e_beg; e < e_end; ++e) {
            const int64_t w = csr_edges[e].w;
            const uint32_t v = csr_edges[e].to;
            if (w < 0LL || v >= num_nodes) return fail();
            if (w > (std::numeric_limits<int64_t>::max)() - u_dist) continue;
            const int64_t nd = u_dist + w;
            if (seen[v] != ep) {
                seen[v]     = ep;
                settled[v]  = 0u;
                dist[v]     = nd;
                hops[v]     = nh;
                heap_pos[v] = -1;
                s.PushOrDecrease(v, nd, nh, heap_sz);
            } else if (!settled[v] && (nd < dist[v] || (nd == dist[v] && nh < hops[v]))) {
                dist[v] = nd;
                hops[v] = nh;
                s.PushOrDecrease(v, nd, nh, heap_sz);
            }
        }
    }
    return true;
}

}

namespace eng::algo {
using ::algo_core::CsrEdge64;
using ::algo_core::CsrGraph;
using ::algo_core::CsrGraphData;
using ::algo_core::CsrDijkstraScratch;
using ::algo_core::RunCsrDijkstraFrom;
}
