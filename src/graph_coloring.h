#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace algo_core {

struct GraphColoringResult {
    int32_t              num_nodes  = 0;
    int32_t              num_colors = 0;
    std::vector<int32_t> vertex_color;
    std::vector<int32_t> color_offsets;
    std::vector<int32_t> color_vertices;

    void Reserve(int32_t max_n) {
        if (max_n <= 0) return;
        const size_t un = static_cast<size_t>(max_n);
        vertex_color.reserve(un);
        color_offsets.reserve(un + 1u);
        color_vertices.reserve(un);
    }

    void Clear() noexcept {
        num_nodes  = 0;
        num_colors = 0;
        vertex_color.clear();
        color_offsets.clear();
        color_vertices.clear();
    }
};

struct GraphColoringWorkspace {
    struct HeapEntry {
        int32_t deg;
        int32_t u;
    };

    std::vector<int32_t>   cur_deg;
    std::vector<uint8_t>   removed;
    std::vector<HeapEntry> heap;
    std::vector<int32_t>   order;
    std::vector<uint32_t>  used_stamp;
    std::vector<int32_t>   bucket_cur;

    void Reserve(int32_t max_n, int32_t max_m) {
        if (max_n <= 0) return;
        const size_t un = static_cast<size_t>(max_n);
        const size_t um = static_cast<size_t>(max_m > 0 ? max_m : 0);
        cur_deg.reserve(un);
        removed.reserve(un);
        heap.reserve(un + um);
        order.reserve(un);
        used_stamp.reserve(un + 1u);
        bucket_cur.reserve(un);
    }
};

namespace detail {

inline void MinHeapPush(std::vector<GraphColoringWorkspace::HeapEntry>& heap,
                        int32_t deg,
                        int32_t u) {
    heap.push_back(GraphColoringWorkspace::HeapEntry{deg, u});
    size_t idx = heap.size() - 1u;
    while (idx > 0u) {
        const size_t p = (idx - 1u) >> 1u;
        if (heap[p].deg < heap[idx].deg ||
            (heap[p].deg == heap[idx].deg && heap[p].u <= heap[idx].u)) {
            break;
        }
        std::swap(heap[p], heap[idx]);
        idx = p;
    }
}

[[nodiscard]] inline GraphColoringWorkspace::HeapEntry MinHeapPop(
    std::vector<GraphColoringWorkspace::HeapEntry>& heap) noexcept {
    const auto top = heap[0];
    heap[0] = heap.back();
    heap.pop_back();
    const size_t sz = heap.size();
    size_t idx = 0u;
    for (;;) {
        const size_t l = (idx << 1u) + 1u;
        const size_t r = l + 1u;
        size_t best = idx;
        if (l < sz && (heap[l].deg < heap[best].deg ||
                       (heap[l].deg == heap[best].deg && heap[l].u < heap[best].u))) {
            best = l;
        }
        if (r < sz && (heap[r].deg < heap[best].deg ||
                       (heap[r].deg == heap[best].deg && heap[r].u < heap[best].u))) {
            best = r;
        }
        if (best == idx) break;
        std::swap(heap[idx], heap[best]);
        idx = best;
    }
    return top;
}

template <typename DstT>
inline void ComputeSmallestDegreeLastOrder(int32_t n,
                                           const int32_t* row_ptr,
                                           const DstT* col_idx,
                                           GraphColoringWorkspace& ws) {
    const size_t un = static_cast<size_t>(n);
    ws.cur_deg.assign(un, 0);
    ws.removed.assign(un, 0u);
    ws.heap.clear();
    ws.order.resize(un);

    for (int32_t u = 0; u < n; ++u) {
        int32_t d = 0;
        const int32_t eb = row_ptr[u];
        const int32_t ee = row_ptr[u + 1];
        for (int32_t e = eb; e < ee; ++e) {
            const int32_t v = static_cast<int32_t>(col_idx[e]);
            if (v != u && v >= 0 && v < n) ++d;
        }
        ws.cur_deg[static_cast<size_t>(u)] = d;
        MinHeapPush(ws.heap, d, u);
    }

    int32_t peeled = 0;
    while (!ws.heap.empty() && peeled < n) {
        const auto cur = MinHeapPop(ws.heap);
        const int32_t u = cur.u;
        if (ws.removed[static_cast<size_t>(u)] != 0u ||
            cur.deg != ws.cur_deg[static_cast<size_t>(u)]) {
            continue;
        }
        ws.removed[static_cast<size_t>(u)] = 1u;
        ws.order[static_cast<size_t>(n - 1 - peeled)] = u;
        ++peeled;

        const int32_t eb = row_ptr[u];
        const int32_t ee = row_ptr[u + 1];
        for (int32_t e = eb; e < ee; ++e) {
            const int32_t v = static_cast<int32_t>(col_idx[e]);
            if (v != u && v >= 0 && v < n && ws.removed[static_cast<size_t>(v)] == 0u) {
                const int32_t nd = --ws.cur_deg[static_cast<size_t>(v)];
                MinHeapPush(ws.heap, nd, v);
            }
        }
    }
}

inline void BuildColorBuckets(int32_t n,
                              int32_t num_colors,
                              GraphColoringResult& result,
                              GraphColoringWorkspace& ws) {
    const size_t uc = static_cast<size_t>(num_colors);
    result.num_nodes  = n;
    result.num_colors = num_colors;
    result.color_offsets.assign(uc + 1u, 0);
    for (int32_t u = 0; u < n; ++u) {
        const int32_t c = result.vertex_color[static_cast<size_t>(u)];
        ++result.color_offsets[static_cast<size_t>(c) + 1u];
    }
    for (int32_t c = 0; c < num_colors; ++c) {
        result.color_offsets[static_cast<size_t>(c) + 1u] +=
            result.color_offsets[static_cast<size_t>(c)];
    }
    result.color_vertices.resize(static_cast<size_t>(n));
    ws.bucket_cur.assign(result.color_offsets.begin(),
                         result.color_offsets.begin() + static_cast<ptrdiff_t>(uc));
    for (int32_t u = 0; u < n; ++u) {
        const int32_t c = result.vertex_color[static_cast<size_t>(u)];
        const int32_t pos = ws.bucket_cur[static_cast<size_t>(c)]++;
        result.color_vertices[static_cast<size_t>(pos)] = u;
    }
}

[[nodiscard]] inline bool VerifyBucketsConsistent(const GraphColoringResult& res) noexcept {
    if (res.num_nodes < 0 || res.num_colors < 0) return false;
    const size_t un = static_cast<size_t>(res.num_nodes);
    const size_t uc = static_cast<size_t>(res.num_colors);
    if (res.vertex_color.size() != un) return false;
    if (res.color_offsets.size() != uc + 1u) return false;
    if (res.color_vertices.size() != un) return false;
    if (res.color_offsets[0] != 0 || res.color_offsets[uc] != res.num_nodes) return false;

    for (int32_t c = 0; c < res.num_colors; ++c) {
        const int32_t b = res.color_offsets[static_cast<size_t>(c)];
        const int32_t e = res.color_offsets[static_cast<size_t>(c) + 1u];
        if (b > e || b < 0 || e > res.num_nodes) return false;
        int32_t prev_u = -1;
        for (int32_t i = b; i < e; ++i) {
            const int32_t u = res.color_vertices[static_cast<size_t>(i)];
            if (u <= prev_u || u >= res.num_nodes) return false;
            if (res.vertex_color[static_cast<size_t>(u)] != c) return false;
            prev_u = u;
        }
    }
    return true;
}

} // namespace detail

template <typename DstT>
inline void ComputeDistance1Coloring(int32_t n,
                                     const int32_t* row_ptr,
                                     const DstT* col_idx,
                                     GraphColoringResult& out,
                                     GraphColoringWorkspace& ws) {
    out.Clear();
    if (n <= 0 || !row_ptr) {
        out.color_offsets.assign(1u, 0);
        return;
    }
    if (row_ptr[n] < 0 || (row_ptr[n] > 0 && !col_idx)) {
        out.color_offsets.assign(1u, 0);
        return;
    }

    detail::ComputeSmallestDegreeLastOrder(n, row_ptr, col_idx, ws);

    const size_t un = static_cast<size_t>(n);
    out.vertex_color.assign(un, -1);
    ws.used_stamp.assign(un + 1u, 0u);

    uint32_t stamp = 0u;
    int32_t num_colors = 0;
    for (int32_t idx = 0; idx < n; ++idx) {
        const int32_t u = ws.order[static_cast<size_t>(idx)];
        ++stamp;
        const int32_t eb = row_ptr[u];
        const int32_t ee = row_ptr[u + 1];
        for (int32_t e = eb; e < ee; ++e) {
            const int32_t v = static_cast<int32_t>(col_idx[e]);
            if (v == u || v < 0 || v >= n) continue;
            const int32_t cv = out.vertex_color[static_cast<size_t>(v)];
            if (cv >= 0) {
                ws.used_stamp[static_cast<size_t>(cv)] = stamp;
            }
        }
        int32_t c = 0;
        while (ws.used_stamp[static_cast<size_t>(c)] == stamp) ++c;
        out.vertex_color[static_cast<size_t>(u)] = c;
        if (c + 1 > num_colors) num_colors = c + 1;
    }

    detail::BuildColorBuckets(n, num_colors, out, ws);
}

template <typename DstT>
inline void ComputeDistance1Coloring(int32_t n,
                                     const int32_t* row_ptr,
                                     const DstT* col_idx,
                                     GraphColoringResult& out) {
    GraphColoringWorkspace ws;
    ComputeDistance1Coloring(n, row_ptr, col_idx, out, ws);
}

template <typename DstT>
inline void ComputeDistance2Coloring(int32_t n,
                                     const int32_t* row_ptr,
                                     const DstT* col_idx,
                                     GraphColoringResult& out,
                                     GraphColoringWorkspace& ws) {
    out.Clear();
    if (n <= 0 || !row_ptr) {
        out.color_offsets.assign(1u, 0);
        return;
    }
    if (row_ptr[n] < 0 || (row_ptr[n] > 0 && !col_idx)) {
        out.color_offsets.assign(1u, 0);
        return;
    }

    detail::ComputeSmallestDegreeLastOrder(n, row_ptr, col_idx, ws);

    const size_t un = static_cast<size_t>(n);
    out.vertex_color.assign(un, -1);
    ws.used_stamp.assign(un + 1u, 0u);

    uint32_t stamp = 0u;
    int32_t num_colors = 0;
    for (int32_t idx = 0; idx < n; ++idx) {
        const int32_t u = ws.order[static_cast<size_t>(idx)];
        ++stamp;
        const int32_t eb = row_ptr[u];
        const int32_t ee = row_ptr[u + 1];
        for (int32_t e = eb; e < ee; ++e) {
            const int32_t v = static_cast<int32_t>(col_idx[e]);
            if (v == u || v < 0 || v >= n) continue;
            const int32_t cv = out.vertex_color[static_cast<size_t>(v)];
            if (cv >= 0) {
                ws.used_stamp[static_cast<size_t>(cv)] = stamp;
            }
            const int32_t vb = row_ptr[v];
            const int32_t ve = row_ptr[v + 1];
            for (int32_t e2 = vb; e2 < ve; ++e2) {
                const int32_t w = static_cast<int32_t>(col_idx[e2]);
                if (w == u || w == v || w < 0 || w >= n) continue;
                const int32_t cw = out.vertex_color[static_cast<size_t>(w)];
                if (cw >= 0) {
                    ws.used_stamp[static_cast<size_t>(cw)] = stamp;
                }
            }
        }
        int32_t c = 0;
        while (ws.used_stamp[static_cast<size_t>(c)] == stamp) ++c;
        out.vertex_color[static_cast<size_t>(u)] = c;
        if (c + 1 > num_colors) num_colors = c + 1;
    }

    detail::BuildColorBuckets(n, num_colors, out, ws);
}

template <typename DstT>
inline void ComputeDistance2Coloring(int32_t n,
                                     const int32_t* row_ptr,
                                     const DstT* col_idx,
                                     GraphColoringResult& out) {
    GraphColoringWorkspace ws;
    ComputeDistance2Coloring(n, row_ptr, col_idx, out, ws);
}

template <typename DstT>
[[nodiscard]] inline bool VerifyDistance1Valid(int32_t n,
                                               const int32_t* row_ptr,
                                               const DstT* col_idx,
                                               const int32_t* vertex_color,
                                               int32_t num_colors) noexcept {
    if (n == 0) return num_colors == 0;
    if (n < 0 || !row_ptr || !vertex_color || num_colors <= 0) return false;
    if (row_ptr[n] < 0 || (row_ptr[n] > 0 && !col_idx)) return false;

    for (int32_t u = 0; u < n; ++u) {
        const int32_t cu = vertex_color[u];
        if (cu < 0 || cu >= num_colors) return false;
        const int32_t eb = row_ptr[u];
        const int32_t ee = row_ptr[u + 1];
        for (int32_t e = eb; e < ee; ++e) {
            const int32_t v = static_cast<int32_t>(col_idx[e]);
            if (v == u || v < 0 || v >= n) continue;
            if (vertex_color[v] == cu) return false;
        }
    }
    return true;
}

template <typename DstT>
[[nodiscard]] inline bool VerifyDistance1Valid(int32_t n,
                                               const int32_t* row_ptr,
                                               const DstT* col_idx,
                                               const GraphColoringResult& res) noexcept {
    if (res.num_nodes != n) return false;
    if (!detail::VerifyBucketsConsistent(res)) return false;
    return VerifyDistance1Valid(n, row_ptr, col_idx,
                                res.vertex_color.empty() ? nullptr : res.vertex_color.data(),
                                res.num_colors);
}

template <typename DstT>
[[nodiscard]] inline bool VerifyDistance2Valid(int32_t n,
                                               const int32_t* row_ptr,
                                               const DstT* col_idx,
                                               const int32_t* vertex_color,
                                               int32_t num_colors) {
    if (n == 0) return num_colors == 0;
    if (n < 0 || !row_ptr || !vertex_color || num_colors <= 0) return false;
    if (row_ptr[n] < 0 || (row_ptr[n] > 0 && !col_idx)) return false;

    for (int32_t u = 0; u < n; ++u) {
        if (vertex_color[u] < 0 || vertex_color[u] >= num_colors) return false;
    }

    std::vector<uint32_t> seen_stamp(static_cast<size_t>(num_colors), 0u);
    std::vector<int32_t>  seen_owner(static_cast<size_t>(num_colors), -1);
    uint32_t stamp = 0u;

    for (int32_t v = 0; v < n; ++v) {
        const int32_t cv = vertex_color[v];
        ++stamp;
        const int32_t eb = row_ptr[v];
        const int32_t ee = row_ptr[v + 1];
        for (int32_t e = eb; e < ee; ++e) {
            const int32_t u = static_cast<int32_t>(col_idx[e]);
            if (u == v || u < 0 || u >= n) continue;
            const int32_t cu = vertex_color[u];
            if (cu == cv) return false;
            if (seen_stamp[static_cast<size_t>(cu)] == stamp &&
                seen_owner[static_cast<size_t>(cu)] != u) {
                return false;
            }
            seen_stamp[static_cast<size_t>(cu)] = stamp;
            seen_owner[static_cast<size_t>(cu)] = u;
        }
    }
    return true;
}

template <typename DstT>
[[nodiscard]] inline bool VerifyDistance2Valid(int32_t n,
                                               const int32_t* row_ptr,
                                               const DstT* col_idx,
                                               const GraphColoringResult& res) {
    if (res.num_nodes != n) return false;
    if (!detail::VerifyBucketsConsistent(res)) return false;
    return VerifyDistance2Valid(n, row_ptr, col_idx,
                                res.vertex_color.empty() ? nullptr : res.vertex_color.data(),
                                res.num_colors);
}

} // namespace algo_core

namespace eng::algo {
using ::algo_core::GraphColoringResult;
using ::algo_core::GraphColoringWorkspace;
using ::algo_core::ComputeDistance1Coloring;
using ::algo_core::ComputeDistance2Coloring;
using ::algo_core::VerifyDistance1Valid;
using ::algo_core::VerifyDistance2Valid;
} // namespace eng::algo
