#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace algo_core {

struct SdfCell2D {
    int16_t dx;
    int16_t dy;
    int32_t dist_sq;
    uint8_t inside;
    uint8_t pad[3];
};
static_assert(sizeof(SdfCell2D) == 12u, "SdfCell2D must be 12 bytes");

__forceinline void SdfCompareCellInline(SdfCell2D& dst,
                                        const SdfCell2D& nb,
                                        int16_t step_x,
                                        int16_t step_y) noexcept {
    const uint32_t mode = (static_cast<uint32_t>(dst.inside) << 1u) | static_cast<uint32_t>(nb.inside);
    if (mode == 0u) {
        const int16_t nx = static_cast<int16_t>(step_x + nb.dx);
        const int16_t ny = static_cast<int16_t>(step_y + nb.dy);
        const int32_t d2 = static_cast<int32_t>(nx) * static_cast<int32_t>(nx) +
                           static_cast<int32_t>(ny) * static_cast<int32_t>(ny);
        if (d2 < dst.dist_sq) {
            dst.dx      = nx;
            dst.dy      = ny;
            dst.dist_sq = d2;
        }
    } else if (mode == 1u) {
        if (dst.dist_sq > 0) {
            dst.dx      = 0;
            dst.dy      = 0;
            dst.dist_sq = 0;
        }
    } else if (mode == 2u) {
        if (dst.dist_sq < -1) {
            dst.dx      = step_x;
            dst.dy      = step_y;
            dst.dist_sq = -1;
        }
    } else if (mode == 3u) {
        const int16_t nx = static_cast<int16_t>(step_x + nb.dx);
        const int16_t ny = static_cast<int16_t>(step_y + nb.dy);
        const int32_t d2 = -(static_cast<int32_t>(nx) * static_cast<int32_t>(nx) +
                             static_cast<int32_t>(ny) * static_cast<int32_t>(ny));
        if (d2 > dst.dist_sq) {
            dst.dx      = nx;
            dst.dy      = ny;
            dst.dist_sq = d2;
        }
    }
}

__forceinline void SdfRowSweep(SdfCell2D* cells,
                               uint32_t row,
                               int32_t dy_dir,
                               uint32_t width) noexcept {
    if (!cells || width == 0u) return;
    const uint32_t cur_base  = row * width;
    const uint32_t prev_base = static_cast<uint32_t>(static_cast<int32_t>(row) + dy_dir) * width;
    SdfCell2D* const cur_row       = cells + cur_base;
    const SdfCell2D* const prev_row = cells + prev_base;

    for (uint32_t x = 0u; x < width; ++x) {
        SdfCompareCellInline(cur_row[x], prev_row[x], 0, 1);
    }
    if (width > 1u) {
        for (uint32_t x = 1u; x < width; ++x) {
            SdfCompareCellInline(cur_row[x], cur_row[x - 1u], 1, 0);
        }
        for (int32_t x = static_cast<int32_t>(width) - 2; x >= 0; --x) {
            SdfCompareCellInline(cur_row[static_cast<uint32_t>(x)],
                                 cur_row[static_cast<uint32_t>(x) + 1u], 1, 0);
        }
    }
}

__forceinline void SdfColSweep(SdfCell2D* cells,
                               uint32_t col,
                               int32_t dx_dir,
                               uint32_t width,
                               uint32_t height) noexcept {
    if (!cells || width == 0u || height == 0u) return;
    const uint32_t prev_col = static_cast<uint32_t>(static_cast<int32_t>(col) + dx_dir);

    for (uint32_t y = 0u; y < height; ++y) {
        SdfCompareCellInline(cells[y * width + col], cells[y * width + prev_col], 1, 0);
    }
    if (height > 1u) {
        for (uint32_t y = 1u; y < height; ++y) {
            SdfCompareCellInline(cells[y * width + col], cells[(y - 1u) * width + col], 0, 1);
        }
        for (int32_t y = static_cast<int32_t>(height) - 2; y >= 0; --y) {
            const uint32_t uy = static_cast<uint32_t>(y);
            SdfCompareCellInline(cells[uy * width + col], cells[(uy + 1u) * width + col], 0, 1);
        }
    }
}

inline void SdfSweepFull2D(SdfCell2D* cells, uint32_t width, uint32_t height) noexcept {
    if (!cells || width == 0u || height == 0u) return;
    if (height == 1u) {
        if (width > 1u) {
            for (uint32_t x = 1u; x < width; ++x) {
                SdfCompareCellInline(cells[x], cells[x - 1u], 1, 0);
            }
            for (int32_t x = static_cast<int32_t>(width) - 2; x >= 0; --x) {
                const uint32_t ux = static_cast<uint32_t>(x);
                SdfCompareCellInline(cells[ux], cells[ux + 1u], 1, 0);
            }
        }
        return;
    }
    for (uint32_t y = 1u; y < height; ++y) {
        SdfRowSweep(cells, y, -1, width);
    }
    for (int32_t y = static_cast<int32_t>(height) - 2; y >= 0; --y) {
        SdfRowSweep(cells, static_cast<uint32_t>(y), 1, width);
    }
}

inline void SdfRowSweepParabola(const int32_t* f,
                                int32_t* d,
                                uint32_t n,
                                int32_t* v_buf,
                                double* z_buf) noexcept {
    if (!f || !d || !v_buf || !z_buf || n == 0u) return;
    constexpr double kInf = 1e30;

    int32_t k = 0;
    v_buf[0]  = 0;
    z_buf[0]  = -kInf;
    z_buf[1]  = +kInf;

    for (uint32_t q = 1u; q < n; ++q) {
        const double fq = static_cast<double>(f[q]);
        const double dq = static_cast<double>(q);
        double s = 0.0;
        for (;;) {
            const int32_t vk = v_buf[k];
            const double dvk = static_cast<double>(vk);
            s = ((fq + dq * dq) - (static_cast<double>(f[vk]) + dvk * dvk)) / (2.0 * (dq - dvk));
            if (s <= z_buf[k] && k > 0) {
                --k;
            } else {
                break;
            }
        }
        ++k;
        v_buf[k]     = static_cast<int32_t>(q);
        z_buf[k]     = s;
        z_buf[k + 1] = +kInf;
    }

    k = 0;
    for (uint32_t q = 0u; q < n; ++q) {
        const double dq = static_cast<double>(q);
        while (z_buf[k + 1] < dq) {
            ++k;
        }
        const int32_t diff = static_cast<int32_t>(q) - v_buf[k];
        d[q] = diff * diff + f[v_buf[k]];
    }
}

inline void UnpackBitmaskToSdfCells(const uint64_t* mask_words,
                                    size_t nwords,
                                    uint32_t pixels,
                                    SdfCell2D* cells) noexcept {
    if (!mask_words || !cells || pixels == 0u) return;
    uint32_t cell_idx = 0u;
    for (size_t wi = 0u; wi < nwords && cell_idx < pixels; ++wi) {
        const uint64_t mw  = mask_words[wi];
        const uint32_t rem = pixels - cell_idx;
        const uint32_t cnt = (rem < 64u) ? rem : 64u;
        if (mw == 0ULL) {
            for (uint32_t b = 0u; b < cnt; ++b, ++cell_idx) {
                SdfCell2D& c = cells[cell_idx];
                c.dx      = 0x7F;
                c.dy      = 0x7F;
                c.dist_sq = 32258;
                c.inside  = 0u;
            }
        } else if (mw == ~0ULL && cnt == 64u) {
            for (uint32_t b = 0u; b < 64u; ++b, ++cell_idx) {
                SdfCell2D& c = cells[cell_idx];
                c.dx      = 0x7F;
                c.dy      = 0x7F;
                c.dist_sq = -32258;
                c.inside  = 1u;
            }
        } else {
            for (uint32_t b = 0u; b < cnt; ++b, ++cell_idx) {
                const uint8_t inside = static_cast<uint8_t>((mw >> b) & 1ULL);
                SdfCell2D& c = cells[cell_idx];
                c.dx      = 0x7F;
                c.dy      = 0x7F;
                c.dist_sq = inside ? -32258 : 32258;
                c.inside  = inside;
            }
        }
    }
}

inline void QuantizeSdfCellsU8(const SdfCell2D* cells,
                               uint32_t pixels,
                               float radius,
                               uint8_t* out_px) noexcept {
    if (!cells || !out_px || pixels == 0u) return;
    if (!(radius > 0.0f)) {
        for (uint32_t idx = 0u; idx < pixels; ++idx) {
            out_px[idx] = (cells[idx].dist_sq > 0) ? 255u : 0u;
        }
        return;
    }
    if (radius >= 0x1p24f) {
        std::memset(out_px, 127, pixels);
        return;
    }
    const float neg_r          = -radius;
    const float span           = radius - neg_r;
    const bool  can_fast_clamp = (radius < 46000.0f);
    const int32_t r_sq_hi      = can_fast_clamp ? (static_cast<int32_t>(radius * radius) + 1) : INT32_MAX;

    for (uint32_t idx = 0u; idx < pixels; ++idx) {
        const int32_t d2 = cells[idx].dist_sq;
        if (can_fast_clamp) {
            if (d2 >= r_sq_hi) {
                out_px[idx] = 255u;
                continue;
            }
            if (d2 <= -r_sq_hi) {
                out_px[idx] = 0u;
                continue;
            }
        }
        const uint32_t abs_d2 = (d2 < 0) ? (0u - static_cast<uint32_t>(d2)) : static_cast<uint32_t>(d2);
        const float    sign   = (d2 < 0) ? -1.0f : 1.0f;
        const float    dist   = std::sqrt(static_cast<float>(abs_d2)) * sign;
        const float   scaled = ((dist - neg_r) * 255.0f) / span + 0.0f;
        float clamped = 0.0f;
        if (!(0.0f > scaled)) {
            clamped = (scaled < 255.0f) ? scaled : 255.0f;
        }
        out_px[idx] = static_cast<uint8_t>(static_cast<int32_t>(clamped));
    }
}

inline void BoxDownsampleU8InPlace(uint8_t* px, uint32_t w, uint32_t h, uint32_t ds) noexcept {
    if (!px || ds <= 1u) return;
    const uint32_t out_w = w / ds;
    const uint32_t out_h = h / ds;
    if (out_w == 0u || out_h == 0u) return;
    const auto downsample = [&](auto area) noexcept {
        for (uint32_t oy = 0u; oy < out_h; ++oy) {
            const uint32_t sy0 = oy * ds;
            const uint32_t sy1 = sy0 + ds;
            for (uint32_t ox = 0u; ox < out_w; ++ox) {
                const uint32_t sx0 = ox * ds;
                const uint32_t sx1 = sx0 + ds;
                decltype(area) sum = 0u;
                for (uint32_t sy = sy0; sy < sy1; ++sy) {
                    const uint8_t* const row_p = px + static_cast<size_t>(sy) * w;
                    for (uint32_t sx = sx0; sx < sx1; ++sx) {
                        sum += row_p[sx];
                    }
                }
                px[static_cast<size_t>(oy) * out_w + ox] = static_cast<uint8_t>(sum / area);
            }
        }
    };
    const uint64_t area = static_cast<uint64_t>(ds) * ds;
    if (area <= UINT32_MAX / 255u) downsample(static_cast<uint32_t>(area));
    else downsample(area);
}

inline void Blur3x3Weighted10InPlace(uint8_t* px, uint32_t w, uint32_t h, uint32_t iters) noexcept {
    if (!px || iters == 0u || w <= 2u || h <= 2u) return;
    const uint32_t inner_h = h - 2u;
    const uint32_t inner_w = w - 2u;
    for (uint32_t it = 0u; it < iters; ++it) {
        for (uint32_t y = 0u; y < inner_h; ++y) {
            const uint32_t row0 = y * w;
            const uint32_t row1 = row0 + w;
            const uint32_t row2 = row1 + w;
            for (uint32_t x = 0u; x < inner_w; ++x) {
                const int32_t acc =
                    static_cast<int32_t>(px[row0 + x])     + static_cast<int32_t>(px[row0 + x + 1u])     + static_cast<int32_t>(px[row0 + x + 2u]) +
                    static_cast<int32_t>(px[row1 + x])     + static_cast<int32_t>(px[row1 + x + 1u]) * 2 + static_cast<int32_t>(px[row1 + x + 2u]) +
                    static_cast<int32_t>(px[row2 + x])     + static_cast<int32_t>(px[row2 + x + 1u])     + static_cast<int32_t>(px[row2 + x + 2u]);
                px[row1 + x + 1u] = static_cast<uint8_t>(acc / 10);
            }
        }
    }
}

__forceinline uint64_t MixHash64Sdf(uint64_t x) noexcept {
    x ^= x >> 33u;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33u;
    x *= 0xC4CEB9FE1A85EC53ULL;
    x ^= x >> 33u;
    return x;
}

struct ShapeHash128 {
    uint64_t h1 = 0u;
    uint64_t h2 = 0u;

    __forceinline bool operator==(const ShapeHash128& o) const noexcept {
        return h1 == o.h1 && h2 == o.h2;
    }
};

__forceinline void HashBitmaskShape128(uint32_t w,
                                       uint32_t h,
                                       uint32_t ds,
                                       uint32_t r_bits,
                                       uint8_t blur_en,
                                       uint32_t blur_iters,
                                       const uint64_t* words,
                                       size_t nwords,
                                       uint64_t& out_h1,
                                       uint64_t& out_h2) noexcept {
    constexpr uint64_t kP1       = 0x9E3779B185EBCA87ULL;
    constexpr uint64_t kP2       = 0xC2B2AE3D27D4EB4FULL;
    constexpr uint64_t kFnvPrime = 0x00000100000001B3ULL;

    const uint64_t m0 = (static_cast<uint64_t>(w) << 32u) | static_cast<uint64_t>(h);
    const uint64_t m1 = (static_cast<uint64_t>(ds) << 32u) | static_cast<uint64_t>(r_bits);
    const uint64_t m2 = (static_cast<uint64_t>(blur_iters) << 8u) | static_cast<uint64_t>(blur_en);

    uint64_t h1 = 0x243F6A8885A308D3ULL ^ MixHash64Sdf(m0) ^ MixHash64Sdf(m1 ^ kP1) ^ MixHash64Sdf(m2 ^ kP2);
    uint64_t h2 = 0xCBF29CE484222325ULL;
    h2 = (h2 ^ m0) * kFnvPrime;
    h2 = (h2 ^ m1) * kFnvPrime;
    h2 = (h2 ^ m2) * kFnvPrime;

    for (size_t i = 0u; i < nwords; ++i) {
        const uint64_t v = words[i];
        uint64_t k = v * kP2;
        k = (k << 31u) | (k >> 33u);
        k *= kP1;
        h1 ^= k;
        h1 = ((h1 << 27u) | (h1 >> 37u)) * kP1 + 0x52DCE729ULL;
        h2 = (h2 ^ v) * kFnvPrime;
    }

    out_h1 = MixHash64Sdf(h1 ^ static_cast<uint64_t>(nwords));
    out_h2 = MixHash64Sdf(h2 ^ (static_cast<uint64_t>(nwords) * kP2));
}

struct SdfRegionCacheKey {
    uint64_t h1         = 0u;
    uint64_t h2         = 0u;
    uint32_t w          = 0u;
    uint32_t h          = 0u;
    uint32_t ds         = 0u;
    uint32_t r_bits     = 0u;
    uint32_t blur_iters = 0u;
    uint8_t  blur_en    = 0u;
};

struct SdfRegionCacheEntry {
    uint64_t             h1         = 0u;
    uint64_t             h2         = 0u;
    uint32_t             w          = 0u;
    uint32_t             h          = 0u;
    uint32_t             ds         = 0u;
    uint32_t             r_bits     = 0u;
    uint32_t             blur_iters = 0u;
    uint32_t             out_w      = 0u;
    uint32_t             out_h      = 0u;
    uint8_t              blur_en    = 0u;
    uint8_t              valid      = 0u;
    std::vector<uint8_t> sdf_bytes;

    [[nodiscard]] __forceinline bool Matches(const SdfRegionCacheKey& k, size_t expected_len) const noexcept {
        return valid != 0u &&
               h1 == k.h1 && h2 == k.h2 &&
               w == k.w && h == k.h && ds == k.ds &&
               r_bits == k.r_bits && blur_en == k.blur_en && blur_iters == k.blur_iters &&
               sdf_bytes.size() == expected_len;
    }
};

template <uint32_t NumSlots = 256u, size_t MaxBytes = 12u * 1024u * 1024u>
struct SdfRegionCache {
    static_assert(NumSlots >= 2u && (NumSlots & (NumSlots - 1u)) == 0u,
                  "SdfRegionCache NumSlots must be a power of 2 >= 2");

    static constexpr uint32_t kSlots    = NumSlots;
    static constexpr uint32_t kMask     = NumSlots - 1u;
    static constexpr size_t   kMaxBytes = MaxBytes;

    size_t               total_bytes = 0u;
    SdfRegionCacheEntry* slots       = nullptr;

    ~SdfRegionCache() noexcept {
        delete[] slots;
        slots       = nullptr;
        total_bytes = 0u;
    }

    SdfRegionCache() = default;
    SdfRegionCache(const SdfRegionCache&) = delete;
    SdfRegionCache& operator=(const SdfRegionCache&) = delete;

    void ClearUnlocked() noexcept {
        if (slots) {
            for (uint32_t i = 0u; i < kSlots; ++i) {
                slots[i].valid = 0u;
                std::vector<uint8_t>().swap(slots[i].sdf_bytes);
            }
        }
        total_bytes = 0u;
    }

    bool LookupUnlocked(const SdfRegionCacheKey& key,
                        size_t expected_len,
                        std::vector<uint8_t>& out_copy) const noexcept {
        if (!slots) return false;
        const SdfRegionCacheEntry& e = slots[static_cast<uint32_t>(key.h1) & kMask];
        if (!e.Matches(key, expected_len)) return false;
        out_copy.resize(expected_len);
        if (expected_len > 0u) {
            std::memcpy(out_copy.data(), e.sdf_bytes.data(), expected_len);
        }
        return true;
    }

    void StoreUnlocked(const SdfRegionCacheKey& key,
                       uint32_t out_w,
                       uint32_t out_h,
                       const uint8_t* data,
                       size_t len) noexcept {
        if (!data || len == 0u || len > kMaxBytes) return;
        if (!slots) {
            slots = new (std::nothrow) SdfRegionCacheEntry[kSlots]();
            if (!slots) return;
        }
        SdfRegionCacheEntry& e = slots[static_cast<uint32_t>(key.h1) & kMask];
        if (e.valid) {
            total_bytes -= e.sdf_bytes.size();
        }
        if (total_bytes + len > kMaxBytes) {
            ClearUnlocked();
        }
        e.h1         = key.h1;
        e.h2         = key.h2;
        e.w          = key.w;
        e.h          = key.h;
        e.ds         = key.ds;
        e.r_bits     = key.r_bits;
        e.blur_iters = key.blur_iters;
        e.out_w      = out_w;
        e.out_h      = out_h;
        e.blur_en    = key.blur_en;
        e.sdf_bytes.resize(len);
        std::memcpy(e.sdf_bytes.data(), data, len);
        e.valid      = 1u;
        total_bytes += len;
    }
};

}

namespace eng::algo {
using ::algo_core::SdfCell2D;
using ::algo_core::SdfCompareCellInline;
using ::algo_core::SdfRowSweep;
using ::algo_core::SdfColSweep;
using ::algo_core::SdfSweepFull2D;
using ::algo_core::SdfRowSweepParabola;
using ::algo_core::UnpackBitmaskToSdfCells;
using ::algo_core::QuantizeSdfCellsU8;
using ::algo_core::BoxDownsampleU8InPlace;
using ::algo_core::Blur3x3Weighted10InPlace;
using ::algo_core::MixHash64Sdf;
using ::algo_core::ShapeHash128;
using ::algo_core::HashBitmaskShape128;
using ::algo_core::SdfRegionCacheKey;
using ::algo_core::SdfRegionCacheEntry;
using ::algo_core::SdfRegionCache;
}
