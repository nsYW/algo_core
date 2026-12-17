#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>
#include <vector>

namespace algo_core {

static constexpr uint32_t kMaxLatticeDim = 20u;

template <typename T>
concept LatticeArithmetic =
    std::is_arithmetic_v<std::remove_cv_t<T>> &&
    !std::is_same_v<std::remove_cv_t<T>, bool>;

namespace detail {

[[nodiscard]] inline bool SpanDimValid(size_t n, uint32_t& out_d) noexcept {
    if (n == 0u || !std::has_single_bit(n)) return false;
    const uint32_t d = static_cast<uint32_t>(std::countr_zero(n));
    if (d > kMaxLatticeDim) return false;
    out_d = d;
    return true;
}

template <LatticeArithmetic T>
inline void CopyElements(T* dst, const T* src, size_t n) noexcept {
    if (dst == src || n == 0u) return;
    std::memmove(dst, src, n * sizeof(T));
}

} // namespace detail

template <LatticeArithmetic T>
inline bool FastZetaSubset(T* a, uint32_t d) noexcept {
    if (!a || d > kMaxLatticeDim) return false;
    const size_t n = size_t{1} << d;
    for (uint32_t bit = 0u; bit < d; ++bit) {
        const size_t half = size_t{1} << bit;
        const size_t step = half << 1u;
        for (size_t base = 0u; base < n; base += step) {
            T* const lo = a + base;
            T* const hi = lo + half;
            for (size_t i = 0u; i < half; ++i) {
                hi[i] = static_cast<T>(hi[i] + lo[i]);
            }
        }
    }
    return true;
}

template <LatticeArithmetic T>
inline bool FastMobiusSubset(T* a, uint32_t d) noexcept {
    if (!a || d > kMaxLatticeDim) return false;
    const size_t n = size_t{1} << d;
    for (uint32_t bit = 0u; bit < d; ++bit) {
        const size_t half = size_t{1} << bit;
        const size_t step = half << 1u;
        for (size_t base = 0u; base < n; base += step) {
            T* const lo = a + base;
            T* const hi = lo + half;
            for (size_t i = 0u; i < half; ++i) {
                hi[i] = static_cast<T>(hi[i] - lo[i]);
            }
        }
    }
    return true;
}

template <LatticeArithmetic T>
inline bool FastZetaSuperset(T* a, uint32_t d) noexcept {
    if (!a || d > kMaxLatticeDim) return false;
    const size_t n = size_t{1} << d;
    for (uint32_t bit = 0u; bit < d; ++bit) {
        const size_t half = size_t{1} << bit;
        const size_t step = half << 1u;
        for (size_t base = 0u; base < n; base += step) {
            T* const lo = a + base;
            T* const hi = lo + half;
            for (size_t i = 0u; i < half; ++i) {
                lo[i] = static_cast<T>(lo[i] + hi[i]);
            }
        }
    }
    return true;
}

template <LatticeArithmetic T>
inline bool FastMobiusSuperset(T* a, uint32_t d) noexcept {
    if (!a || d > kMaxLatticeDim) return false;
    const size_t n = size_t{1} << d;
    for (uint32_t bit = 0u; bit < d; ++bit) {
        const size_t half = size_t{1} << bit;
        const size_t step = half << 1u;
        for (size_t base = 0u; base < n; base += step) {
            T* const lo = a + base;
            T* const hi = lo + half;
            for (size_t i = 0u; i < half; ++i) {
                lo[i] = static_cast<T>(lo[i] - hi[i]);
            }
        }
    }
    return true;
}

template <LatticeArithmetic T>
inline bool FastZetaSubset(std::span<T> a) noexcept {
    uint32_t d = 0u;
    if (!detail::SpanDimValid(a.size(), d)) return false;
    return FastZetaSubset(a.data(), d);
}

template <LatticeArithmetic T>
inline bool FastMobiusSubset(std::span<T> a) noexcept {
    uint32_t d = 0u;
    if (!detail::SpanDimValid(a.size(), d)) return false;
    return FastMobiusSubset(a.data(), d);
}

template <LatticeArithmetic T>
inline bool FastZetaSuperset(std::span<T> a) noexcept {
    uint32_t d = 0u;
    if (!detail::SpanDimValid(a.size(), d)) return false;
    return FastZetaSuperset(a.data(), d);
}

template <LatticeArithmetic T>
inline bool FastMobiusSuperset(std::span<T> a) noexcept {
    uint32_t d = 0u;
    if (!detail::SpanDimValid(a.size(), d)) return false;
    return FastMobiusSuperset(a.data(), d);
}

template <LatticeArithmetic T>
inline bool OrConvolutionInPlace(T* a, T* b, T* out, uint32_t d) noexcept {
    if (!a || !b || !out || d > kMaxLatticeDim) return false;
    const size_t n = size_t{1} << d;
    FastZetaSubset(a, d);
    if (a == b) {
        for (size_t i = 0u; i < n; ++i) {
            out[i] = static_cast<T>(a[i] * a[i]);
        }
    } else {
        FastZetaSubset(b, d);
        for (size_t i = 0u; i < n; ++i) {
            out[i] = static_cast<T>(a[i] * b[i]);
        }
    }
    FastMobiusSubset(out, d);
    return true;
}

template <LatticeArithmetic T>
inline bool AndConvolutionInPlace(T* a, T* b, T* out, uint32_t d) noexcept {
    if (!a || !b || !out || d > kMaxLatticeDim) return false;
    const size_t n = size_t{1} << d;
    FastZetaSuperset(a, d);
    if (a == b) {
        for (size_t i = 0u; i < n; ++i) {
            out[i] = static_cast<T>(a[i] * a[i]);
        }
    } else {
        FastZetaSuperset(b, d);
        for (size_t i = 0u; i < n; ++i) {
            out[i] = static_cast<T>(a[i] * b[i]);
        }
    }
    FastMobiusSuperset(out, d);
    return true;
}

template <LatticeArithmetic T>
inline bool OrConvolution(const T* a, const T* b, T* out, T* scratch, uint32_t d) noexcept {
    if (!a || !b || !out || d > kMaxLatticeDim) return false;
    const size_t n = size_t{1} << d;
    if (a == b) {
        detail::CopyElements(out, a, n);
        FastZetaSubset(out, d);
        for (size_t i = 0u; i < n; ++i) {
            out[i] = static_cast<T>(out[i] * out[i]);
        }
        FastMobiusSubset(out, d);
        return true;
    }
    if (!scratch || scratch == out) return false;
    if (out == b && scratch == a) {
        return OrConvolutionInPlace(out, scratch, out, d);
    }
    if (out == b) {
        detail::CopyElements(scratch, b, n);
        detail::CopyElements(out, a, n);
    } else {
        detail::CopyElements(out, a, n);
        detail::CopyElements(scratch, b, n);
    }
    return OrConvolutionInPlace(out, scratch, out, d);
}

template <LatticeArithmetic T>
inline bool AndConvolution(const T* a, const T* b, T* out, T* scratch, uint32_t d) noexcept {
    if (!a || !b || !out || d > kMaxLatticeDim) return false;
    const size_t n = size_t{1} << d;
    if (a == b) {
        detail::CopyElements(out, a, n);
        FastZetaSuperset(out, d);
        for (size_t i = 0u; i < n; ++i) {
            out[i] = static_cast<T>(out[i] * out[i]);
        }
        FastMobiusSuperset(out, d);
        return true;
    }
    if (!scratch || scratch == out) return false;
    if (out == b && scratch == a) {
        return AndConvolutionInPlace(out, scratch, out, d);
    }
    if (out == b) {
        detail::CopyElements(scratch, b, n);
        detail::CopyElements(out, a, n);
    } else {
        detail::CopyElements(out, a, n);
        detail::CopyElements(scratch, b, n);
    }
    return AndConvolutionInPlace(out, scratch, out, d);
}

template <LatticeArithmetic T>
inline bool OrConvolution(const T* a, const T* b, T* out, uint32_t d) {
    if (!a || !b || !out || d > kMaxLatticeDim) return false;
    if (a == b) {
        return OrConvolution(a, b, out, static_cast<T*>(nullptr), d);
    }
    constexpr uint32_t kStackMaxDim = 10u;
    if (d <= kStackMaxDim) {
        T stack_scratch[size_t{1} << kStackMaxDim];
        return OrConvolution(a, b, out, stack_scratch, d);
    }
    std::vector<T> heap_scratch(size_t{1} << d);
    return OrConvolution(a, b, out, heap_scratch.data(), d);
}

template <LatticeArithmetic T>
inline bool AndConvolution(const T* a, const T* b, T* out, uint32_t d) {
    if (!a || !b || !out || d > kMaxLatticeDim) return false;
    if (a == b) {
        return AndConvolution(a, b, out, static_cast<T*>(nullptr), d);
    }
    constexpr uint32_t kStackMaxDim = 10u;
    if (d <= kStackMaxDim) {
        T stack_scratch[size_t{1} << kStackMaxDim];
        return AndConvolution(a, b, out, stack_scratch, d);
    }
    std::vector<T> heap_scratch(size_t{1} << d);
    return AndConvolution(a, b, out, heap_scratch.data(), d);
}

template <LatticeArithmetic T>
inline bool OrConvolution(std::span<const T> a,
                          std::span<const T> b,
                          std::span<T> out,
                          std::span<T> scratch) noexcept {
    uint32_t d = 0u;
    if (!detail::SpanDimValid(a.size(), d)) return false;
    if (b.size() != a.size() || out.size() != a.size() || scratch.size() != a.size()) return false;
    return OrConvolution(a.data(), b.data(), out.data(), scratch.data(), d);
}

template <LatticeArithmetic T>
inline bool AndConvolution(std::span<const T> a,
                           std::span<const T> b,
                           std::span<T> out,
                           std::span<T> scratch) noexcept {
    uint32_t d = 0u;
    if (!detail::SpanDimValid(a.size(), d)) return false;
    if (b.size() != a.size() || out.size() != a.size() || scratch.size() != a.size()) return false;
    return AndConvolution(a.data(), b.data(), out.data(), scratch.data(), d);
}

template <LatticeArithmetic T>
inline bool OrConvolution(std::span<const T> a, std::span<const T> b, std::span<T> out) {
    uint32_t d = 0u;
    if (!detail::SpanDimValid(a.size(), d)) return false;
    if (b.size() != a.size() || out.size() != a.size()) return false;
    return OrConvolution(a.data(), b.data(), out.data(), d);
}

template <LatticeArithmetic T>
inline bool AndConvolution(std::span<const T> a, std::span<const T> b, std::span<T> out) {
    uint32_t d = 0u;
    if (!detail::SpanDimValid(a.size(), d)) return false;
    if (b.size() != a.size() || out.size() != a.size()) return false;
    return AndConvolution(a.data(), b.data(), out.data(), d);
}

} // namespace algo_core

namespace eng::algo {
using ::algo_core::kMaxLatticeDim;
using ::algo_core::FastZetaSubset;
using ::algo_core::FastMobiusSubset;
using ::algo_core::FastZetaSuperset;
using ::algo_core::FastMobiusSuperset;
using ::algo_core::OrConvolutionInPlace;
using ::algo_core::AndConvolutionInPlace;
using ::algo_core::OrConvolution;
using ::algo_core::AndConvolution;
} // namespace eng::algo
