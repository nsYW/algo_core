#pragma once

#include <cstddef>
#include <cstdint>
#include <xmmintrin.h>

namespace algo_core {

inline void PrefetchT0(const void* ptr) noexcept {
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
}

inline void PrefetchT1(const void* ptr) noexcept {
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T1);
}

inline void PrefetchNTA(const void* ptr) noexcept {
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_NTA);
}

// Stack-resident W-way AMAC interleaver (alignas(8) max, zero heap allocation).
// init_fn(idx, st) -> bool (true if stepping needed); step_fn(st) -> bool (true while active).
template <typename StateT, size_t kWidth = 8u>
class AmacEngine {
    static_assert(kWidth >= 1u && kWidth <= 32u, "AmacEngine kWidth must be in [1, 32]");
    static_assert(alignof(StateT) <= 8u, "AmacEngine StateT must be 8-byte stack safe (no alignas(16+))");

public:
    static constexpr size_t Width() noexcept { return kWidth; }

    template <typename InitFn, typename StepFn>
    void Run(size_t item_count, InitFn&& init_fn, StepFn&& step_fn) {
        if (item_count == 0u) return;

        size_t next_item    = 0u;
        size_t active_count = 0u;

        for (size_t s = 0u; s < kWidth; ++s) {
            active_[s] = 0u;
            while (next_item < item_count) {
                const size_t idx = next_item++;
                if (init_fn(idx, slots_[s])) {
                    active_[s] = 1u;
                    ++active_count;
                    break;
                }
            }
        }

        while (active_count > 0u) {
            for (size_t s = 0u; s < kWidth; ++s) {
                if (active_[s] == 0u) continue;
                if (!step_fn(slots_[s])) {
                    active_[s] = 0u;
                    --active_count;
                    while (next_item < item_count) {
                        const size_t idx = next_item++;
                        if (init_fn(idx, slots_[s])) {
                            active_[s] = 1u;
                            ++active_count;
                            break;
                        }
                    }
                }
            }
        }
    }

private:
    StateT  slots_[kWidth]{};
    uint8_t active_[kWidth]{};
};

struct GroupPrefetch8 {
    static constexpr size_t kGroupWidth = 8u;

    static inline void PrefetchBatch(const void* const* ptrs, size_t count) noexcept {
        if (!ptrs) return;
        for (size_t i = 0u; i < count; ++i) {
            if (ptrs[i]) {
                _mm_prefetch(static_cast<const char*>(ptrs[i]), _MM_HINT_T0);
            }
        }
    }

    template <typename AddrFn, typename ProcFn>
    static void Run2Stage(size_t item_count, AddrFn&& addr_fn, ProcFn&& proc_fn) {
        const void* addrs[kGroupWidth];
        size_t      i = 0u;
        for (; i + kGroupWidth <= item_count; i += kGroupWidth) {
            for (size_t k = 0u; k < kGroupWidth; ++k) {
                addrs[k] = addr_fn(i + k);
                if (addrs[k]) {
                    _mm_prefetch(static_cast<const char*>(addrs[k]), _MM_HINT_T0);
                }
            }
            for (size_t k = 0u; k < kGroupWidth; ++k) {
                proc_fn(i + k, addrs[k]);
            }
        }
        const size_t rem = item_count - i;
        for (size_t k = 0u; k < rem; ++k) {
            addrs[k] = addr_fn(i + k);
            if (addrs[k]) {
                _mm_prefetch(static_cast<const char*>(addrs[k]), _MM_HINT_T0);
            }
        }
        for (size_t k = 0u; k < rem; ++k) {
            proc_fn(i + k, addrs[k]);
        }
    }

    template <typename StateT, typename InitFn, typename StageFn>
    static void RunMultiStage(size_t item_count, size_t num_stages, InitFn&& init_fn, StageFn&& stage_fn) {
        static_assert(alignof(StateT) <= 8u, "GroupPrefetch8 StateT must be 8-byte stack safe");
        if (item_count == 0u || num_stages == 0u) return;

        StateT batch[kGroupWidth]{};
        for (size_t base = 0u; base < item_count; base += kGroupWidth) {
            const size_t chunk = (base + kGroupWidth <= item_count) ? kGroupWidth : (item_count - base);
            for (size_t k = 0u; k < chunk; ++k) {
                init_fn(base + k, batch[k]);
            }
            for (size_t st = 0u; st < num_stages; ++st) {
                for (size_t k = 0u; k < chunk; ++k) {
                    stage_fn(st, batch[k]);
                }
            }
        }
    }
};
static_assert(alignof(GroupPrefetch8) <= 8u);

} // namespace algo_core

namespace eng::algo {
using ::algo_core::PrefetchT0;
using ::algo_core::PrefetchT1;
using ::algo_core::PrefetchNTA;
using ::algo_core::AmacEngine;
using ::algo_core::GroupPrefetch8;
} // namespace eng::algo
