#pragma once
#if defined(__AVX__) || defined(__AVX2__)
#error "algo_cpuid.h MUST only be included in baseline x86-64 TUs (NO /arch:AVX or /arch:AVX2)"
#endif

#include <cstdint>
#include <intrin.h>

namespace eng::algo {

struct SimdCaps {
    bool has_ssse3     = false;
    bool has_popcnt    = false;
    bool has_avx2_full = false;
};

inline SimdCaps ProbeSimdCapsOnce() noexcept {
    SimdCaps c{};
    int regs[4]{};
    __cpuidex(regs, 0, 0);
    const int max_leaf = regs[0];
    if (max_leaf < 1) return c;

    __cpuidex(regs, 1, 0);
    c.has_ssse3           = (regs[2] & (1 << 9))  != 0;
    const bool has_fma    = (regs[2] & (1 << 12)) != 0;
    c.has_popcnt          = (regs[2] & (1 << 23)) != 0;
    const bool has_osxsave = (regs[2] & (1 << 27)) != 0;
    const bool has_avx    = (regs[2] & (1 << 28)) != 0;

    if (max_leaf >= 7 && has_osxsave && has_avx && has_fma && c.has_popcnt) {
        const uint64_t xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6ULL) == 0x6ULL) {
            __cpuidex(regs, 7, 0);
            const bool has_bmi1 = (regs[1] & (1 << 3)) != 0;
            const bool has_avx2 = (regs[1] & (1 << 5)) != 0;
            const bool has_bmi2 = (regs[1] & (1 << 8)) != 0;
            if (has_avx2 && has_bmi1 && has_bmi2) {
                c.has_avx2_full = true;
            }
        }
    }
    return c;
}

inline const SimdCaps& GetSimdCaps() noexcept {
    static const SimdCaps s_caps = ProbeSimdCapsOnce();
    return s_caps;
}

}
