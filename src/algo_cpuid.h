#pragma once
#if defined(__AVX__) || defined(__AVX2__)
#error "algo_cpuid.h MUST only be included in baseline x86-64 TUs (NO /arch:AVX or /arch:AVX2)"
#endif

#include <atomic>
#include <cstdint>
#include <intrin.h>

namespace eng::algo {

struct SimdCaps {
    bool has_ssse3                = false;
    bool has_popcnt               = false;
    bool has_avx2_full            = false;
    bool has_lzcnt                = false;
    // Extended capabilities appended at the end for ABI compatibility:
    bool has_fast_bmi2_pdep       = false;
    bool has_avx512_vl_bw         = false;
    bool has_zen4_slow_vpcompress = false;
    bool has_waitpkg              = false;
    bool has_pclmulqdq            = false;
    bool is_skylake_popcnt_dep    = false;
};

inline SimdCaps ProbeSimdCapsOnce() noexcept {
    SimdCaps c{};
    int regs[4]{};
    __cpuidex(regs, 0, 0);
    const int max_leaf = regs[0];
    if (max_leaf < 1) return c;

    const bool is_amd = (static_cast<uint32_t>(regs[1]) == 0x68747541u && // "Auth"
                         static_cast<uint32_t>(regs[3]) == 0x69746E65u && // "enti"
                         static_cast<uint32_t>(regs[2]) == 0x444D4163u);  // "cAMD"
    const bool is_intel = (static_cast<uint32_t>(regs[1]) == 0x756E6547u && // "Genu"
                           static_cast<uint32_t>(regs[3]) == 0x49656E69u && // "ineI"
                           static_cast<uint32_t>(regs[2]) == 0x6C65746Eu);  // "ntel"

    __cpuidex(regs, 1, 0);
    const uint32_t eax1     = static_cast<uint32_t>(regs[0]);
    const uint32_t base_fam = (eax1 >> 8) & 0x0Fu;
    const uint32_t base_mod = (eax1 >> 4) & 0x0Fu;
    const uint32_t ext_fam  = (eax1 >> 20) & 0xFFu;
    const uint32_t ext_mod  = (eax1 >> 16) & 0x0Fu;
    const uint32_t family   = (base_fam == 0x0Fu) ? (base_fam + ext_fam) : base_fam;
    const uint32_t model    = (base_fam == 0x06u || base_fam == 0x0Fu)
                                  ? ((ext_mod << 4) | base_mod)
                                  : base_mod;

    const uint32_t ecx1    = static_cast<uint32_t>(regs[2]);
    c.has_pclmulqdq        = (ecx1 & (1u << 1))  != 0u;
    c.has_ssse3            = (ecx1 & (1u << 9))  != 0u;
    const bool has_fma     = (ecx1 & (1u << 12)) != 0u;
    c.has_popcnt           = (ecx1 & (1u << 23)) != 0u;
    const bool has_osxsave = (ecx1 & (1u << 27)) != 0u;
    const bool has_avx     = (ecx1 & (1u << 28)) != 0u;

    if (max_leaf >= 7) {
        __cpuidex(regs, 7, 0);
        const uint32_t ebx7 = static_cast<uint32_t>(regs[1]);
        const uint32_t ecx7 = static_cast<uint32_t>(regs[2]);

        const bool has_bmi1     = (ebx7 & (1u << 3))  != 0u;
        const bool has_avx2     = (ebx7 & (1u << 5))  != 0u;
        const bool has_bmi2     = (ebx7 & (1u << 8))  != 0u;
        const bool has_avx512f  = (ebx7 & (1u << 16)) != 0u;
        const bool has_avx512bw = (ebx7 & (1u << 30)) != 0u;
        const bool has_avx512vl = (ebx7 & (1u << 31)) != 0u;
        c.has_waitpkg           = (ecx7 & (1u << 5))  != 0u;

        // AMD Zen 1/2 (Family 0x17) and Excavator (Family 0x15) microcode PDEP/PEXT (~18 cyc).
        c.has_fast_bmi2_pdep = has_bmi2 && !(is_amd && (family == 0x17u || family == 0x15u));

        if (has_osxsave) {
            const uint64_t xcr0      = _xgetbv(0);
            const bool os_avx_ok     = (xcr0 & 0x06ULL) == 0x06ULL;
            const bool os_avx512_ok  = (xcr0 & 0xE6ULL) == 0xE6ULL;
            if (os_avx_ok && has_avx && has_fma && c.has_popcnt && has_avx2 && has_bmi1 && has_bmi2) {
                c.has_avx2_full = true;
            }
            if (os_avx512_ok && has_avx512f && has_avx512vl && has_avx512bw) {
                c.has_avx512_vl_bw = true;
            }
        }
    }

    // AMD Zen 4 (Family 0x19, Models 0x10..0x1F and 0x60..0x7F) has slow microcoded VPCOMPRESS.
    c.has_zen4_slow_vpcompress = is_amd && family == 0x19u &&
        ((model >= 0x10u && model <= 0x1Fu) || (model >= 0x60u && model <= 0x7Fu));

    // Intel Family 6 Sandy Bridge .. Skylake/Comet Lake cores suffer POPCNT false dest dependency.
    if (c.has_popcnt && is_intel && family == 0x06u) {
        switch (model) {
            case 0x2Au: case 0x2Du: // Sandy Bridge
            case 0x3Au: case 0x3Eu: // Ivy Bridge
            case 0x3Cu: case 0x3Fu: case 0x45u: case 0x46u: // Haswell
            case 0x3Du: case 0x47u: case 0x4Fu: case 0x56u: // Broadwell
            case 0x4Eu: case 0x5Eu: case 0x55u: // Skylake / Cascade / Cooper Lake
            case 0x8Eu: case 0x9Eu: case 0xA5u: case 0xA6u: // Kaby / Coffee / Comet Lake
                c.is_skylake_popcnt_dep = true;
                break;
            default:
                break;
        }
    }

    __cpuidex(regs, static_cast<int>(0x80000000u), 0);
    const uint32_t max_ext_leaf = static_cast<uint32_t>(regs[0]);
    if (max_ext_leaf >= 0x80000001u) {
        __cpuidex(regs, static_cast<int>(0x80000001u), 0);
        c.has_lzcnt = (static_cast<uint32_t>(regs[2]) & (1u << 5)) != 0u;
    }
    return c;
}

inline SimdCaps GetSimdCaps() noexcept {
    static constexpr uint32_t kInitBit        = 1u << 0;
    static constexpr uint32_t kSsse3Bit       = 1u << 1;
    static constexpr uint32_t kPopcntBit      = 1u << 2;
    static constexpr uint32_t kAvx2Bit        = 1u << 3;
    static constexpr uint32_t kLzcntBit       = 1u << 4;
    static constexpr uint32_t kFastBmi2Bit    = 1u << 5;
    static constexpr uint32_t kAvx512VlBwBit  = 1u << 6;
    static constexpr uint32_t kZen4SlowVpcBit = 1u << 7;
    static constexpr uint32_t kWaitpkgBit     = 1u << 8;
    static constexpr uint32_t kPclmulqdqBit   = 1u << 9;
    static constexpr uint32_t kSklPopcntBit   = 1u << 10;

    static std::atomic<uint32_t> s_caps_bits{0u};
    uint32_t bits = s_caps_bits.load(std::memory_order_acquire);
    if ((bits & kInitBit) == 0u) {
        const SimdCaps probed = ProbeSimdCapsOnce();
        bits = kInitBit
             | (probed.has_ssse3                ? kSsse3Bit       : 0u)
             | (probed.has_popcnt               ? kPopcntBit      : 0u)
             | (probed.has_avx2_full            ? kAvx2Bit        : 0u)
             | (probed.has_lzcnt                ? kLzcntBit       : 0u)
             | (probed.has_fast_bmi2_pdep       ? kFastBmi2Bit    : 0u)
             | (probed.has_avx512_vl_bw         ? kAvx512VlBwBit  : 0u)
             | (probed.has_zen4_slow_vpcompress ? kZen4SlowVpcBit : 0u)
             | (probed.has_waitpkg              ? kWaitpkgBit     : 0u)
             | (probed.has_pclmulqdq            ? kPclmulqdqBit   : 0u)
             | (probed.is_skylake_popcnt_dep    ? kSklPopcntBit   : 0u);
        s_caps_bits.store(bits, std::memory_order_release);
    }
    SimdCaps out{};
    out.has_ssse3                = (bits & kSsse3Bit)       != 0u;
    out.has_popcnt               = (bits & kPopcntBit)      != 0u;
    out.has_avx2_full            = (bits & kAvx2Bit)        != 0u;
    out.has_lzcnt                = (bits & kLzcntBit)       != 0u;
    out.has_fast_bmi2_pdep       = (bits & kFastBmi2Bit)    != 0u;
    out.has_avx512_vl_bw         = (bits & kAvx512VlBwBit)  != 0u;
    out.has_zen4_slow_vpcompress = (bits & kZen4SlowVpcBit) != 0u;
    out.has_waitpkg              = (bits & kWaitpkgBit)     != 0u;
    out.has_pclmulqdq            = (bits & kPclmulqdqBit)   != 0u;
    out.is_skylake_popcnt_dep    = (bits & kSklPopcntBit)   != 0u;
    return out;
}

}
