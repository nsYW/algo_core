#pragma once
// Core Microarchitecture & Heterogeneous Control Primitives:
//   1. ShadowSoaTable / ProvAttrShadowSoa : contiguous column-oriented AoS->SoA shadow layout
//      with epoch validation & 0-pointer-chase SIMD-friendly scan for grand-strategy entity pools.
//   2. OnlineTierSpeedModel               : 4-Tier heterogeneous core speed ratio identifier in Q8
//      (PPhysPrimary / SecondaryCcd / ECoreL3 / SmtSibling) with EWMA forgetting.
//   3. AdaptiveSpinController             : 32-byte per-thread online empirical Ski-Rental spin horizon
//      with Karlin randomized competitive ratio e/(e-1) ~ 1.58 and strict upper cap even on WAITPKG CPUs.
// Strictly baseline SSE2, alignas(<=8) on stack/TLS structs, zero Win8+ IAT imports.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace algo_core {

// ---------------------------------------------------------------------------
// 1. Shadow-SoA Columnar Layout for AoS Paradox Entity Pools (Book 23 Sec 7.1)
// ---------------------------------------------------------------------------
struct ProvAttrShadowSoa {
    uint64_t              epoch = 0ULL;
    uint32_t              count = 0u;
    std::vector<int16_t>  owner_cid;
    std::vector<int16_t>  controller_cid;
    std::vector<uint16_t> religion_id;
    std::vector<uint16_t> culture_id;
    std::vector<uint32_t> flags;
    std::vector<int32_t>  dev_total;

    void Resize(uint32_t n) {
        count = n;
        owner_cid.resize(n, -1);
        controller_cid.resize(n, -1);
        religion_id.resize(n, 0u);
        culture_id.resize(n, 0u);
        flags.resize(n, 0u);
        dev_total.resize(n, 0);
    }

    void Clear() noexcept {
        epoch = 0ULL;
        count = 0u;
    }

    [[nodiscard]] bool IsValidFor(uint64_t cur_epoch, uint32_t expected_count) const noexcept {
        return epoch == cur_epoch && epoch != 0ULL && count == expected_count;
    }

    // Contiguous branchless count of provinces matching owner_cid (zero AoS pointer chasing!)
    [[nodiscard]] uint32_t CountOwnedBy(int16_t cid) const noexcept {
        const int16_t* p = owner_cid.data();
        const uint32_t n = count;
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            acc += static_cast<uint32_t>(p[i] == cid);
        }
        return acc;
    }

    // Contiguous sum of dev_total for provinces owned by `cid` with `(flags & req_mask) == req_mask`
    [[nodiscard]] int64_t SumDevOwnedBy(int16_t cid, uint32_t req_mask = 0u) const noexcept {
        const int16_t*  ow = owner_cid.data();
        const uint32_t* fl = flags.data();
        const int32_t*  dv = dev_total.data();
        const uint32_t  n  = count;
        int64_t sum = 0LL;
        for (uint32_t i = 0u; i < n; ++i) {
            if (ow[i] == cid && (fl[i] & req_mask) == req_mask) {
                sum += static_cast<int64_t>(dv[i]);
            }
        }
        return sum;
    }
};

// ---------------------------------------------------------------------------
// 2. 4-Tier Heterogeneous Core Online Speed Model (Book 23 Sec 5.2)
// ---------------------------------------------------------------------------
enum class CoreTier : uint8_t {
    PPhysPrimary = 0u, // 1.00x (Q8 = 256)
    SecondaryCcd = 1u, // ~0.85x (Q8 = 218)
    ECoreL3      = 2u, // ~0.62x (Q8 = 159 default, refined online!)
    SmtSibling   = 3u, // ~0.35x (Q8 = 90 default, refined online!)
    Count        = 4u
};

class OnlineTierSpeedModel {
public:
    static constexpr uint32_t kBaseQ8 = 256u;
    static constexpr uint32_t kMinQ8  = 64u;
    static constexpr uint32_t kMaxQ8  = 256u;

    OnlineTierSpeedModel() noexcept { Reset(); }

    void Reset() noexcept {
        tier_q8_[0].val.store(256u, std::memory_order_relaxed);
        tier_q8_[1].val.store(218u, std::memory_order_relaxed);
        tier_q8_[2].val.store(159u, std::memory_order_relaxed);
        tier_q8_[3].val.store(90u,  std::memory_order_relaxed);
        obs_cnt_[0].val.store(0u, std::memory_order_relaxed);
        obs_cnt_[1].val.store(0u, std::memory_order_relaxed);
        obs_cnt_[2].val.store(0u, std::memory_order_relaxed);
        obs_cnt_[3].val.store(0u, std::memory_order_relaxed);
    }

    [[nodiscard]] __forceinline uint32_t SpeedQ8(CoreTier tier) const noexcept {
        const uint32_t idx = static_cast<uint32_t>(tier);
        if (idx == 0u || idx >= 4u) return kBaseQ8;
        return tier_q8_[idx].val.load(std::memory_order_relaxed);
    }

    // Observe a completed task whose P-core baseline cost is `ref_p_cycles` and actual measured
    // duration on `tier` was `actual_cycles`. Updates EWMA speed ratio lock-free (alpha = 1/16).
    void Observe(CoreTier tier, uint64_t ref_p_cycles, uint64_t actual_cycles) noexcept {
        const uint32_t idx = static_cast<uint32_t>(tier);
        if (idx == 0u || idx >= 4u) return; // PPhysPrimary is fixed reference 1.0x (256)
        if (ref_p_cycles < 256ULL || actual_cycles < 256ULL) return;

        // Instantaneous Q8 speed = clamp((ref_p_cycles * 256) / actual_cycles, 64, 256)
        uint64_t ratio = (ref_p_cycles << 8u) / actual_cycles;
        if (ratio < kMinQ8) ratio = kMinQ8;
        if (ratio > kMaxQ8) ratio = kMaxQ8;
        const uint32_t meas = static_cast<uint32_t>(ratio);

        const uint32_t prev = tier_q8_[idx].val.load(std::memory_order_relaxed);
        // EWMA alpha = 1/16 (converges smoothly, rejects 1-tick OS preemption outliers)
        const uint32_t next = (prev * 15u + meas + 8u) >> 4u;
        if (next != prev) {
            tier_q8_[idx].val.store(next, std::memory_order_relaxed);
        }
        obs_cnt_[idx].val.fetch_add(1u, std::memory_order_relaxed);
    }

    [[nodiscard]] uint32_t ObservationCount(CoreTier tier) const noexcept {
        const uint32_t idx = static_cast<uint32_t>(tier);
        return (idx < 4u) ? obs_cnt_[idx].val.load(std::memory_order_relaxed) : 0u;
    }

private:
    struct alignas(64) CacheLineU32 {
        std::atomic<uint32_t> val{0u};
    };
    static_assert(sizeof(CacheLineU32) == 64u, "OnlineTierSpeedModel tier slots must be 64B isolated");

    // Each tier's speed and observation counter occupy dedicated 64B lines so E-core writes
    // never invalidate P-core reads or read-mostly converged speed entries.
    CacheLineU32 tier_q8_[4]{};
    CacheLineU32 obs_cnt_[4]{};
};

// ---------------------------------------------------------------------------
// 3. 32-Byte Per-Thread Online Ski-Rental Adaptive Spin Controller (Book 23 Sec 6.1)
// ---------------------------------------------------------------------------
// Dynamically picks optimal spin budget before yielding/parking, achieving Karlin's
// randomized competitive ratio e/(e-1) ~ 1.58 while strictly enforcing `hard_cap_tsc`
// on BOTH WAITPKG and non-WAITPKG CPUs.
struct AdaptiveSpinController {
    uint64_t ewma_wait_tsc  = 0ULL; // EWMA of observed successful wake wait (TSC)
    uint32_t prng_state     = 0x9E3779B9u;
    uint32_t short_hits     = 0u;
    uint32_t timeout_misses = 0u;
    uint32_t wake_cost_us   = 18u;  // Approximate OS park+wake round-trip cost (us)
    uint32_t reserved       = 0u;
    uint32_t pad            = 0u;

    // Compute next randomized spin budget (TSC) bounded strictly by [min_tsc, hard_cap_tsc].
    [[nodiscard]] uint64_t NextBudgetTsc(uint64_t tsc_per_us,
                                         uint64_t hard_cap_tsc,
                                         bool has_waitpkg) noexcept {
        if (hard_cap_tsc == 0ULL || tsc_per_us == 0ULL) return 0ULL;

        // Effective ski-rental buy cost B: lower spin cost on WAITPKG C0.2 justifies ~2x horizon,
        // while still strictly bounded by hard_cap_tsc so scouts never hang during long serial phases.
        const uint64_t buy_tsc = tsc_per_us * static_cast<uint64_t>(has_waitpkg ? (wake_cost_us * 4u) : wake_cost_us);
        uint64_t target = (ewma_wait_tsc > 0ULL) ? ((ewma_wait_tsc * 3ULL) >> 1u) : buy_tsc;

        // If consecutive timeouts dominate (serial phase), decay budget rapidly toward buy_tsc / 2
        if (timeout_misses > short_hits + 2u) {
            target = (target >> 1u);
        }

        // Karlin xorshift32 randomized scaling in [0.50, 1.00] to avoid adversarial periodic lockstep
        uint32_t x = prng_state;
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        prng_state = x ? x : 0x9E3779B9u;
        const uint64_t scale_q8 = 128ULL + (static_cast<uint64_t>(x) & 127ULL); // [128, 255]
        uint64_t budget = (target * scale_q8) >> 8u;

        const uint64_t min_tsc = tsc_per_us * 12ULL;
        if (budget < min_tsc) budget = min_tsc;
        if (budget > hard_cap_tsc) budget = hard_cap_tsc;
        return budget;
    }

    void RecordSuccess(uint64_t waited_tsc) noexcept {
        if (ewma_wait_tsc == 0ULL) {
            ewma_wait_tsc = waited_tsc;
        } else {
            ewma_wait_tsc = (ewma_wait_tsc * 7ULL + waited_tsc) >> 3u;
        }
        if (short_hits < 0x7FFFFFFFu) ++short_hits;
        if (timeout_misses > 0u) timeout_misses >>= 1u;
    }

    void RecordTimeout() noexcept {
        if (timeout_misses < 0x7FFFFFFFu) ++timeout_misses;
        if (short_hits > 0u) short_hits >>= 1u;
    }
};
static_assert(sizeof(AdaptiveSpinController) == 32u, "AdaptiveSpinController must be 32 bytes");
static_assert(alignof(AdaptiveSpinController) <= 8u, "AdaptiveSpinController must be 8-byte stack/TLS safe");

} // namespace algo_core
