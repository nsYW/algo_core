#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace algo_core {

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

    [[nodiscard]] uint32_t CountOwnedBy(int16_t cid) const noexcept {
        const int16_t* p = owner_cid.data();
        const uint32_t n = count;
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            acc += static_cast<uint32_t>(p[i] == cid);
        }
        return acc;
    }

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

enum class CoreTier : uint8_t {
    PPhysPrimary = 0u,
    SecondaryCcd = 1u,
    ECoreL3      = 2u,
    SmtSibling   = 3u,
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

    void Observe(CoreTier tier, uint64_t ref_p_cycles, uint64_t actual_cycles) noexcept {
        const uint32_t idx = static_cast<uint32_t>(tier);
        if (idx == 0u || idx >= 4u) return;
        if (ref_p_cycles < 256ULL || actual_cycles < 256ULL) return;

        uint64_t ratio = (ref_p_cycles << 8u) / actual_cycles;
        if (ratio < kMinQ8) ratio = kMinQ8;
        if (ratio > kMaxQ8) ratio = kMaxQ8;
        const uint32_t meas = static_cast<uint32_t>(ratio);

        const uint32_t prev = tier_q8_[idx].val.load(std::memory_order_relaxed);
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

    CacheLineU32 tier_q8_[4]{};
    CacheLineU32 obs_cnt_[4]{};
};

struct AdaptiveSpinController {
    uint64_t ewma_wait_tsc  = 0ULL;
    uint32_t prng_state     = 0x9E3779B9u;
    uint32_t short_hits     = 0u;
    uint32_t timeout_misses = 0u;
    uint32_t wake_cost_us   = 18u;
    uint32_t reserved       = 0u;
    uint32_t pad            = 0u;

    [[nodiscard]] uint64_t NextBudgetTsc(uint64_t tsc_per_us,
                                         uint64_t hard_cap_tsc,
                                         bool has_waitpkg) noexcept {
        if (hard_cap_tsc == 0ULL || tsc_per_us == 0ULL) return 0ULL;

        const uint64_t buy_tsc = tsc_per_us * static_cast<uint64_t>(has_waitpkg ? (wake_cost_us * 4u) : wake_cost_us);
        uint64_t target = (ewma_wait_tsc > 0ULL) ? ((ewma_wait_tsc * 3ULL) >> 1u) : buy_tsc;

        if (timeout_misses > short_hits + 2u) {
            target = (target >> 1u);
        }

        uint32_t x = prng_state;
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        prng_state = x ? x : 0x9E3779B9u;
        const uint64_t scale_q8 = 128ULL + (static_cast<uint64_t>(x) & 127ULL);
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

}
