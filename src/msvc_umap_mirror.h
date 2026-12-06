#pragma once
#include "seqlock_ring.h"
#include "umbra_map.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

namespace eng::algo {

__forceinline bool ReadMsvcStdStringView(const void* std_str_void, const char*& out_data, uint32_t& out_len) noexcept {
    if (!std_str_void) return false;
    const auto* sb = reinterpret_cast<const uint8_t*>(std_str_void);
    const uint64_t len64 = *reinterpret_cast<const uint64_t*>(sb + 0x10u);
    const uint64_t cap64 = *reinterpret_cast<const uint64_t*>(sb + 0x18u);
    if (len64 > 65536ULL || cap64 < len64) return false;
    out_data = (cap64 >= 16ULL)
        ? *reinterpret_cast<const char* const*>(sb)
        : reinterpret_cast<const char*>(sb);
    if (!out_data) return false;
    out_len = static_cast<uint32_t>(len64);
    return true;
}

class MsvcStringMapMirror {
    struct Slot {
        uint64_t    hash    = 0;
        uint32_t    len     = 0;
        uint32_t    prefix4 = 0;
        const char* str_ptr = nullptr;
        void*       val_ptr = nullptr;
    };

    struct Snapshot {
        uintptr_t         map_ptr   = 0;
        uintptr_t         head_ptr  = 0;
        uint64_t          map_size  = 0;
        uint32_t          mask      = 0;
        std::vector<Slot> slots;
    };

    struct ReaderGuard {
        std::atomic<uint32_t>& cnt;
        bool active = false;

        explicit ReaderGuard(std::atomic<uint32_t>& c) noexcept : cnt(c) {
            Acquire();
        }
        ~ReaderGuard() noexcept {
            Release();
        }
        ReaderGuard(const ReaderGuard&) = delete;
        ReaderGuard& operator=(const ReaderGuard&) = delete;

        __forceinline void Acquire() noexcept {
            if (!active) {
                cnt.fetch_add(1u, std::memory_order_seq_cst);
                active = true;
            }
        }
        __forceinline void Release() noexcept {
            if (active) {
                cnt.fetch_sub(1u, std::memory_order_release);
                active = false;
            }
        }
    };

    std::atomic<const Snapshot*>      cur_{nullptr};
    alignas(64) std::atomic<uint32_t> active_readers_{0};
    alignas(128) std::atomic_flag     build_lock_ = ATOMIC_FLAG_INIT;
    std::vector<const Snapshot*>      retired_;

    __forceinline static uint32_t LoadPrefix4(const char* s, uint32_t len) noexcept {
        if (len >= 4u) {
            uint32_t v = 0;
            std::memcpy(&v, s, 4);
            return v;
        }
        uint32_t v = 0;
        for (uint32_t i = 0; i < len; ++i) {
            v |= static_cast<uint32_t>(static_cast<uint8_t>(s[i])) << (i * 8u);
        }
        return v;
    }

    __forceinline void LockBuild() noexcept {
        for (;;) {
            if (!build_lock_.test_and_set(std::memory_order_acquire)) {
                return;
            }
            while (build_lock_.test(std::memory_order_relaxed)) {
                CpuPause();
            }
        }
    }

    __forceinline void UnlockBuild() noexcept {
        build_lock_.clear(std::memory_order_release);
    }

    const Snapshot* RebuildAndAcquireReader(const uint8_t* map_base, uintptr_t head, uint64_t sz,
                                            ReaderGuard& guard) noexcept {
        LockBuild();
        const Snapshot* cur = cur_.load(std::memory_order_relaxed);
        const uintptr_t map_u = reinterpret_cast<uintptr_t>(map_base);
        if (cur && cur->map_ptr == map_u && cur->head_ptr == head && cur->map_size == sz) {
            guard.Acquire();
            UnlockBuild();
            return cur;
        }
        if (!head || sz == 0ULL || sz > 262144ULL) {
            UnlockBuild();
            return nullptr;
        }

        uint32_t cap = 64u;
        while (cap < static_cast<uint32_t>(sz) * 2u) cap <<= 1u;
        if (cap > (1u << 20)) {
            UnlockBuild();
            return nullptr;
        }

        auto* snap = new (std::nothrow) Snapshot();
        if (!snap) {
            UnlockBuild();
            return nullptr;
        }
        try {
            snap->map_ptr  = map_u;
            snap->head_ptr = head;
            snap->map_size = sz;
            snap->mask     = cap - 1u;
            snap->slots.resize(cap);
        } catch (...) {
            delete snap;
            UnlockBuild();
            return nullptr;
        }

        uintptr_t node = *reinterpret_cast<const uintptr_t*>(head);
        uint64_t guard_cnt = 0;
        bool ok = true;
        while (node && node != head && ++guard_cnt <= sz + 1ULL) {
            const auto* nb = reinterpret_cast<const uint8_t*>(node);
            const char* sdata = nullptr;
            uint32_t slen = 0;
            if (!ReadMsvcStdStringView(nb + 0x10u, sdata, slen)) {
                ok = false;
                break;
            }
            void* val = *reinterpret_cast<void* const*>(nb + 0x30u);
            const uint64_t h   = HashStringView64(sdata, slen);
            const uint32_t pfx = LoadPrefix4(sdata, slen);
            uint32_t idx = static_cast<uint32_t>(h) & snap->mask;
            while (snap->slots[idx].hash != 0ULL) {
                idx = (idx + 1u) & snap->mask;
            }
            snap->slots[idx] = {h, slen, pfx, sdata, val};
            node = *reinterpret_cast<const uintptr_t*>(node);
        }

        if (!ok || node != head || guard_cnt != sz) {
            delete snap;
            UnlockBuild();
            return nullptr;
        }

        if (cur) {
            try {
                retired_.push_back(cur);
            } catch (...) {
            }
        }
        cur_.store(snap, std::memory_order_seq_cst);

        // Opportunistically reclaim retired snapshots if no readers are in flight.
        if (!retired_.empty() && active_readers_.load(std::memory_order_seq_cst) == 0u) {
            for (const Snapshot* p : retired_) delete p;
            retired_.clear();
        }

        guard.Acquire();
        UnlockBuild();
        return snap;
    }

public:
    MsvcStringMapMirror() = default;
    MsvcStringMapMirror(const MsvcStringMapMirror&) = delete;
    MsvcStringMapMirror& operator=(const MsvcStringMapMirror&) = delete;

    ~MsvcStringMapMirror() noexcept {
        Reset(false);
    }

    __forceinline bool TryFind(const void* map_base_void, const void* std_str_key, void*& out_val) noexcept {
        if (!map_base_void || !std_str_key) return false;
        const auto* map_base = reinterpret_cast<const uint8_t*>(map_base_void);
        const uintptr_t head = *reinterpret_cast<const uintptr_t*>(map_base + 0x08u);
        const uint64_t  sz   = *reinterpret_cast<const uint64_t*>(map_base + 0x10u);
        if (!head || sz == 0ULL) return false;

        const char* kdata = nullptr;
        uint32_t klen = 0;
        if (!ReadMsvcStdStringView(std_str_key, kdata, klen)) return false;

        const uintptr_t map_u = reinterpret_cast<uintptr_t>(map_base);
        ReaderGuard guard(active_readers_);
        const Snapshot* snap = cur_.load(std::memory_order_seq_cst);
        if (!snap || snap->map_ptr != map_u || snap->head_ptr != head || snap->map_size != sz) {
            guard.Release();
            snap = RebuildAndAcquireReader(map_base, head, sz, guard);
            if (!snap) return false;
        }

        const uint64_t h   = HashStringView64(kdata, klen);
        const uint32_t pfx = LoadPrefix4(kdata, klen);
        const uint32_t m   = snap->mask;
        const Slot* slots  = snap->slots.data();
        uint32_t idx       = static_cast<uint32_t>(h) & m;
        out_val            = nullptr;
        for (;;) {
            const Slot& s = slots[idx];
            if (s.hash == 0ULL) break;
            if (s.hash == h && s.len == klen && s.prefix4 == pfx &&
                (klen <= 4u || std::memcmp(s.str_ptr + 4, kdata + 4, klen - 4u) == 0)) {
                out_val = s.val_ptr;
                break;
            }
            idx = (idx + 1u) & m;
        }
        return true;
    }

    void Reset(bool process_terminating = false) noexcept {
        if (process_terminating) {
            cur_.store(nullptr, std::memory_order_relaxed);
            return;
        }
        LockBuild();
        const Snapshot* cur = cur_.exchange(nullptr, std::memory_order_seq_cst);
        if (cur) {
            try {
                retired_.push_back(cur);
                cur = nullptr;
            } catch (...) {
                // Keep cur locally so we still reclaim it once readers drain.
            }
        }
        // Bounded drain waiting for in-flight readers to exit TryFind.
        constexpr uint32_t kPauseSpins = 64u;
        constexpr uint32_t kMaxSpins   = 65536u;
        uint32_t spin = 0u;
        while (active_readers_.load(std::memory_order_seq_cst) != 0u && spin < kMaxSpins) {
            if (spin < kPauseSpins) {
                CpuPause();
            } else {
                std::this_thread::yield();
            }
            ++spin;
        }
        if (active_readers_.load(std::memory_order_acquire) == 0u) {
            delete cur;
            for (const Snapshot* p : retired_) delete p;
            retired_.clear();
        }
        UnlockBuild();
    }
};

}
