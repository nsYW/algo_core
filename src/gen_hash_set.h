#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace algo_core {

struct SplitMixKeyHash {
    template <typename Key>
    __forceinline uint32_t operator()(const Key& k) const noexcept {
        uint64_t x = 0ULL;
        if constexpr (std::is_pointer_v<Key>) {
            x = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(k));
        } else if constexpr (std::is_enum_v<Key>) {
            x = static_cast<uint64_t>(static_cast<std::underlying_type_t<Key>>(k));
        } else {
            x = static_cast<uint64_t>(k);
        }
        x ^= x >> 30u;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27u;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31u;
        return static_cast<uint32_t>(x ^ (x >> 32u));
    }
};

template <typename Key, uint32_t CapPow2, typename Hasher = SplitMixKeyHash>
struct GenHashSet {
    static_assert(CapPow2 >= 2u && (CapPow2 & (CapPow2 - 1u)) == 0u,
                  "GenHashSet CapPow2 must be a power of 2 >= 2");

    static constexpr uint32_t kMask = CapPow2 - 1u;

    uint32_t gen   = 1u;
    uint32_t count = 0u;
    uint32_t slot_gen[CapPow2]{};
    Key      keys[CapPow2]{};

    __forceinline void Clear() noexcept {
        count = 0u;
        ++gen;
        if (gen == 0u) {
            std::memset(slot_gen, 0, sizeof(slot_gen));
            gen = 1u;
        }
    }

    [[nodiscard]] __forceinline bool Contains(const Key& k) const noexcept {
        const uint32_t h = Hasher{}(k) & kMask;
        for (uint32_t probe = 0u; probe < CapPow2; ++probe) {
            const uint32_t idx = (h + probe) & kMask;
            if (slot_gen[idx] != gen) return false;
            if (keys[idx] == k) return true;
        }
        return false;
    }

    // Returns true if k was newly inserted, false if already present or table is full.
    __forceinline bool Insert(const Key& k) noexcept {
        const uint32_t h = Hasher{}(k) & kMask;
        for (uint32_t probe = 0u; probe < CapPow2; ++probe) {
            const uint32_t idx = (h + probe) & kMask;
            if (slot_gen[idx] != gen) {
                slot_gen[idx] = gen;
                keys[idx]     = k;
                ++count;
                return true;
            }
            if (keys[idx] == k) return false;
        }
        return false;
    }

    [[nodiscard]] __forceinline uint32_t Size() const noexcept { return count; }
    [[nodiscard]] __forceinline bool Empty() const noexcept { return count == 0u; }
    [[nodiscard]] __forceinline bool Full() const noexcept { return count >= CapPow2; }
    [[nodiscard]] static constexpr uint32_t Capacity() noexcept { return CapPow2; }
};

} // namespace algo_core

namespace eng::algo {
using ::algo_core::SplitMixKeyHash;
using ::algo_core::GenHashSet;
} // namespace eng::algo
