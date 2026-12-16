#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>
#include <functional>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace algo_core {

template <typename K>
struct Group15DefaultHash {
    [[nodiscard]] inline uint64_t operator()(const K& key) const noexcept {
        uint64_t h = 0ULL;
        if constexpr (std::is_integral_v<K>) {
            h = static_cast<uint64_t>(key);
        } else if constexpr (std::is_pointer_v<K>) {
            h = reinterpret_cast<uint64_t>(key);
        } else {
            h = static_cast<uint64_t>(std::hash<K>{}(key));
        }
        // Finalize with SplitMix64 avalanche so poor std::hash implementations do not cluster.
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
        return h;
    }
};

namespace detail {

[[nodiscard]] inline uint32_t Group15Ctz32(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0u;
    _BitScanForward(&idx, static_cast<unsigned long>(x));
    return static_cast<uint32_t>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctz(x));
#else
    uint32_t n = 0u;
    while ((x & 1u) == 0u) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

} // namespace detail

template <typename K,
          typename V,
          typename Hash     = Group15DefaultHash<K>,
          typename KeyEqual = std::equal_to<K>>
class Group15FlatMap {
public:
    static constexpr size_t   kSlotsPerGroup = 15u;
    static constexpr uint32_t kSlotMask15    = 0x7FFFu;

    struct ValuePair {
        K first;
        V second;
    };

    Group15FlatMap() noexcept = default;

    explicit Group15FlatMap(size_t initial_capacity) {
        if (initial_capacity > 0u) {
            Reserve(initial_capacity);
        }
    }

    ~Group15FlatMap() noexcept {
        DestroyAllAndFree();
    }

    Group15FlatMap(const Group15FlatMap& other)
        : hasher_(other.hasher_), eq_(other.eq_) {
        if (other.size_ > 0u) {
            Reserve(other.size_);
            other.ForEach([this](const K& k, const V& v) {
                (void)InsertOrAssign(k, v);
            });
        }
    }

    Group15FlatMap& operator=(const Group15FlatMap& other) {
        if (this == &other) return *this;
        Group15FlatMap tmp(other);
        Swap(tmp);
        return *this;
    }

    Group15FlatMap(Group15FlatMap&& other) noexcept
        : meta_(other.meta_),
          slots_(other.slots_),
          num_groups_(other.num_groups_),
          group_mask_(other.group_mask_),
          size_(other.size_),
          max_load_(other.max_load_),
          hasher_(std::move(other.hasher_)),
          eq_(std::move(other.eq_)) {
        other.meta_       = nullptr;
        other.slots_      = nullptr;
        other.num_groups_ = 0u;
        other.group_mask_ = 0u;
        other.size_       = 0u;
        other.max_load_   = 0u;
    }

    Group15FlatMap& operator=(Group15FlatMap&& other) noexcept {
        if (this == &other) return *this;
        DestroyAllAndFree();
        meta_             = other.meta_;
        slots_            = other.slots_;
        num_groups_       = other.num_groups_;
        group_mask_       = other.group_mask_;
        size_             = other.size_;
        max_load_         = other.max_load_;
        hasher_           = std::move(other.hasher_);
        eq_               = std::move(other.eq_);
        other.meta_       = nullptr;
        other.slots_      = nullptr;
        other.num_groups_ = 0u;
        other.group_mask_ = 0u;
        other.size_       = 0u;
        other.max_load_   = 0u;
        return *this;
    }

    void Swap(Group15FlatMap& other) noexcept {
        std::swap(meta_, other.meta_);
        std::swap(slots_, other.slots_);
        std::swap(num_groups_, other.num_groups_);
        std::swap(group_mask_, other.group_mask_);
        std::swap(size_, other.size_);
        std::swap(max_load_, other.max_load_);
        std::swap(hasher_, other.hasher_);
        std::swap(eq_, other.eq_);
    }

    [[nodiscard]] size_t Size() const noexcept { return size_; }
    [[nodiscard]] bool   Empty() const noexcept { return size_ == 0u; }
    [[nodiscard]] size_t GroupCount() const noexcept { return num_groups_; }
    [[nodiscard]] size_t Capacity() const noexcept { return num_groups_ * kSlotsPerGroup; }
    [[nodiscard]] size_t MaxLoad() const noexcept { return max_load_; }

    void Clear() noexcept {
        if (num_groups_ == 0u) return;
        if constexpr (!std::is_trivially_destructible_v<ValuePair>) {
            for (size_t g = 0u; g < num_groups_; ++g) {
                for (size_t s = 0u; s < kSlotsPerGroup; ++s) {
                    if (meta_[g].bytes[s] != 0u) {
                        SlotPtr(g, s)->~ValuePair();
                    }
                }
            }
        }
        std::memset(meta_, 0, num_groups_ * sizeof(GroupMeta));
        size_ = 0u;
    }

    void Reserve(size_t expected_elements) {
        if (expected_elements <= max_load_) return;
        const size_t min_slots  = (expected_elements * 8u + 6u) / 7u;
        const size_t min_groups = (min_slots + kSlotsPerGroup - 1u) / kSlotsPerGroup;
        size_t       ng         = 1u;
        while (ng < min_groups) ng <<= 1;
        while (ComputeMaxLoad(ng) < expected_elements) ng <<= 1;
        Rehash(ng);
    }

    void Rehash(size_t new_num_groups) {
        size_t ng = 1u;
        while (ng < new_num_groups) ng <<= 1;
        while (ComputeMaxLoad(ng) < size_) ng <<= 1;

        GroupMeta*   old_meta   = meta_;
        SlotStorage* old_slots  = slots_;
        const size_t old_groups = num_groups_;

        std::unique_ptr<GroupMeta[]>   new_meta(new GroupMeta[ng]{});
        std::unique_ptr<SlotStorage[]> new_slots(new SlotStorage[ng * kSlotsPerGroup]);

        meta_       = new_meta.release();
        slots_      = new_slots.release();
        num_groups_ = ng;
        group_mask_ = ng - 1u;
        max_load_   = ComputeMaxLoad(ng);
        size_       = 0u;

        if (old_meta && old_slots) {
            for (size_t g = 0u; g < old_groups; ++g) {
                for (size_t s = 0u; s < kSlotsPerGroup; ++s) {
                    if (old_meta[g].bytes[s] != 0u) {
                        ValuePair* old_kv = reinterpret_cast<ValuePair*>(&old_slots[g * kSlotsPerGroup + s]);
                        InsertUniqueUnchecked(std::move(old_kv->first), std::move(old_kv->second));
                        old_kv->~ValuePair();
                    }
                }
            }
            delete[] old_meta;
            delete[] old_slots;
        }
    }

    [[nodiscard]] V* Find(const K& key) noexcept {
        if (size_ == 0u) return nullptr;
        const uint64_t h       = static_cast<uint64_t>(hasher_(key));
        const uint8_t  tag     = TagOf(h);
        const uint8_t  ofw_bit = OfwBitOf(h);
        const __m128i  vtag    = _mm_set1_epi8(static_cast<char>(tag));

        size_t g    = static_cast<size_t>(h) & group_mask_;
        size_t step = 1u;
        for (;;) {
            const __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(meta_[g].bytes));
            uint32_t      msk = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, vtag))) & kSlotMask15;
            while (msk != 0u) {
                const uint32_t s = detail::Group15Ctz32(msk);
                msk &= (msk - 1u);
                ValuePair* kv = SlotPtr(g, s);
                if (eq_(kv->first, key)) {
                    return &kv->second;
                }
            }
            if ((meta_[g].bytes[15] & ofw_bit) == 0u) {
                return nullptr;
            }
            g = (g + step) & group_mask_;
            ++step;
            if (step > num_groups_) return nullptr;
        }
    }

    [[nodiscard]] const V* Find(const K& key) const noexcept {
        return const_cast<Group15FlatMap*>(this)->Find(key);
    }

    [[nodiscard]] bool Contains(const K& key) const noexcept {
        return Find(key) != nullptr;
    }

    // Inserts (key, val) if absent, or overwrites existing value.
    // Returns true if a new element was inserted, false if an existing element was updated.
    template <typename ValueArg>
    bool InsertOrAssign(const K& key, ValueArg&& val) {
        if (size_ >= max_load_) {
            Rehash((num_groups_ == 0u) ? 1u : (num_groups_ << 1));
        }

        const uint64_t h       = static_cast<uint64_t>(hasher_(key));
        const uint8_t  tag     = TagOf(h);
        const uint8_t  ofw_bit = OfwBitOf(h);
        const __m128i  vtag    = _mm_set1_epi8(static_cast<char>(tag));
        const __m128i  vzero   = _mm_setzero_si128();

        size_t g           = static_cast<size_t>(h) & group_mask_;
        size_t step        = 1u;
        bool   found_empty = false;
        size_t empty_g     = 0u;
        size_t empty_s     = 0u;

        for (;;) {
            const __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(meta_[g].bytes));
            uint32_t      msk = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, vtag))) & kSlotMask15;
            while (msk != 0u) {
                const uint32_t s = detail::Group15Ctz32(msk);
                msk &= (msk - 1u);
                ValuePair* kv = SlotPtr(g, s);
                if (eq_(kv->first, key)) {
                    kv->second = std::forward<ValueArg>(val);
                    return false;
                }
            }

            if (!found_empty) {
                const uint32_t emsk =
                    static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, vzero))) & kSlotMask15;
                if (emsk != 0u) {
                    found_empty = true;
                    empty_g     = g;
                    empty_s     = detail::Group15Ctz32(emsk);
                }
            }

            if ((meta_[g].bytes[15] & ofw_bit) == 0u) {
                break;
            }
            g = (g + step) & group_mask_;
            ++step;
            if (step > num_groups_) break;
        }

        if (found_empty) {
            ::new (static_cast<void*>(SlotPtr(empty_g, empty_s))) ValuePair{key, std::forward<ValueArg>(val)};
            meta_[empty_g].bytes[empty_s] = tag;
            ++size_;
            return true;
        }

        // Otherwise continue probing from current group `g`, marking overflow bloom bit on each full group.
        for (;;) {
            meta_[g].bytes[15] |= ofw_bit;
            g = (g + step) & group_mask_;
            ++step;
            const __m128i  grp  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(meta_[g].bytes));
            const uint32_t emsk = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, vzero))) & kSlotMask15;
            if (emsk != 0u) {
                const size_t s = detail::Group15Ctz32(emsk);
                ::new (static_cast<void*>(SlotPtr(g, s))) ValuePair{key, std::forward<ValueArg>(val)};
                meta_[g].bytes[s] = tag;
                ++size_;
                return true;
            }
        }
    }

    // Zero-tombstone erase: clears tag byte to 0x00 without touching overflow bloom byte.
    bool Erase(const K& key) noexcept {
        if (size_ == 0u) return false;
        const uint64_t h       = static_cast<uint64_t>(hasher_(key));
        const uint8_t  tag     = TagOf(h);
        const uint8_t  ofw_bit = OfwBitOf(h);
        const __m128i  vtag    = _mm_set1_epi8(static_cast<char>(tag));

        size_t g    = static_cast<size_t>(h) & group_mask_;
        size_t step = 1u;
        for (;;) {
            const __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(meta_[g].bytes));
            uint32_t      msk = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, vtag))) & kSlotMask15;
            while (msk != 0u) {
                const uint32_t s = detail::Group15Ctz32(msk);
                msk &= (msk - 1u);
                ValuePair* kv = SlotPtr(g, s);
                if (eq_(kv->first, key)) {
                    kv->~ValuePair();
                    meta_[g].bytes[s] = 0u;
                    --size_;
                    return true;
                }
            }
            if ((meta_[g].bytes[15] & ofw_bit) == 0u) {
                return false;
            }
            g = (g + step) & group_mask_;
            ++step;
            if (step > num_groups_) return false;
        }
    }

    template <typename Fn>
    void ForEach(Fn&& fn) const {
        for (size_t g = 0u; g < num_groups_; ++g) {
            for (size_t s = 0u; s < kSlotsPerGroup; ++s) {
                if (meta_[g].bytes[s] != 0u) {
                    const ValuePair* kv = SlotPtr(g, s);
                    fn(kv->first, kv->second);
                }
            }
        }
    }

private:
    struct GroupMeta {
        uint8_t bytes[16]{}; // [0..14] = slot tags (0 = empty), [15] = 8-bit overflow bloom byte
    };

    struct SlotStorage {
        alignas(ValuePair) unsigned char raw[sizeof(ValuePair)];
    };

    [[nodiscard]] static constexpr size_t ComputeMaxLoad(size_t num_groups) noexcept {
        return (num_groups * kSlotsPerGroup * 7u) / 8u;
    }

    [[nodiscard]] static inline uint8_t TagOf(uint64_t h) noexcept {
        const uint8_t t = static_cast<uint8_t>((h >> 48) ^ (h >> 56));
        return (t == 0u) ? 1u : t;
    }

    [[nodiscard]] static inline uint8_t OfwBitOf(uint64_t h) noexcept {
        return static_cast<uint8_t>(1u << ((h >> 40) & 7u));
    }

    [[nodiscard]] inline ValuePair* SlotPtr(size_t g, size_t s) noexcept {
        return reinterpret_cast<ValuePair*>(&slots_[g * kSlotsPerGroup + s]);
    }

    [[nodiscard]] inline const ValuePair* SlotPtr(size_t g, size_t s) const noexcept {
        return reinterpret_cast<const ValuePair*>(&slots_[g * kSlotsPerGroup + s]);
    }

    void InsertUniqueUnchecked(K&& key, V&& val) {
        const uint64_t h       = static_cast<uint64_t>(hasher_(key));
        const uint8_t  tag     = TagOf(h);
        const uint8_t  ofw_bit = OfwBitOf(h);
        const __m128i  vzero   = _mm_setzero_si128();

        size_t g    = static_cast<size_t>(h) & group_mask_;
        size_t step = 1u;
        for (;;) {
            const __m128i  grp  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(meta_[g].bytes));
            const uint32_t emsk = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, vzero))) & kSlotMask15;
            if (emsk != 0u) {
                const size_t s = detail::Group15Ctz32(emsk);
                ::new (static_cast<void*>(SlotPtr(g, s))) ValuePair{std::move(key), std::move(val)};
                meta_[g].bytes[s] = tag;
                ++size_;
                return;
            }
            meta_[g].bytes[15] |= ofw_bit;
            g = (g + step) & group_mask_;
            ++step;
        }
    }

    void DestroyAllAndFree() noexcept {
        if (meta_ && slots_) {
            Clear();
            delete[] meta_;
            delete[] slots_;
        }
        meta_       = nullptr;
        slots_      = nullptr;
        num_groups_ = 0u;
        group_mask_ = 0u;
        size_       = 0u;
        max_load_   = 0u;
    }

    GroupMeta*   meta_       = nullptr;
    SlotStorage* slots_      = nullptr;
    size_t       num_groups_ = 0u;
    size_t       group_mask_ = 0u;
    size_t       size_       = 0u;
    size_t       max_load_   = 0u;
    Hash         hasher_{};
    KeyEqual     eq_{};
};

static_assert(alignof(Group15FlatMap<uint64_t, uint64_t>) <= 8u);

} // namespace algo_core

namespace eng::algo {
using ::algo_core::Group15DefaultHash;
using ::algo_core::Group15FlatMap;
} // namespace eng::algo
