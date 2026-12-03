#pragma once
#include <cstdint>
#include <bit>
#include <algorithm>

namespace sts2 {

// Exact bit-for-bit replica of MegaCrit.Sts2.Core.Random.MegaRandom + Rng
// (SplitMix64 seeding + Xoshiro256** generator)
struct Rng {
    uint64_t s0 = 0;
    uint64_t s1 = 0;
    uint64_t s2 = 0;
    uint64_t s3 = 0;
    int32_t counter = 0;

    static constexpr double kIncrDouble = 1.1102230246251565e-16; // 2^-53
    static constexpr float  kIncrFloat  = 5.9604645e-8f;          // 2^-24

    static inline uint64_t splitmix64(uint64_t& x) noexcept {
        uint64_t z = (x += 11400714819323198485ULL);
        z = (z ^ (z >> 30)) * 13787848793156543929ULL;
        z = (z ^ (z >> 27)) * 10723151780598845931ULL;
        return z ^ (z >> 31);
    }

    inline void seed(uint64_t seed_val) noexcept {
        counter = 0;
        uint64_t x = seed_val;
        s0 = splitmix64(x);
        s1 = splitmix64(x);
        s2 = splitmix64(x);
        s3 = splitmix64(x);
    }

    inline void load_state(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, int32_t cnt = 0) noexcept {
        s0 = a0; s1 = a1; s2 = a2; s3 = a3; counter = cnt;
    }

    inline uint64_t next_ulong_inner() noexcept {
        const uint64_t result = std::rotl(s1 * 5ULL, 7) * 9ULL;
        const uint64_t t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = std::rotl(s3, 45);
        return result;
    }

    inline uint64_t next_ulong() noexcept {
        counter++;
        return next_ulong_inner();
    }

    inline double next_double() noexcept {
        counter++;
        return static_cast<double>(next_ulong_inner() >> 11) * kIncrDouble;
    }

    // Exact replica of Rng.cs:178-197: (float)(_random.NextDouble() * (double)max)
    inline float next_float() noexcept {
        return static_cast<float>(next_double());
    }

    inline float next_float(float max_val) noexcept {
        return static_cast<float>(next_double() * static_cast<double>(max_val));
    }

    // Matches MegaRandom.Next(maxExclusive): (int)(NextDouble() * maxExclusive)
    inline int32_t next_int(int32_t max_exclusive) noexcept {
        counter++;
        double d = static_cast<double>(next_ulong_inner() >> 11) * kIncrDouble;
        return static_cast<int32_t>(d * static_cast<double>(max_exclusive));
    }

    inline int32_t next_int(int32_t min_inclusive, int32_t max_exclusive) noexcept {
        return next_int(max_exclusive - min_inclusive) + min_inclusive;
    }

    // Matches ListExtensions.UnstableShuffle(list, rng):
    // spawns a child Rng(rng.NextUnsignedLong()) and runs Fisher-Yates from end to 1.
    template <typename T>
    inline void unstable_shuffle(T* data, int32_t count) noexcept {
        Rng sub;
        sub.seed(next_ulong());
        int32_t n = count;
        while (n > 1) {
            n--;
            int32_t k = sub.next_int(n + 1);
            std::swap(data[n], data[k]);
        }
    }
};

static_assert(std::is_trivially_copyable_v<Rng>, "Rng must be trivially copyable POD");

} // namespace sts2
