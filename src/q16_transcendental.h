#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>

namespace eng::algo {

// ============================================================================
// Stateless counter-based Philox4x32-10 PRNG (order-independent 1T == NT).
// ============================================================================
namespace philox {

inline constexpr uint32_t kMul0  = 0xD2511F53u;
inline constexpr uint32_t kMul1  = 0xCD9E8D57u;
inline constexpr uint32_t kBump0 = 0x9E3779B9u;
inline constexpr uint32_t kBump1 = 0xBB67AE85u;

[[nodiscard]] constexpr uint32_t NextU32(
    uint64_t seed,
    uint32_t step,
    uint32_t domain_tag,
    uint32_t entity_id,
    uint32_t draw_index) noexcept {
    uint32_t c0 = step;
    uint32_t c1 = domain_tag;
    uint32_t c2 = entity_id;
    uint32_t c3 = draw_index;

    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);

    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(kMul0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kMul1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += kBump0;
        k1 += kBump1;
    }
    return c0 ^ c2;
}

[[nodiscard]] constexpr uint32_t NextBounded(
    uint64_t seed,
    uint32_t step,
    uint32_t domain_tag,
    uint32_t entity_id,
    uint32_t draw_index,
    uint32_t bound) noexcept {
    if (bound <= 1u) return 0u;
    const uint32_t r = NextU32(seed, step, domain_tag, entity_id, draw_index);
    return static_cast<uint32_t>((static_cast<uint64_t>(r) * static_cast<uint64_t>(bound)) >> 32);
}

}  // namespace philox

// ============================================================================
// 100% Integer, Zero-Float, Cross-CPU/Cross-Compiler Bit-Exact Q16.16 Math.
// Includes ln, log2, exp(-x), exp, pow, sin, cos, tanh, Gumbel, BandLogRatio.
// ============================================================================
namespace q16 {

inline constexpr int32_t kOne              = 65536;
inline constexpr int32_t kLn2              = 45426;
inline constexpr int32_t kInvLn2           = 94548;    // round(65536 / ln(2))
inline constexpr int32_t kSixteenLn2       = 726817;   // round(16 * ln(2) * 65536)
inline constexpr int32_t kThirtyThreeLn2   = 1499061;  // round(33 * ln(2) * 65536)
inline constexpr int64_t kLn2Q32           = 2977044471LL;  // round(ln(2) * 2^32)

// Exact 257-entry LUTs generated in 50-digit decimal arithmetic (zero static init / zero float).
inline constexpr std::array<int32_t, 257> kLn1PlusFracLut = {{
        0,   256,   510,   764,  1016,  1268,  1518,  1768,  2017,  2264,  2511,  2757,  3002,  3246,  3489,  3732,
     3973,  4214,  4453,  4692,  4930,  5167,  5403,  5638,  5873,  6106,  6339,  6571,  6802,  7033,  7262,  7491,
     7719,  7946,  8173,  8398,  8623,  8847,  9070,  9293,  9515,  9736,  9956, 10176, 10394, 10612, 10830, 11046,
    11262, 11478, 11692, 11906, 12119, 12332, 12543, 12754, 12965, 13174, 13383, 13592, 13800, 14007, 14213, 14419,
    14624, 14828, 15032, 15235, 15438, 15640, 15841, 16042, 16242, 16442, 16641, 16839, 17037, 17234, 17430, 17626,
    17821, 18016, 18210, 18404, 18597, 18790, 18981, 19173, 19364, 19554, 19743, 19933, 20121, 20309, 20497, 20684,
    20870, 21056, 21241, 21426, 21611, 21795, 21978, 22161, 22343, 22525, 22706, 22887, 23067, 23247, 23426, 23605,
    23783, 23961, 24139, 24315, 24492, 24668, 24843, 25018, 25193, 25367, 25540, 25714, 25886, 26059, 26230, 26402,
    26573, 26743, 26913, 27083, 27252, 27420, 27589, 27756, 27924, 28091, 28257, 28424, 28589, 28754, 28919, 29084,
    29248, 29412, 29575, 29738, 29900, 30062, 30224, 30385, 30546, 30706, 30866, 31026, 31185, 31344, 31502, 31661,
    31818, 31976, 32133, 32289, 32445, 32601, 32757, 32912, 33067, 33221, 33375, 33529, 33682, 33835, 33987, 34140,
    34292, 34443, 34594, 34745, 34896, 35046, 35196, 35345, 35494, 35643, 35791, 35939, 36087, 36235, 36382, 36529,
    36675, 36821, 36967, 37112, 37258, 37402, 37547, 37691, 37835, 37979, 38122, 38265, 38407, 38550, 38692, 38833,
    38975, 39116, 39257, 39397, 39537, 39677, 39817, 39956, 40095, 40234, 40372, 40510, 40648, 40786, 40923, 41060,
    41196, 41333, 41469, 41605, 41740, 41876, 42011, 42145, 42280, 42414, 42548, 42681, 42815, 42948, 43081, 43213,
    43345, 43477, 43609, 43741, 43872, 44003, 44133, 44264, 44394, 44524, 44654, 44783, 44912, 45041, 45170, 45298,
    45426
}};

inline constexpr std::array<int32_t, 257> kExpNegFracLn2Lut = {{
    65536, 65359, 65182, 65006, 64830, 64655, 64480, 64306, 64132, 63958, 63785, 63613, 63441, 63269, 63098, 62928,
    62757, 62588, 62419, 62250, 62081, 61914, 61746, 61579, 61413, 61247, 61081, 60916, 60751, 60587, 60423, 60260,
    60097, 59934, 59772, 59611, 59449, 59289, 59128, 58968, 58809, 58650, 58491, 58333, 58176, 58018, 57861, 57705,
    57549, 57393, 57238, 57083, 56929, 56775, 56622, 56468, 56316, 56163, 56012, 55860, 55709, 55558, 55408, 55258,
    55109, 54960, 54811, 54663, 54515, 54368, 54221, 54074, 53928, 53782, 53637, 53492, 53347, 53203, 53059, 52916,
    52773, 52630, 52488, 52346, 52204, 52063, 51922, 51782, 51642, 51502, 51363, 51224, 51085, 50947, 50810, 50672,
    50535, 50399, 50262, 50126, 49991, 49856, 49721, 49586, 49452, 49319, 49185, 49052, 48920, 48787, 48655, 48524,
    48393, 48262, 48131, 48001, 47871, 47742, 47613, 47484, 47356, 47228, 47100, 46973, 46846, 46719, 46593, 46467,
    46341, 46216, 46091, 45966, 45842, 45718, 45594, 45471, 45348, 45225, 45103, 44981, 44859, 44738, 44617, 44497,
    44376, 44256, 44137, 44017, 43898, 43780, 43661, 43543, 43425, 43308, 43191, 43074, 42958, 42841, 42726, 42610,
    42495, 42380, 42265, 42151, 42037, 41923, 41810, 41697, 41584, 41472, 41360, 41248, 41136, 41025, 40914, 40804,
    40693, 40583, 40473, 40364, 40255, 40146, 40037, 39929, 39821, 39714, 39606, 39499, 39392, 39286, 39180, 39074,
    38968, 38863, 38757, 38653, 38548, 38444, 38340, 38236, 38133, 38030, 37927, 37824, 37722, 37620, 37518, 37417,
    37316, 37215, 37114, 37014, 36914, 36814, 36715, 36615, 36516, 36417, 36319, 36221, 36123, 36025, 35928, 35831,
    35734, 35637, 35541, 35445, 35349, 35253, 35158, 35063, 34968, 34874, 34779, 34685, 34591, 34498, 34405, 34312,
    34219, 34126, 34034, 33942, 33850, 33759, 33667, 33576, 33486, 33395, 33305, 33215, 33125, 33035, 32946, 32857,
    32768
}};

inline constexpr std::array<int32_t, 257> kQuarterSinLut = {{
        0,   402,   804,  1206,  1608,  2010,  2412,  2814,  3216,  3617,  4019,  4420,  4821,  5222,  5623,  6023,
     6424,  6824,  7224,  7623,  8022,  8421,  8820,  9218,  9616, 10014, 10411, 10808, 11204, 11600, 11996, 12391,
    12785, 13180, 13573, 13966, 14359, 14751, 15143, 15534, 15924, 16314, 16703, 17091, 17479, 17867, 18253, 18639,
    19024, 19409, 19792, 20175, 20557, 20939, 21320, 21699, 22078, 22457, 22834, 23210, 23586, 23961, 24335, 24708,
    25080, 25451, 25821, 26190, 26558, 26925, 27291, 27656, 28020, 28383, 28745, 29106, 29466, 29824, 30182, 30538,
    30893, 31248, 31600, 31952, 32303, 32652, 33000, 33347, 33692, 34037, 34380, 34721, 35062, 35401, 35738, 36075,
    36410, 36744, 37076, 37407, 37736, 38064, 38391, 38716, 39040, 39362, 39683, 40002, 40320, 40636, 40951, 41264,
    41576, 41886, 42194, 42501, 42806, 43110, 43412, 43713, 44011, 44308, 44604, 44898, 45190, 45480, 45769, 46056,
    46341, 46624, 46906, 47186, 47464, 47741, 48015, 48288, 48559, 48828, 49095, 49361, 49624, 49886, 50146, 50404,
    50660, 50914, 51166, 51417, 51665, 51911, 52156, 52398, 52639, 52878, 53114, 53349, 53581, 53812, 54040, 54267,
    54491, 54714, 54934, 55152, 55368, 55582, 55794, 56004, 56212, 56418, 56621, 56823, 57022, 57219, 57414, 57607,
    57798, 57986, 58172, 58356, 58538, 58718, 58896, 59071, 59244, 59415, 59583, 59750, 59914, 60075, 60235, 60392,
    60547, 60700, 60851, 60999, 61145, 61288, 61429, 61568, 61705, 61839, 61971, 62101, 62228, 62353, 62476, 62596,
    62714, 62830, 62943, 63054, 63162, 63268, 63372, 63473, 63572, 63668, 63763, 63854, 63944, 64031, 64115, 64197,
    64277, 64354, 64429, 64501, 64571, 64639, 64704, 64766, 64827, 64884, 64940, 64993, 65043, 65091, 65137, 65180,
    65220, 65259, 65294, 65328, 65358, 65387, 65413, 65436, 65457, 65476, 65492, 65505, 65516, 65525, 65531, 65535,
    65536
}};

[[nodiscard]] constexpr int32_t Mul(int32_t a, int32_t b) noexcept {
    return static_cast<int32_t>((static_cast<int64_t>(a) * static_cast<int64_t>(b)) >> 16);
}

[[nodiscard]] constexpr int32_t Cube(int32_t x) noexcept {
    return Mul(Mul(x, x), x);
}

[[nodiscard]] constexpr int32_t LnU64(uint64_t x) noexcept {
    if (x <= 1ULL) return 0;
    const int e = 63 - static_cast<int>(std::countl_zero(x));
    const uint64_t frac16 = (e >= 16)
        ? ((x >> (e - 16)) & 0xFFFFULL)
        : ((x << (16 - e)) & 0xFFFFULL);
    const size_t idx = static_cast<size_t>(frac16 >> 8);
    const int32_t rem = static_cast<int32_t>(frac16 & 0xFFULL);
    const int32_t y0 = kLn1PlusFracLut[idx];
    const int32_t y1 = kLn1PlusFracLut[idx + 1u];
    const int32_t frac_ln = y0 + (((y1 - y0) * rem) >> 8);
    const int32_t e_ln2 = static_cast<int32_t>((static_cast<int64_t>(e) * kLn2Q32) >> 16);
    return e_ln2 + frac_ln;
}

[[nodiscard]] constexpr int32_t Ln(int32_t x_q16) noexcept {
    if (x_q16 <= 1) return -kSixteenLn2;
    return LnU64(static_cast<uint64_t>(x_q16)) - kSixteenLn2;
}

[[nodiscard]] constexpr int32_t Log2(int32_t x_q16) noexcept {
    if (x_q16 <= 1) return -1048576;
    return Mul(Ln(x_q16), kInvLn2);
}

[[nodiscard]] constexpr int32_t ExpNeg(int32_t d_q16) noexcept {
    if (d_q16 <= 0) return kOne;
    if (d_q16 >= 1048576) return 0;

    int32_t k = static_cast<int32_t>((static_cast<int64_t>(d_q16) * static_cast<int64_t>(kInvLn2)) >> 32);
    int32_t rho = d_q16 - static_cast<int32_t>((static_cast<int64_t>(k) * kLn2Q32) >> 16);
    if (rho < 0) {
        if (k > 0) {
            --k;
            rho += kLn2;
        } else {
            rho = 0;
        }
    } else if (rho >= kLn2) {
        ++k;
        rho -= kLn2;
    }
    if (k >= 17) return 0;

    int32_t scaled = static_cast<int32_t>((static_cast<int64_t>(rho) << 16) / kLn2);
    if (scaled < 0) scaled = 0;
    if (scaled > 65535) scaled = 65535;
    const size_t idx = static_cast<size_t>(scaled >> 8);
    const int32_t rem = scaled & 0xFF;
    const int32_t y0 = kExpNegFracLn2Lut[idx];
    const int32_t y1 = kExpNegFracLn2Lut[idx + 1u];
    const int32_t mant = y0 + (((y1 - y0) * rem) >> 8);
    return mant >> k;
}

[[nodiscard]] constexpr int32_t ExpClamped(
    int32_t x_q16,
    int32_t min_q16 = 6554,
    int32_t max_q16 = 524288) noexcept {
    if (x_q16 <= -1048576) return min_q16;
    if (x_q16 <= 0) {
        const int32_t val = ExpNeg(-x_q16);
        return (val < min_q16) ? min_q16 : val;
    }
    if (x_q16 >= 262144) return max_q16;
    int32_t k = static_cast<int32_t>((static_cast<int64_t>(x_q16) * static_cast<int64_t>(kInvLn2)) >> 32) + 1;
    int32_t r = static_cast<int32_t>((static_cast<int64_t>(k) * kLn2Q32) >> 16) - x_q16;
    if (r < 0) {
        ++k;
        r += kLn2;
    } else if (r >= kLn2) {
        --k;
        r -= kLn2;
    }
    const int64_t val_pos = static_cast<int64_t>(ExpNeg(r)) << k;
    if (val_pos > max_q16) return max_q16;
    if (val_pos < min_q16) return min_q16;
    return static_cast<int32_t>(val_pos);
}

[[nodiscard]] constexpr int32_t OneMinusExpNeg(int32_t x_q16) noexcept {
    if (x_q16 <= 0) return 0;
    return kOne - ExpNeg(x_q16);
}

[[nodiscard]] constexpr int32_t Pow(
    int32_t base_q16,
    int32_t exp_q16,
    int32_t min_q16 = 6554,
    int32_t max_q16 = 524288) noexcept {
    if (base_q16 <= 1) return min_q16;
    if (exp_q16 == 0) return kOne;
    return ExpClamped(Mul(exp_q16, Ln(base_q16)), min_q16, max_q16);
}

// Standard Gumbel(0, 1) sample in Q16.16 from uniform 32-bit integer r: -ln(-ln(u)).
[[nodiscard]] constexpr int32_t Gumbel(uint32_t r) noexcept {
    const uint64_t num = (static_cast<uint64_t>(r) << 1) | 1ULL;
    const uint64_t v = (1ULL << 33) - num;
    if (v < (1ULL << 17)) {
        const int32_t corr = static_cast<int32_t>(v >> 18);
        return kThirtyThreeLn2 - LnU64(v) - corr;
    }
    int32_t y_q16 = kThirtyThreeLn2 - LnU64(num);
    if (y_q16 < 1) y_q16 = 1;
    return kSixteenLn2 - LnU64(static_cast<uint64_t>(y_q16));
}

[[nodiscard]] constexpr int32_t BandLogRatio(
    int32_t q_hat_q16,
    int32_t q_min_q16,
    int32_t q_max_q16,
    int32_t eps_q16) noexcept {
    if (q_hat_q16 > q_max_q16) {
        const uint64_t a = static_cast<uint64_t>((std::max)(1, q_hat_q16 + eps_q16));
        const uint64_t b = static_cast<uint64_t>((std::max)(1, q_max_q16 + eps_q16));
        return LnU64(a) - LnU64(b);
    }
    if (q_hat_q16 < q_min_q16) {
        const uint64_t a = static_cast<uint64_t>((std::max)(1, q_hat_q16 + eps_q16));
        const uint64_t b = static_cast<uint64_t>((std::max)(1, q_min_q16 + eps_q16));
        return LnU64(a) - LnU64(b);
    }
    return 0;
}

// Sine over full circle [0..65535] -> [-65536..+65536]. Max error <= 0.00002.
[[nodiscard]] constexpr int32_t Sin(uint16_t phase_u16) noexcept {
    const uint32_t quad = static_cast<uint32_t>(phase_u16) >> 14;
    uint32_t within = static_cast<uint32_t>(phase_u16) & 0x3FFFu;
    if ((quad & 1u) != 0u) {
        within = 16384u - within;
    }
    const size_t idx = static_cast<size_t>(within >> 6);
    const int32_t rem = static_cast<int32_t>(within & 0x3Fu);
    int32_t y = kOne;
    if (idx < 256u) {
        const int32_t y0 = kQuarterSinLut[idx];
        const int32_t y1 = kQuarterSinLut[idx + 1u];
        y = y0 + (((y1 - y0) * rem) >> 6);
    }
    return (quad >= 2u) ? -y : y;
}

[[nodiscard]] constexpr int32_t Cos(uint16_t phase_u16) noexcept {
    return Sin(static_cast<uint16_t>(phase_u16 + 16384u));
}

// Hyperbolic tangent in Q16.16 via exact ExpNeg. Max error <= 0.00003.
[[nodiscard]] constexpr int32_t Tanh(int32_t x_q16) noexcept {
    if (x_q16 == 0) return 0;
    const bool neg = (x_q16 < 0);
    const int32_t ax = neg
        ? ((x_q16 == (std::numeric_limits<int32_t>::min)()) ? (std::numeric_limits<int32_t>::max)() : -x_q16)
        : x_q16;
    if (ax >= 524288) return neg ? -kOne : kOne;
    const int32_t e2x = ExpNeg(ax << 1);
    const int64_t num = static_cast<int64_t>(kOne - e2x) << 16;
    const int64_t den = static_cast<int64_t>(kOne + e2x);
    const int32_t val = static_cast<int32_t>(num / den);
    return neg ? -val : val;
}

}  // namespace q16
}  // namespace eng::algo
