#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace eng::algo {
namespace philox {
inline constexpr uint32_t kMul0  = 0xD2511F53u;
inline constexpr uint32_t kMul1  = 0xCD9E8D57u;
inline constexpr uint32_t kBump0 = 0x9E3779B9u;
inline constexpr uint32_t kBump1 = 0xBB67AE85u;

[[nodiscard]] constexpr std::array<uint32_t, 4> Next4x32(
    uint64_t seed,
    uint32_t step,
    uint32_t domain_tag,
    uint32_t entity_id,
    uint32_t draw_index) noexcept {
    uint32_t c0 = step;
    uint32_t c1 = domain_tag;
    uint32_t c2 = entity_id;
    uint32_t c3 = draw_index;

    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);

    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(kMul0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kMul1) * static_cast<uint64_t>(c2);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += kBump0;
        k1 += kBump1;
    }
    return {c0, c1, c2, c3};
}

[[nodiscard]] constexpr uint32_t NextU32(
    uint64_t seed,
    uint32_t step,
    uint32_t domain_tag,
    uint32_t entity_id,
    uint32_t draw_index) noexcept {
    const auto w = Next4x32(seed, step, domain_tag, entity_id, draw_index);
    return w[0] ^ w[2];
}

[[nodiscard]] constexpr uint32_t NextBounded(
    uint64_t seed,
    uint32_t step,
    uint32_t domain_tag,
    uint32_t entity_id,
    uint32_t draw_index,
    uint32_t bound) noexcept {
    if (bound <= 1u) return 0u;
    const uint32_t threshold = static_cast<uint32_t>(0u - bound) % bound;
    uint64_t cur_seed = seed;
    for (uint32_t attempt = 0u; attempt < 16u; ++attempt) {
        const auto w = Next4x32(cur_seed, step, domain_tag, entity_id, draw_index);
        for (uint32_t r : w) {
            const uint64_t m = static_cast<uint64_t>(r) * static_cast<uint64_t>(bound);
            if (static_cast<uint32_t>(m) >= threshold) {
                return static_cast<uint32_t>(m >> 32u);
            }
        }
        cur_seed += 0x9E3779B97F4A7C15ULL;
    }
    const auto w = Next4x32(cur_seed, step, domain_tag, entity_id, draw_index);
    return static_cast<uint32_t>((static_cast<uint64_t>(w[0]) * static_cast<uint64_t>(bound)) >> 32u);
}

}

namespace q16 {
inline constexpr int32_t kOne              = 65536;
inline constexpr int32_t kLn2              = 45426;
inline constexpr int32_t kInvLn2           = 94548;
inline constexpr int32_t kSixteenLn2       = 726817;
inline constexpr int32_t kThirtyThreeLn2   = 1499061;
inline constexpr int64_t kLn2Q32           = 2977044472LL;
inline constexpr int64_t kInvLn2Q30        = 1549082005LL;
inline constexpr uint64_t kInvLn2Q32       = 6196328019ULL;
inline constexpr int64_t kSixteenLn2Q30    = 11908177887LL;
inline constexpr int64_t kThirtyLn2Q30     = 22327833539LL;
inline constexpr int64_t kThirtyThreeLn2Q30 = 24560616893LL;
inline constexpr int64_t kExpCurvCoeffQ32  = 15743LL;
inline constexpr int64_t kSinCurvCoeffQ32  = 80852LL;

inline constexpr std::array<int32_t, 257> kLn1PlusFracQ30Lut = {{
             0,    4186133,    8356010,   12509755,   16647494,   20769348,   24875440,   28965890,
      33040817,   37100337,   41144567,   45173622,   49187615,   53186658,   57170862,   61140337,
      65095192,   69035533,   72961468,   76873100,   80770534,   84653872,   88523216,   92378666,
      96220323,  100048283,  103862646,  107663506,  111450959,  115225099,  118986020,  122733814,
     126468572,  130190384,  133899340,  137595529,  141279038,  144949954,  148608363,  152254349,
     155887996,  159509388,  163118608,  166715736,  170300854,  173874042,  177435378,  180984941,
     184522808,  188049057,  191563764,  195067003,  198558849,  202039377,  205508659,  208966767,
     212413774,  215849751,  219274768,  222688894,  226092199,  229484751,  232866618,  236237867,
     239598564,  242948775,  246288566,  249618000,  252937143,  256246057,  259544806,  262833451,
     266112055,  269380678,  272639381,  275888224,  279127266,  282356568,  285576186,  288786179,
     291986604,  295177518,  298358977,  301531038,  304693756,  307847185,  310991380,  314126395,
     317252283,  320369097,  323476891,  326575715,  329665621,  332746662,  335818887,  338882346,
     341937090,  344983168,  348020629,  351049522,  354069895,  357081796,  360085271,  363080369,
     366067135,  369045617,  372015859,  374977907,  377931807,  380877602,  383815338,  386745058,
     389666807,  392580626,  395486560,  398384650,  401274940,  404157470,  407032282,  409899418,
     412758919,  415610824,  418455175,  421292011,  424121372,  426943297,  429757825,  432564995,
     435364845,  438157413,  440942737,  443720854,  446491803,  449255618,  452012338,  454761999,
     457504636,  460240285,  462968983,  465690763,  468405662,  471113713,  473814952,  476509412,
     479197128,  481878132,  484552460,  487220142,  489881214,  492535707,  495183654,  497825086,
     500460037,  503088537,  505710618,  508326312,  510935650,  513538662,  516135378,  518725830,
     521310048,  523888061,  526459898,  529025591,  531585167,  534138657,  536686088,  539227490,
     541762891,  544292320,  546815803,  549333370,  551845048,  554350865,  556850847,  559345022,
     561833416,  564316057,  566792972,  569264185,  571729724,  574189615,  576643883,  579092554,
     581535654,  583973207,  586405240,  588831776,  591252841,  593668459,  596078655,  598483453,
     600882877,  603276951,  605665699,  608049145,  610427311,  612800223,  615167901,  617530370,
     619887653,  622239772,  624586750,  626928608,  629265371,  631597058,  633923694,  636245299,
     638561895,  640873503,  643180146,  645481844,  647778619,  650070492,  652357483,  654639613,
     656916903,  659189373,  661457044,  663719936,  665978069,  668231463,  670480138,  672724113,
     674963409,  677198044,  679428038,  681653410,  683874180,  686090366,  688301988,  690509063,
     692711611,  694909651,  697103200,  699292276,  701476899,  703657087,  705832856,  708004225,
     710171213,  712333835,  714492111,  716646057,  718795691,  720941030,  723082092,  725218892,
     727351448,  729479778,  731603897,  733723822,  735839570,  737951158,  740058601,  742161915,
     744261118
}};

inline constexpr std::array<int32_t, 257> kExpNegFracLn2Q30Lut = {{
    1073741824, 1070838486, 1067942999, 1065055341, 1062175491, 1059303428, 1056439131, 1053582579,
    1050733751, 1047892626, 1045059183, 1042233401, 1039415261, 1036604740, 1033801819, 1031006477,
    1028218693, 1025438448, 1022665720, 1019900489, 1017142735, 1014392438, 1011649578, 1008914134,
    1006186087, 1003465416, 1000752102,  998046124,  995347464,  992656100,  989972014,  987295185,
     984625594,  981963222,  979308048,  976660054,  974019220,  971385527,  968758955,  966139485,
     963527098,  960921775,  958323496,  955732243,  953147997,  950570738,  948000448,  945437108,
     942880699,  940331203,  937788600,  935252872,  932724001,  930201967,  927686753,  925178340,
     922676710,  920181844,  917693724,  915212331,  912737649,  910269657,  907808339,  905353676,
     902905651,  900464244,  898029440,  895601218,  893179563,  890764456,  888355878,  885953814,
     883558244,  881169153,  878786521,  876410331,  874040567,  871677210,  869320244,  866969651,
     864625413,  862287515,  859955938,  857630665,  855311680,  852998965,  850692504,  848392279,
     846098274,  843810471,  841528855,  839253408,  836984114,  834720956,  832463917,  830212982,
     827968132,  825729353,  823496627,  821269938,  819049271,  816834607,  814625932,  812423229,
     810226483,  808035676,  805850792,  803671817,  801498734,  799331526,  797170178,  795014675,
     792865000,  790721137,  788583072,  786450787,  784324269,  782203500,  780088465,  777979150,
     775875538,  773777614,  771685363,  769598769,  767517817,  765442492,  763372778,  761308661,
     759250125,  757197155,  755149737,  753107854,  751071493,  749040637,  747015274,  744995386,
     742980960,  740971982,  738968435,  736970306,  734977579,  732990241,  731008277,  729031671,
     727060411,  725094480,  723133865,  721178552,  719228525,  717283772,  715344277,  713410026,
     711481005,  709557200,  707638598,  705725183,  703816941,  701913860,  700015924,  698123120,
     696235434,  694352853,  692475362,  690602947,  688735596,  686873293,  685016026,  683163781,
     681316545,  679474303,  677637043,  675804750,  673977412,  672155015,  670337545,  668524990,
     666717336,  664914570,  663116678,  661323648,  659535466,  657752119,  655973594,  654199878,
     652430958,  650666822,  648907455,  647152846,  645402981,  643657847,  641917433,  640181724,
     638450708,  636724373,  635002706,  633285695,  631573326,  629865587,  628162466,  626463950,
     624770026,  623080683,  621395908,  619715688,  618040012,  616368866,  614702239,  613040119,
     611382493,  609729349,  608080675,  606436459,  604796689,  603161352,  601530438,  599903933,
     598281827,  596664106,  595050760,  593441776,  591837143,  590236848,  588640881,  587049229,
     585461881,  583878825,  582300049,  580725543,  579155293,  577589290,  576027521,  574469975,
     572916640,  571367506,  569822560,  568281792,  566745190,  565212742,  563684439,  562160268,
     560640218,  559124278,  557612438,  556104685,  554601009,  553101399,  551605844,  550114332,
     548626854,  547143398,  545663953,  544188508,  542717053,  541249576,  539786068,  538326517,
     536870912
}};

inline constexpr std::array<int32_t, 257> kQuarterSinQ30Lut = {{
             0,    6588356,   13176464,   19764076,   26350943,   32936819,   39521455,   46104602,
      52686014,   59265442,   65842639,   72417357,   78989349,   85558366,   92124163,   98686491,
     105245103,  111799753,  118350194,  124896179,  131437462,  137973796,  144504935,  151030634,
     157550647,  164064728,  170572633,  177074115,  183568930,  190056834,  196537583,  203010932,
     209476638,  215934457,  222384147,  228825464,  235258165,  241682010,  248096755,  254502159,
     260897982,  267283981,  273659918,  280025552,  286380643,  292724951,  299058239,  305380268,
     311690799,  317989595,  324276419,  330551034,  336813204,  343062693,  349299266,  355522689,
     361732726,  367929144,  374111709,  380280190,  386434353,  392573967,  398698801,  404808624,
     410903207,  416982319,  423045732,  429093217,  435124548,  441139496,  447137835,  453119340,
     459083786,  465030947,  470960600,  476872522,  482766489,  488642281,  494499676,  500338453,
     506158392,  511959275,  517740883,  523502998,  529245404,  534967884,  540670223,  546352205,
     552013618,  557654248,  563273883,  568872310,  574449320,  580004702,  585538248,  591049748,
     596538995,  602005783,  607449906,  612871159,  618269338,  623644239,  628995660,  634323400,
     639627258,  644907034,  650162530,  655393548,  660599890,  665781362,  670937767,  676068911,
     681174602,  686254647,  691308855,  696337036,  701339000,  706314559,  711263525,  716185713,
     721080937,  725949013,  730789757,  735602987,  740388522,  745146182,  749875788,  754577161,
     759250125,  763894504,  768510122,  773096806,  777654384,  782182683,  786681534,  791150767,
     795590213,  799999706,  804379079,  808728167,  813046808,  817334838,  821592095,  825818421,
     830013654,  834177638,  838310216,  842411232,  846480531,  850517961,  854523370,  858496606,
     862437520,  866345964,  870221790,  874064853,  877875009,  881652112,  885396022,  889106597,
     892783698,  896427186,  900036924,  903612776,  907154608,  910662286,  914135678,  917574653,
     920979082,  924348837,  927683790,  930983817,  934248793,  937478595,  940673101,  943832191,
     946955747,  950043650,  953095785,  956112036,  959092290,  962036435,  964944360,  967815955,
     970651112,  973449725,  976211688,  978936898,  981625251,  984276646,  986890984,  989468165,
     992008094,  994510675,  996975812,  999403415, 1001793390, 1004145648, 1006460100, 1008736660,
    1010975242, 1013175761, 1015338134, 1017462281, 1019548121, 1021595575, 1023604567, 1025575020,
    1027506862, 1029400018, 1031254418, 1033069992, 1034846671, 1036584389, 1038283080, 1039942680,
    1041563127, 1043144360, 1044686319, 1046188946, 1047652185, 1049075980, 1050460278, 1051805027,
    1053110176, 1054375676, 1055601479, 1056787540, 1057933813, 1059040255, 1060106826, 1061133483,
    1062120190, 1063066909, 1063973603, 1064840240, 1065666786, 1066453210, 1067199483, 1067905576,
    1068571464, 1069197120, 1069782521, 1070327646, 1070832474, 1071296985, 1071721163, 1072104991,
    1072448455, 1072751542, 1073014240, 1073236540, 1073418433, 1073559913, 1073660973, 1073721611,
    1073741824
}};

namespace detail {
[[nodiscard]] constexpr int32_t RoundQ30ToQ16(int64_t val_q30) noexcept {
    if (val_q30 >= 0) {
        return static_cast<int32_t>((val_q30 + 8192LL) >> 14);
    }
    return -static_cast<int32_t>(((-val_q30) + 8192LL) >> 14);
}

[[nodiscard]] constexpr int64_t Ln1PlusFracQ30(uint64_t x, int32_t e) noexcept {
    const uint32_t frac24 = (e >= 24)
        ? static_cast<uint32_t>((x >> static_cast<unsigned>(e - 24)) & 0xFFFFFFULL)
        : static_cast<uint32_t>((x << static_cast<unsigned>(24 - e)) & 0xFFFFFFULL);
    const size_t idx = static_cast<size_t>(frac24 >> 16u);
    const int64_t rem = static_cast<int64_t>(frac24 & 0xFFFFu);
    const int64_t y0 = kLn1PlusFracQ30Lut[idx];
    const int64_t dy = static_cast<int64_t>(kLn1PlusFracQ30Lut[idx + 1u]) - y0;
    const int64_t lin = y0 + ((dy * rem + 32768LL) >> 16);
    const int64_t curv = (((dy * dy) >> 31) * ((rem * (65536LL - rem)) >> 16)) >> 16;
    return lin + curv;
}

[[nodiscard]] constexpr int64_t ExpNegFracLn2Q30(uint32_t frac24) noexcept {
    const size_t idx = static_cast<size_t>(frac24 >> 16u);
    const int64_t rem = static_cast<int64_t>(frac24 & 0xFFFFu);
    const int64_t y0 = kExpNegFracLn2Q30Lut[idx];
    const int64_t y1 = kExpNegFracLn2Q30Lut[idx + 1u];
    const int64_t diff = y0 - y1;
    const int64_t lin = y0 - ((diff * rem + 32768LL) >> 16);
    const int64_t y_mid = (y0 + y1) >> 1;
    const int64_t curv = (((y_mid * kExpCurvCoeffQ32) >> 32) * ((rem * (65536LL - rem)) >> 16)) >> 16;
    return lin - curv;
}

}

[[nodiscard]] constexpr int32_t Mul(int32_t a_q16, int32_t b_q16) noexcept {
    return static_cast<int32_t>((static_cast<int64_t>(a_q16) * static_cast<int64_t>(b_q16)) >> 16);
}

[[nodiscard]] constexpr int32_t MulTowardZero(int32_t a_q16, int32_t b_q16) noexcept {
    const int64_t p = static_cast<int64_t>(a_q16) * static_cast<int64_t>(b_q16);
    return static_cast<int32_t>((p + ((p >> 63) & 65535LL)) >> 16);
}

[[nodiscard]] constexpr int32_t Cube(int32_t x_q16) noexcept {
    return Mul(Mul(x_q16, x_q16), x_q16);
}

[[nodiscard]] constexpr int64_t LnU64Q30(uint64_t x) noexcept {
    if (x <= 1ULL) return 0LL;
    const int32_t e = 63 - static_cast<int32_t>(std::countl_zero(x));
    const int64_t e_ln2_q30 = (static_cast<int64_t>(e) * kLn2Q32 + 2LL) >> 2;
    return e_ln2_q30 + detail::Ln1PlusFracQ30(x, e);
}

[[nodiscard]] constexpr int32_t LnU64(uint64_t x) noexcept {
    if (x <= 1ULL) return 0;
    return static_cast<int32_t>((LnU64Q30(x) + 8192LL) >> 14);
}

[[nodiscard]] constexpr int32_t Ln(int32_t x_q16) noexcept {
    if (x_q16 <= 1) return -kSixteenLn2;
    return detail::RoundQ30ToQ16(LnU64Q30(static_cast<uint64_t>(x_q16)) - kSixteenLn2Q30);
}

[[nodiscard]] constexpr int32_t Log2U64(uint64_t x) noexcept {
    if (x <= 1ULL) return 0;
    const int32_t e = 63 - static_cast<int32_t>(std::countl_zero(x));
    const int64_t frac_q30 = detail::Ln1PlusFracQ30(x, e);
    const int32_t frac_log2_q16 = static_cast<int32_t>(((frac_q30 * kInvLn2Q30) + (1LL << 43)) >> 44);
    return (e << 16) + frac_log2_q16;
}

[[nodiscard]] constexpr int32_t Log2(int32_t x_q16) noexcept {
    if (x_q16 <= 1) return -1048576;
    const uint64_t ux = static_cast<uint64_t>(x_q16);
    const int32_t e = 63 - static_cast<int32_t>(std::countl_zero(ux));
    const int64_t frac_q30 = detail::Ln1PlusFracQ30(ux, e);
    const int32_t frac_log2_q16 = static_cast<int32_t>(((frac_q30 * kInvLn2Q30) + (1LL << 43)) >> 44);
    return ((e - 16) << 16) + frac_log2_q16;
}

[[nodiscard]] constexpr int64_t ExpNegQ30(int32_t d_q16) noexcept {
    if (d_q16 <= 0) return 1LL << 30;
    if (d_q16 >= 1409024) return 0LL;
    const uint64_t t = static_cast<uint64_t>(d_q16) * kInvLn2Q32;
    const uint32_t k = static_cast<uint32_t>(t >> 48u);
    if (k >= 31u) return 0LL;
    const uint32_t frac24 = static_cast<uint32_t>((t >> 24u) & 0xFFFFFFULL);
    const int64_t mant_q30 = detail::ExpNegFracLn2Q30(frac24);
    if (k == 0u) return mant_q30;
    return (mant_q30 + (1LL << (k - 1u))) >> k;
}

[[nodiscard]] constexpr int32_t ExpNeg(int32_t d_q16) noexcept {
    if (d_q16 <= 0) return kOne;
    if (d_q16 >= 1114112) return 0;
    return static_cast<int32_t>((ExpNegQ30(d_q16) + 8192LL) >> 14);
}

[[nodiscard]] constexpr int32_t ExpClamped(
    int32_t x_q16,
    int32_t min_q16 = 6554,
    int32_t max_q16 = 524288) noexcept {
    if (min_q16 > max_q16) min_q16 = max_q16;
    if (x_q16 <= -1114112) return min_q16;
    if (x_q16 <= 0) {
        return std::clamp(ExpNeg(-x_q16), min_q16, max_q16);
    }
    if (x_q16 >= kSixteenLn2) return max_q16;

    const uint64_t t = static_cast<uint64_t>(x_q16) * kInvLn2Q32;
    uint32_t k = static_cast<uint32_t>(t >> 48u) + 1u;
    const uint32_t f_pos = static_cast<uint32_t>((t >> 24u) & 0xFFFFFFULL);
    uint32_t frac24_neg = 0u;
    if (f_pos == 0u) {
        --k;
    } else {
        frac24_neg = (1u << 24u) - f_pos;
    }
    const int64_t mant_q30 = detail::ExpNegFracLn2Q30(frac24_neg);
    int64_t val_pos = 0;
    if (k < 14u) {
        const uint32_t rshift = 14u - k;
        val_pos = (mant_q30 + (1LL << (rshift - 1u))) >> rshift;
    } else if (k <= 30u) {
        val_pos = mant_q30 << (k - 14u);
    } else {
        return max_q16;
    }
    if (val_pos > static_cast<int64_t>(max_q16)) return max_q16;
    if (val_pos < static_cast<int64_t>(min_q16)) return min_q16;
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
    if (min_q16 > max_q16) min_q16 = max_q16;
    if (base_q16 <= 1) return min_q16;
    if (exp_q16 == 0) return std::clamp(kOne, min_q16, max_q16);
    const int64_t ln_b_q30 = LnU64Q30(static_cast<uint64_t>(base_q16)) - kSixteenLn2Q30;
    const int64_t sign_e = (exp_q16 < 0) ? -1LL : 1LL;
    const int64_t abs_e = (exp_q16 == (std::numeric_limits<int32_t>::min)())
        ? (static_cast<int64_t>((std::numeric_limits<int32_t>::max)()) + 1LL)
        : (exp_q16 < 0 ? -static_cast<int64_t>(exp_q16) : static_cast<int64_t>(exp_q16));
    const int64_t sign_l = (ln_b_q30 < 0) ? -1LL : 1LL;
    const int64_t abs_l = (ln_b_q30 < 0) ? -ln_b_q30 : ln_b_q30;
    const int64_t prod_sign = sign_e * sign_l;
    // abs_l <= 16*ln(2)*2^30 < 1.2e10 (< 2^34), shift abs_l down by 8 (< 2^26) so abs_e * (abs_l>>8) < 2^57.
    const int64_t mag_q16 = (abs_e * ((abs_l + 128LL) >> 8) + (1LL << 21)) >> 22;
    const int64_t arg_q16 = (prod_sign < 0) ? -mag_q16 : mag_q16;
    const int32_t clamped_arg = static_cast<int32_t>(std::clamp(arg_q16, -2097152LL, 2097152LL));
    return ExpClamped(clamped_arg, min_q16, max_q16);
}

[[nodiscard]] constexpr int32_t Gumbel(uint32_t r) noexcept {
    const uint64_t num = (static_cast<uint64_t>(r) << 1u) | 1ULL;
    const uint64_t v = (1ULL << 33u) - num;
    if (v < (1ULL << 26u)) {
        const uint64_t v_hi = v >> 8u;
        const uint64_t quad_q30 = ((v_hi * v_hi * 5ULL) + (12ULL << 20u)) / (24ULL << 20u);
        const int64_t g_q30 = kThirtyThreeLn2Q30 - LnU64Q30(v) - static_cast<int64_t>(v >> 4u) - static_cast<int64_t>(quad_q30);
        return detail::RoundQ30ToQ16(g_q30);
    }
    int64_t y_q30 = kThirtyThreeLn2Q30 - LnU64Q30(num);
    if (y_q30 < 1LL) y_q30 = 1LL;
    const int64_t g_q30 = kThirtyLn2Q30 - LnU64Q30(static_cast<uint64_t>(y_q30));
    return detail::RoundQ30ToQ16(g_q30);
}

[[nodiscard]] constexpr int32_t BandLogRatio(
    int32_t q_hat_q16,
    int32_t q_min_q16,
    int32_t q_max_q16,
    int32_t eps_q16) noexcept {
    if (q_hat_q16 > q_max_q16) {
        const uint64_t a = static_cast<uint64_t>((std::max)(1LL, static_cast<int64_t>(q_hat_q16) + static_cast<int64_t>(eps_q16)));
        const uint64_t b = static_cast<uint64_t>((std::max)(1LL, static_cast<int64_t>(q_max_q16) + static_cast<int64_t>(eps_q16)));
        return detail::RoundQ30ToQ16(LnU64Q30(a) - LnU64Q30(b));
    }
    if (q_hat_q16 < q_min_q16) {
        const uint64_t a = static_cast<uint64_t>((std::max)(1LL, static_cast<int64_t>(q_hat_q16) + static_cast<int64_t>(eps_q16)));
        const uint64_t b = static_cast<uint64_t>((std::max)(1LL, static_cast<int64_t>(q_min_q16) + static_cast<int64_t>(eps_q16)));
        return detail::RoundQ30ToQ16(LnU64Q30(a) - LnU64Q30(b));
    }
    return 0;
}

[[nodiscard]] constexpr int32_t Sin(uint16_t phase_u16) noexcept {
    const uint32_t quad = static_cast<uint32_t>(phase_u16) >> 14u;
    uint32_t within = static_cast<uint32_t>(phase_u16) & 0x3FFFu;
    if ((quad & 1u) != 0u) {
        within = 16384u - within;
    }
    const size_t idx = static_cast<size_t>(within >> 6u);
    const int64_t rem = static_cast<int64_t>(within & 0x3Fu);
    int32_t y = kOne;
    if (idx < 256u) {
        const int64_t y0 = kQuarterSinQ30Lut[idx];
        const int64_t y1 = kQuarterSinQ30Lut[idx + 1u];
        const int64_t lin = y0 + (((y1 - y0) * rem + 32LL) >> 6);
        const int64_t u_q16 = rem << 10;
        const int64_t y_mid = (y0 + y1) >> 1;
        const int64_t curv = (((y_mid * kSinCurvCoeffQ32) >> 32) * ((u_q16 * (65536LL - u_q16)) >> 16)) >> 16;
        y = static_cast<int32_t>((lin + curv + 8192LL) >> 14);
        if (y > kOne) y = kOne;
    }
    return (quad >= 2u) ? -y : y;
}

[[nodiscard]] constexpr int32_t Cos(uint16_t phase_u16) noexcept {
    return Sin(static_cast<uint16_t>(phase_u16 + 16384u));
}

[[nodiscard]] constexpr int32_t Tanh(int32_t x_q16) noexcept {
    if (x_q16 == 0) return 0;
    const bool neg = (x_q16 < 0);
    const int32_t ax = neg
        ? ((x_q16 == (std::numeric_limits<int32_t>::min)()) ? (std::numeric_limits<int32_t>::max)() : -x_q16)
        : x_q16;
    if (ax >= 524288) return neg ? -kOne : kOne;
    const int64_t e2x_q30 = ExpNegQ30(ax << 1);
    const int64_t one_q30 = 1LL << 30;
    const int64_t num = (one_q30 - e2x_q30) << 16;
    const int64_t den = one_q30 + e2x_q30;
    const int32_t val = static_cast<int32_t>((num + (den >> 1)) / den);
    return neg ? -val : val;
}

}
}
