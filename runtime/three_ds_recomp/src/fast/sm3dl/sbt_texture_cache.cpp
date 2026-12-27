#include "sm3dl/renderer/sbt_texture_cache.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace Sm3dl::Renderer {

namespace {

inline constexpr uint64_t kFnvOffsetBasis = 0xCBF29CE484222325ULL;
inline constexpr uint64_t kFnvPrime = 0x100000001B3ULL;

constexpr void StoreLe16(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFU);
    dst[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
}

constexpr void StoreLe32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFU);
    dst[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
    dst[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
}

constexpr void StoreLe64(uint8_t* dst, uint64_t v) noexcept {
    for (uint32_t i = 0U; i < 8U; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8U)) & 0xFFU);
    }
}

[[nodiscard]] constexpr uint16_t LoadLe16(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8U);
}

[[nodiscard]] constexpr uint32_t LoadLe32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8U) |
           (static_cast<uint32_t>(src[2]) << 16U) | (static_cast<uint32_t>(src[3]) << 24U);
}

[[nodiscard]] constexpr uint64_t LoadLe64(const uint8_t* src) noexcept {
    uint64_t out = 0U;
    for (uint32_t i = 0U; i < 8U; ++i) {
        out |= static_cast<uint64_t>(src[i]) << (i * 8U);
    }
    return out;
}

[[nodiscard]] inline uint16_t PackRgb565(uint8_t r, uint8_t g, uint8_t b) noexcept {
    const uint32_t r5 = (static_cast<uint32_t>(r) * 31U + 127U) / 255U;
    const uint32_t g6 = (static_cast<uint32_t>(g) * 63U + 127U) / 255U;
    const uint32_t b5 = (static_cast<uint32_t>(b) * 31U + 127U) / 255U;
    return static_cast<uint16_t>((r5 << 11U) | (g6 << 5U) | b5);
}

inline void ExpandRgb565(uint16_t c, uint8_t& r, uint8_t& g, uint8_t& b) noexcept {
    const uint32_t r5 = (c >> 11U) & 0x1FU;
    const uint32_t g6 = (c >> 5U) & 0x3FU;
    const uint32_t b5 = c & 0x1FU;
    r = static_cast<uint8_t>((r5 << 3U) | (r5 >> 2U));
    g = static_cast<uint8_t>((g6 << 2U) | (g6 >> 4U));
    b = static_cast<uint8_t>((b5 << 3U) | (b5 >> 2U));
}

inline void BuildBc1Palette4(uint16_t c0, uint16_t c1, uint8_t palR[4], uint8_t palG[4],
                             uint8_t palB[4]) noexcept {
    ExpandRgb565(c0, palR[0], palG[0], palB[0]);
    ExpandRgb565(c1, palR[1], palG[1], palB[1]);
    palR[2] = static_cast<uint8_t>((static_cast<uint32_t>(palR[0]) * 2U + palR[1]) / 3U);
    palG[2] = static_cast<uint8_t>((static_cast<uint32_t>(palG[0]) * 2U + palG[1]) / 3U);
    palB[2] = static_cast<uint8_t>((static_cast<uint32_t>(palB[0]) * 2U + palB[1]) / 3U);
    palR[3] = static_cast<uint8_t>((static_cast<uint32_t>(palR[0]) + static_cast<uint32_t>(palR[1]) * 2U) / 3U);
    palG[3] = static_cast<uint8_t>((static_cast<uint32_t>(palG[0]) + static_cast<uint32_t>(palG[1]) * 2U) / 3U);
    palB[3] = static_cast<uint8_t>((static_cast<uint32_t>(palB[0]) + static_cast<uint32_t>(palB[1]) * 2U) / 3U);
}

[[nodiscard]] inline uint8_t SolveLeastSquaresChannel(int64_t num, int64_t det) noexcept {
    if (num <= 0) {
        return 0U;
    }
    const int64_t value = (num * 6 + det) / (det * 2);
    if (value >= 255) {
        return 255U;
    }
    return static_cast<uint8_t>(value);
}

inline void FetchBlock4x4(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                          uint8_t dstRgba[64]) noexcept {
    const size_t rowStride = static_cast<size_t>(width) * 4U;
    if (x0 + 4U <= width && y0 + 4U <= height) {
        const uint8_t* rowPtr = rgba8 + static_cast<size_t>(y0) * rowStride + static_cast<size_t>(x0) * 4U;
        std::memcpy(dstRgba + 0U, rowPtr, 16U);
        std::memcpy(dstRgba + 16U, rowPtr + rowStride, 16U);
        std::memcpy(dstRgba + 32U, rowPtr + rowStride * 2U, 16U);
        std::memcpy(dstRgba + 48U, rowPtr + rowStride * 3U, 16U);
        return;
    }
    const uint32_t maxX = width - 1U;
    const uint32_t maxY = height - 1U;
    for (uint32_t by = 0U; by < 4U; ++by) {
        const uint32_t sy = std::min<uint32_t>(y0 + by, maxY);
        const uint8_t* rowPtr = rgba8 + static_cast<size_t>(sy) * rowStride;
        for (uint32_t bx = 0U; bx < 4U; ++bx) {
            const uint32_t sx = std::min<uint32_t>(x0 + bx, maxX);
            const size_t dstOff = (static_cast<size_t>(by) * 4U + bx) * 4U;
            std::memcpy(dstRgba + dstOff, rowPtr + static_cast<size_t>(sx) * 4U, 4U);
        }
    }
}

[[nodiscard]] inline uint32_t ScoreBc1PaletteScalar(const uint8_t r[16], const uint8_t g[16], const uint8_t b[16],
                                                    const uint8_t active[16], uint16_t c0, uint16_t c1,
                                                    uint8_t outIdx[16], uint32_t& outPacked) noexcept {
    if (c0 == c1) {
        uint8_t pr = 0U, pg = 0U, pb = 0U;
        ExpandRgb565(c0, pr, pg, pb);
        uint32_t totalErr = 0U;
        for (uint32_t i = 0U; i < 16U; ++i) {
            outIdx[i] = 0U;
            if (active[i] != 0U) {
                const int32_t dr = static_cast<int32_t>(r[i]) - static_cast<int32_t>(pr);
                const int32_t dg = static_cast<int32_t>(g[i]) - static_cast<int32_t>(pg);
                const int32_t db = static_cast<int32_t>(b[i]) - static_cast<int32_t>(pb);
                totalErr += static_cast<uint32_t>(2 * dr * dr + 4 * dg * dg + db * db);
            }
        }
        outPacked = 0U;
        return totalErr;
    }
    uint8_t palR[4], palG[4], palB[4];
    BuildBc1Palette4(c0, c1, palR, palG, palB);
    uint32_t totalErr = 0U;
    uint32_t packed = 0U;
    for (uint32_t i = 0U; i < 16U; ++i) {
        uint32_t bestErr = 0xFFFFFFFFU;
        uint32_t bestK = 0U;
        const int32_t ri = static_cast<int32_t>(r[i]);
        const int32_t gi = static_cast<int32_t>(g[i]);
        const int32_t bi = static_cast<int32_t>(b[i]);
        for (uint32_t k = 0U; k < 4U; ++k) {
            const int32_t dr = ri - static_cast<int32_t>(palR[k]);
            const int32_t dg = gi - static_cast<int32_t>(palG[k]);
            const int32_t db = bi - static_cast<int32_t>(palB[k]);
            const uint32_t err = static_cast<uint32_t>(2 * dr * dr + 4 * dg * dg + db * db);
            if (err < bestErr) {
                bestErr = err;
                bestK = k;
            }
        }
        outIdx[i] = static_cast<uint8_t>(bestK);
        packed |= (bestK << (i * 2U));
        if (active[i] != 0U) {
            totalErr += bestErr;
        }
    }
    outPacked = packed;
    return totalErr;
}

inline bool RefineBc1EndpointsLeastSquares(const uint8_t r[16], const uint8_t g[16], const uint8_t b[16],
                                           const uint8_t active[16], const uint8_t idx[16], uint16_t& outC0,
                                           uint16_t& outC1) noexcept {
    static constexpr int64_t kWeightA[4] = {3, 0, 2, 1};
    static constexpr int64_t kWeightB[4] = {0, 3, 1, 2};
    int64_t aa = 0;
    int64_t bb = 0;
    int64_t ab = 0;
    int64_t xr = 0, xg = 0, xb = 0;
    int64_t yr = 0, yg = 0, yb = 0;
    for (uint32_t i = 0U; i < 16U; ++i) {
        if (active[i] == 0U) {
            continue;
        }
        const int64_t wa = kWeightA[idx[i]];
        const int64_t wb = kWeightB[idx[i]];
        aa += wa * wa;
        bb += wb * wb;
        ab += wa * wb;
        const int64_t ri = static_cast<int64_t>(r[i]);
        const int64_t gi = static_cast<int64_t>(g[i]);
        const int64_t bi = static_cast<int64_t>(b[i]);
        xr += wa * ri;
        xg += wa * gi;
        xb += wa * bi;
        yr += wb * ri;
        yg += wb * gi;
        yb += wb * bi;
    }
    const int64_t det = aa * bb - ab * ab;
    if (det <= 0) {
        return false;
    }
    const uint8_t aR = SolveLeastSquaresChannel(bb * xr - ab * yr, det);
    const uint8_t aG = SolveLeastSquaresChannel(bb * xg - ab * yg, det);
    const uint8_t aB = SolveLeastSquaresChannel(bb * xb - ab * yb, det);
    const uint8_t bR = SolveLeastSquaresChannel(aa * yr - ab * xr, det);
    const uint8_t bG = SolveLeastSquaresChannel(aa * yg - ab * xg, det);
    const uint8_t bB = SolveLeastSquaresChannel(aa * yb - ab * xb, det);
    uint16_t nc0 = PackRgb565(aR, aG, aB);
    uint16_t nc1 = PackRgb565(bR, bG, bB);
    if (nc0 < nc1) {
        std::swap(nc0, nc1);
    }
    outC0 = nc0;
    outC1 = nc1;
    return true;
}

inline void EncodeBc3AlphaBlockScalar(const uint8_t a[16], uint8_t out8[8]) noexcept {
    uint8_t minA = 255U;
    uint8_t maxA = 0U;
    uint8_t minInt = 255U;
    uint8_t maxInt = 0U;
    bool hasExtreme = false;
    bool hasInterior = false;
    for (uint32_t i = 0U; i < 16U; ++i) {
        const uint8_t v = a[i];
        if (v < minA) minA = v;
        if (v > maxA) maxA = v;
        if (v == 0U || v == 255U) {
            hasExtreme = true;
        } else {
            hasInterior = true;
            if (v < minInt) minInt = v;
            if (v > maxInt) maxInt = v;
        }
    }
    if (minA == maxA) {
        out8[0] = minA;
        out8[1] = minA;
        std::memset(out8 + 2U, 0, 6U);
        return;
    }

    auto scoreAlphaPalette = [&](const uint8_t pal[8], uint64_t& outBits) noexcept -> uint32_t {
        uint32_t totalErr = 0U;
        uint64_t bits = 0U;
        for (uint32_t i = 0U; i < 16U; ++i) {
            const int32_t ai = static_cast<int32_t>(a[i]);
            uint32_t bestErr = 0xFFFFFFFFU;
            uint32_t bestK = 0U;
            for (uint32_t k = 0U; k < 8U; ++k) {
                const int32_t d = ai - static_cast<int32_t>(pal[k]);
                const uint32_t err = static_cast<uint32_t>(d * d);
                if (err < bestErr) {
                    bestErr = err;
                    bestK = k;
                }
            }
            totalErr += bestErr;
            bits |= static_cast<uint64_t>(bestK) << (i * 3U);
        }
        outBits = bits;
        return totalErr;
    };

    // 8-alpha interpolated mode (a0 > a1)
    uint8_t pal8[8];
    pal8[0] = maxA;
    pal8[1] = minA;
    pal8[2] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 6U + minA) / 7U);
    pal8[3] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 5U + static_cast<uint32_t>(minA) * 2U) / 7U);
    pal8[4] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 4U + static_cast<uint32_t>(minA) * 3U) / 7U);
    pal8[5] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 3U + static_cast<uint32_t>(minA) * 4U) / 7U);
    pal8[6] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 2U + static_cast<uint32_t>(minA) * 5U) / 7U);
    pal8[7] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) + static_cast<uint32_t>(minA) * 6U) / 7U);
    uint64_t bestBits = 0U;
    uint32_t bestErr = scoreAlphaPalette(pal8, bestBits);
    uint8_t bestA0 = maxA;
    uint8_t bestA1 = minA;

    // 6-alpha + exact 0/255 mode (a0 <= a1) when extremes and interior alphas coexist
    if (hasExtreme && hasInterior) {
        uint8_t pal6[8];
        pal6[0] = minInt;
        pal6[1] = maxInt;
        pal6[2] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 4U + maxInt) / 5U);
        pal6[3] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 3U + static_cast<uint32_t>(maxInt) * 2U) / 5U);
        pal6[4] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 2U + static_cast<uint32_t>(maxInt) * 3U) / 5U);
        pal6[5] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) + static_cast<uint32_t>(maxInt) * 4U) / 5U);
        pal6[6] = 0U;
        pal6[7] = 255U;
        uint64_t bits6 = 0U;
        const uint32_t err6 = scoreAlphaPalette(pal6, bits6);
        if (err6 < bestErr) {
            bestA0 = minInt;
            bestA1 = maxInt;
            bestBits = bits6;
        }
    }

    out8[0] = bestA0;
    out8[1] = bestA1;
    for (uint32_t b = 0U; b < 6U; ++b) {
        out8[2U + b] = static_cast<uint8_t>((bestBits >> (b * 8U)) & 0xFFU);
    }
}

#if defined(__aarch64__) && defined(__ARM_NEON)

[[nodiscard]] inline uint32_t NeonDotU8(uint8x16_t a, uint8x16_t b) noexcept {
    const uint16x8_t lo = vmull_u8(vget_low_u8(a), vget_low_u8(b));
    const uint16x8_t hi = vmull_u8(vget_high_u8(a), vget_high_u8(b));
    return vaddlvq_u16(lo) + vaddlvq_u16(hi);
}

[[nodiscard]] inline uint32_t ScoreBc1PaletteNeon(uint8x16_t vr, uint8x16_t vg, uint8x16_t vb, uint8x16_t vmask,
                                                  uint16_t c0, uint16_t c1, uint8_t outIdx[16],
                                                  uint32_t& outPacked) noexcept {
    const uint32x4_t m0 = vmovl_u16(vget_low_u16(vmovl_u8(vget_low_u8(vmask))));
    const uint32x4_t m1 = vmovl_u16(vget_high_u16(vmovl_u8(vget_low_u8(vmask))));
    const uint32x4_t m2 = vmovl_u16(vget_low_u16(vmovl_u8(vget_high_u8(vmask))));
    const uint32x4_t m3 = vmovl_u16(vget_high_u16(vmovl_u8(vget_high_u8(vmask))));
    const uint32x4_t zero32 = vdupq_n_u32(0U);
    const uint32x4_t am0 = vtstq_u32(m0, m0);
    const uint32x4_t am1 = vtstq_u32(m1, m1);
    const uint32x4_t am2 = vtstq_u32(m2, m2);
    const uint32x4_t am3 = vtstq_u32(m3, m3);

    auto evalEntryErr = [&](uint8_t pr, uint8_t pg, uint8_t pb, uint32x4_t& e0, uint32x4_t& e1, uint32x4_t& e2,
                            uint32x4_t& e3) noexcept {
        const uint8x16_t dr = vabdq_u8(vr, vdupq_n_u8(pr));
        const uint8x16_t dg = vabdq_u8(vg, vdupq_n_u8(pg));
        const uint8x16_t db = vabdq_u8(vb, vdupq_n_u8(pb));
        const uint16x8_t dr2Lo = vmull_u8(vget_low_u8(dr), vget_low_u8(dr));
        const uint16x8_t dr2Hi = vmull_u8(vget_high_u8(dr), vget_high_u8(dr));
        const uint16x8_t dg2Lo = vmull_u8(vget_low_u8(dg), vget_low_u8(dg));
        const uint16x8_t dg2Hi = vmull_u8(vget_high_u8(dg), vget_high_u8(dg));
        const uint16x8_t db2Lo = vmull_u8(vget_low_u8(db), vget_low_u8(db));
        const uint16x8_t db2Hi = vmull_u8(vget_high_u8(db), vget_high_u8(db));

        e0 = vaddq_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(dr2Lo)), 1),
                       vaddq_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(dg2Lo)), 2), vmovl_u16(vget_low_u16(db2Lo))));
        e1 = vaddq_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(dr2Lo)), 1),
                       vaddq_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(dg2Lo)), 2), vmovl_u16(vget_high_u16(db2Lo))));
        e2 = vaddq_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(dr2Hi)), 1),
                       vaddq_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(dg2Hi)), 2), vmovl_u16(vget_low_u16(db2Hi))));
        e3 = vaddq_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(dr2Hi)), 1),
                       vaddq_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(dg2Hi)), 2), vmovl_u16(vget_high_u16(db2Hi))));
    };

    if (c0 == c1) {
        uint8_t pr = 0U, pg = 0U, pb = 0U;
        ExpandRgb565(c0, pr, pg, pb);
        uint32x4_t e0, e1, e2, e3;
        evalEntryErr(pr, pg, pb, e0, e1, e2, e3);
        std::memset(outIdx, 0, 16U);
        outPacked = 0U;
        const uint32x4_t sum = vaddq_u32(vaddq_u32(vbslq_u32(am0, e0, zero32), vbslq_u32(am1, e1, zero32)),
                                         vaddq_u32(vbslq_u32(am2, e2, zero32), vbslq_u32(am3, e3, zero32)));
        return vaddvq_u32(sum);
    }

    uint8_t palR[4], palG[4], palB[4];
    BuildBc1Palette4(c0, c1, palR, palG, palB);

    uint32x4_t bErr0, bErr1, bErr2, bErr3;
    evalEntryErr(palR[0], palG[0], palB[0], bErr0, bErr1, bErr2, bErr3);
    uint32x4_t bIdx0 = zero32, bIdx1 = zero32, bIdx2 = zero32, bIdx3 = zero32;

    for (uint32_t k = 1U; k < 4U; ++k) {
        uint32x4_t e0, e1, e2, e3;
        evalEntryErr(palR[k], palG[k], palB[k], e0, e1, e2, e3);
        const uint32x4_t vk = vdupq_n_u32(k);
        const uint32x4_t c0m = vcltq_u32(e0, bErr0);
        const uint32x4_t c1m = vcltq_u32(e1, bErr1);
        const uint32x4_t c2m = vcltq_u32(e2, bErr2);
        const uint32x4_t c3m = vcltq_u32(e3, bErr3);
        bErr0 = vbslq_u32(c0m, e0, bErr0);
        bErr1 = vbslq_u32(c1m, e1, bErr1);
        bErr2 = vbslq_u32(c2m, e2, bErr2);
        bErr3 = vbslq_u32(c3m, e3, bErr3);
        bIdx0 = vbslq_u32(c0m, vk, bIdx0);
        bIdx1 = vbslq_u32(c1m, vk, bIdx1);
        bIdx2 = vbslq_u32(c2m, vk, bIdx2);
        bIdx3 = vbslq_u32(c3m, vk, bIdx3);
    }

    const uint16x8_t iLo = vcombine_u16(vmovn_u32(bIdx0), vmovn_u32(bIdx1));
    const uint16x8_t iHi = vcombine_u16(vmovn_u32(bIdx2), vmovn_u32(bIdx3));
    const uint8x16_t idxVec = vcombine_u8(vmovn_u16(iLo), vmovn_u16(iHi));
    vst1q_u8(outIdx, idxVec);

    uint32_t packed = 0U;
    for (uint32_t i = 0U; i < 16U; ++i) {
        packed |= static_cast<uint32_t>(outIdx[i]) << (i * 2U);
    }
    outPacked = packed;

    const uint32x4_t sum = vaddq_u32(vaddq_u32(vbslq_u32(am0, bErr0, zero32), vbslq_u32(am1, bErr1, zero32)),
                                     vaddq_u32(vbslq_u32(am2, bErr2, zero32), vbslq_u32(am3, bErr3, zero32)));
    return vaddvq_u32(sum);
}

inline void EncodeBc3AlphaBlockNeon(uint8x16_t va, uint8_t out8[8]) noexcept {
    const uint8_t minA = vminvq_u8(va);
    const uint8_t maxA = vmaxvq_u8(va);
    if (minA == maxA) {
        out8[0] = minA;
        out8[1] = minA;
        std::memset(out8 + 2U, 0, 6U);
        return;
    }

    auto scoreAlphaNeon = [&](const uint8_t pal[8], uint64_t& outBits) noexcept -> uint32_t {
        const uint8x16_t d0 = vabdq_u8(va, vdupq_n_u8(pal[0]));
        uint16x8_t bErrLo = vmull_u8(vget_low_u8(d0), vget_low_u8(d0));
        uint16x8_t bErrHi = vmull_u8(vget_high_u8(d0), vget_high_u8(d0));
        uint16x8_t bIdxLo = vdupq_n_u16(0U);
        uint16x8_t bIdxHi = vdupq_n_u16(0U);
        for (uint16_t k = 1U; k < 8U; ++k) {
            const uint8x16_t dk = vabdq_u8(va, vdupq_n_u8(pal[k]));
            const uint16x8_t eLo = vmull_u8(vget_low_u8(dk), vget_low_u8(dk));
            const uint16x8_t eHi = vmull_u8(vget_high_u8(dk), vget_high_u8(dk));
            const uint16x8_t cLo = vcltq_u16(eLo, bErrLo);
            const uint16x8_t cHi = vcltq_u16(eHi, bErrHi);
            const uint16x8_t vk = vdupq_n_u16(k);
            bErrLo = vbslq_u16(cLo, eLo, bErrLo);
            bErrHi = vbslq_u16(cHi, eHi, bErrHi);
            bIdxLo = vbslq_u16(cLo, vk, bIdxLo);
            bIdxHi = vbslq_u16(cHi, vk, bIdxHi);
        }
        alignas(16) uint8_t idx[16];
        vst1q_u8(idx, vcombine_u8(vmovn_u16(bIdxLo), vmovn_u16(bIdxHi)));
        uint64_t bits = 0U;
        for (uint32_t i = 0U; i < 16U; ++i) {
            bits |= static_cast<uint64_t>(idx[i]) << (i * 3U);
        }
        outBits = bits;
        return vaddlvq_u16(bErrLo) + vaddlvq_u16(bErrHi);
    };

    uint8_t pal8[8];
    pal8[0] = maxA;
    pal8[1] = minA;
    pal8[2] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 6U + minA) / 7U);
    pal8[3] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 5U + static_cast<uint32_t>(minA) * 2U) / 7U);
    pal8[4] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 4U + static_cast<uint32_t>(minA) * 3U) / 7U);
    pal8[5] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 3U + static_cast<uint32_t>(minA) * 4U) / 7U);
    pal8[6] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 2U + static_cast<uint32_t>(minA) * 5U) / 7U);
    pal8[7] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) + static_cast<uint32_t>(minA) * 6U) / 7U);
    uint64_t bestBits = 0U;
    uint32_t bestErr = scoreAlphaNeon(pal8, bestBits);
    uint8_t bestA0 = maxA;
    uint8_t bestA1 = minA;

    const bool hasExtreme = (minA == 0U) || (maxA == 255U);
    if (hasExtreme) {
        const uint8x16_t isInt = vandq_u8(vcgtq_u8(va, vdupq_n_u8(0U)), vcltq_u8(va, vdupq_n_u8(255U)));
        if (vmaxvq_u8(isInt) != 0U) {
            const uint8_t minInt = vminvq_u8(vbslq_u8(isInt, va, vdupq_n_u8(255U)));
            const uint8_t maxInt = vmaxvq_u8(vbslq_u8(isInt, va, vdupq_n_u8(0U)));
            uint8_t pal6[8];
            pal6[0] = minInt;
            pal6[1] = maxInt;
            pal6[2] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 4U + maxInt) / 5U);
            pal6[3] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 3U + static_cast<uint32_t>(maxInt) * 2U) / 5U);
            pal6[4] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 2U + static_cast<uint32_t>(maxInt) * 3U) / 5U);
            pal6[5] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) + static_cast<uint32_t>(maxInt) * 4U) / 5U);
            pal6[6] = 0U;
            pal6[7] = 255U;
            uint64_t bits6 = 0U;
            const uint32_t err6 = scoreAlphaNeon(pal6, bits6);
            if (err6 < bestErr) {
                bestA0 = minInt;
                bestA1 = maxInt;
                bestBits = bits6;
            }
        }
    }

    out8[0] = bestA0;
    out8[1] = bestA1;
    for (uint32_t b = 0U; b < 6U; ++b) {
        out8[2U + b] = static_cast<uint8_t>((bestBits >> (b * 8U)) & 0xFFU);
    }
}

#endif // __aarch64__ && __ARM_NEON

} // namespace

uint64_t SbtFnv1a64(std::span<const uint8_t> data, uint64_t seed) noexcept {
    uint64_t h = seed;
    for (const uint8_t byte : data) {
        h ^= static_cast<uint64_t>(byte);
        h *= kFnvPrime;
    }
    return h;
}

uint64_t SbtCanonicalPathHash(std::string_view relativePath) noexcept {
    while (!relativePath.empty() &&
           (relativePath.front() == '/' || relativePath.front() == '\\' ||
            (relativePath.size() >= 2U && relativePath[0] == '.' &&
             (relativePath[1] == '/' || relativePath[1] == '\\')))) {
        if (relativePath[0] == '.') {
            relativePath.remove_prefix(2U);
        } else {
            relativePath.remove_prefix(1U);
        }
    }
    uint64_t h = kFnvOffsetBasis;
    for (char ch : relativePath) {
        if (ch == '\\') {
            ch = '/';
        } else if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
        h ^= static_cast<uint8_t>(ch);
        h *= kFnvPrime;
    }
    return h;
}

std::string SbtCacheFilename(uint64_t srcPathHash) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx.sbt", static_cast<unsigned long long>(srcPathHash));
    return std::string(buf);
}

std::array<uint8_t, 64> SerializeSbtHeader(const SbtFileHeader& header) noexcept {
    std::array<uint8_t, 64> out{};
    StoreLe32(out.data() + 0U, header.Magic);
    StoreLe16(out.data() + 4U, header.Version);
    out[6U] = header.Format;
    out[7U] = header.MipCount;
    StoreLe32(out.data() + 8U, header.Width);
    StoreLe32(out.data() + 12U, header.Height);
    StoreLe64(out.data() + 16U, header.SrcFileSize);
    StoreLe64(out.data() + 24U, static_cast<uint64_t>(header.SrcMtimeSec));
    StoreLe64(out.data() + 32U, header.SrcPathHash);
    StoreLe32(out.data() + 40U, header.EncodeFlags);
    StoreLe32(out.data() + 44U, header.Reserved);
    StoreLe64(out.data() + 48U, header.PayloadBytes);
    StoreLe64(out.data() + 56U, header.Checksum);
    return out;
}

SbtFileHeader DeserializeSbtHeader(std::span<const uint8_t> bytes) noexcept {
    SbtFileHeader h{};
    if (bytes.size() < 64U) {
        h.Magic = 0U;
        return h;
    }
    const uint8_t* src = bytes.data();
    h.Magic = LoadLe32(src + 0U);
    h.Version = LoadLe16(src + 4U);
    h.Format = src[6U];
    h.MipCount = src[7U];
    h.Width = LoadLe32(src + 8U);
    h.Height = LoadLe32(src + 12U);
    h.SrcFileSize = LoadLe64(src + 16U);
    h.SrcMtimeSec = static_cast<int64_t>(LoadLe64(src + 24U));
    h.SrcPathHash = LoadLe64(src + 32U);
    h.EncodeFlags = LoadLe32(src + 40U);
    h.Reserved = LoadLe32(src + 44U);
    h.PayloadBytes = LoadLe64(src + 48U);
    h.Checksum = LoadLe64(src + 56U);
    return h;
}

uint64_t ComputeSbtChecksum(const SbtFileHeader& header, std::span<const uint8_t> payload) noexcept {
    const auto headerBytes = SerializeSbtHeader(header);
    const uint64_t h = SbtFnv1a64(std::span<const uint8_t>(headerBytes.data(), 56U));
    return SbtFnv1a64(payload, h);
}

bool QueryFileSizeAndMtime(const std::filesystem::path& path, uint64_t& outSize,
                           int64_t& outMtimeSec) noexcept {
    outSize = 0U;
    outMtimeSec = 0;
#if !defined(_WIN32)
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        return false;
    }
    outSize = static_cast<uint64_t>(st.st_size);
    outMtimeSec = static_cast<int64_t>(st.st_mtime);
    return true;
#else
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec || sz == 0U) {
        return false;
    }
    const auto wt = std::filesystem::last_write_time(path, ec);
    if (ec) {
        return false;
    }
    outSize = static_cast<uint64_t>(sz);
    outMtimeSec = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(wt.time_since_epoch()).count());
    return true;
#endif
}

bool Rgba8HasNonOpaqueAlphaScalar(const uint8_t* rgba8, uint32_t width, uint32_t height) noexcept {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    for (size_t i = 0U; i < pixels; ++i) {
        if (rgba8[i * 4U + 3U] < 255U) {
            return true;
        }
    }
    return false;
}

bool Rgba8HasNonOpaqueAlphaNeon(const uint8_t* rgba8, uint32_t width, uint32_t height) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    size_t i = 0U;
    for (; i + 16U <= pixels; i += 16U) {
        const uint8x16x4_t px = vld4q_u8(rgba8 + i * 4U);
        if (vminvq_u8(px.val[3]) < 255U) {
            return true;
        }
    }
    for (; i < pixels; ++i) {
        if (rgba8[i * 4U + 3U] < 255U) {
            return true;
        }
    }
    return false;
#else
    return Rgba8HasNonOpaqueAlphaScalar(rgba8, width, height);
#endif
}

bool Rgba8HasNonOpaqueAlpha(const uint8_t* rgba8, uint32_t width, uint32_t height) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    return Rgba8HasNonOpaqueAlphaNeon(rgba8, width, height);
#else
    return Rgba8HasNonOpaqueAlphaScalar(rgba8, width, height);
#endif
}

void EncodeBc1BlockScalar(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                          uint8_t out8[8], bool weightByAlpha) noexcept {
    uint8_t block[64];
    FetchBlock4x4(rgba8, width, height, x0, y0, block);

    uint8_t r[16], g[16], b[16], active[16];
    uint32_t activeCount = 0U;
    for (uint32_t i = 0U; i < 16U; ++i) {
        r[i] = block[i * 4U + 0U];
        g[i] = block[i * 4U + 1U];
        b[i] = block[i * 4U + 2U];
        const uint8_t w = (!weightByAlpha || block[i * 4U + 3U] > 0U) ? 1U : 0U;
        active[i] = w;
        activeCount += w;
    }
    if (activeCount == 0U) {
        for (uint32_t i = 0U; i < 16U; ++i) {
            active[i] = 1U;
        }
        activeCount = 16U;
    }

    uint8_t minR = 255U, maxR = 0U;
    uint8_t minG = 255U, maxG = 0U;
    uint8_t minB = 255U, maxB = 0U;
    int32_t sumR = 0, sumG = 0, sumB = 0;
    int32_t sumRG = 0, sumRB = 0, sumGB = 0;
    for (uint32_t i = 0U; i < 16U; ++i) {
        if (active[i] == 0U) {
            continue;
        }
        const uint8_t ri = r[i];
        const uint8_t gi = g[i];
        const uint8_t bi = b[i];
        if (ri < minR) minR = ri;
        if (ri > maxR) maxR = ri;
        if (gi < minG) minG = gi;
        if (gi > maxG) maxG = gi;
        if (bi < minB) minB = bi;
        if (bi > maxB) maxB = bi;
        sumR += ri;
        sumG += gi;
        sumB += bi;
        sumRG += static_cast<int32_t>(ri) * static_cast<int32_t>(gi);
        sumRB += static_cast<int32_t>(ri) * static_cast<int32_t>(bi);
        sumGB += static_cast<int32_t>(gi) * static_cast<int32_t>(bi);
    }

    if (minR == maxR && minG == maxG && minB == maxB) {
        const uint16_t c = PackRgb565(minR, minG, minB);
        StoreLe16(out8 + 0U, c);
        StoreLe16(out8 + 2U, c);
        StoreLe32(out8 + 4U, 0U);
        return;
    }

    const uint8_t insetR = static_cast<uint8_t>((maxR - minR) >> 4U);
    const uint8_t insetG = static_cast<uint8_t>((maxG - minG) >> 4U);
    const uint8_t insetB = static_cast<uint8_t>((maxB - minB) >> 4U);
    uint8_t e0r = static_cast<uint8_t>(maxR - insetR);
    uint8_t e1r = static_cast<uint8_t>(minR + insetR);
    uint8_t e0g = static_cast<uint8_t>(maxG - insetG);
    uint8_t e1g = static_cast<uint8_t>(minG + insetG);
    uint8_t e0b = static_cast<uint8_t>(maxB - insetB);
    uint8_t e1b = static_cast<uint8_t>(minB + insetB);

    const int32_t n = static_cast<int32_t>(activeCount);
    const int32_t covRG = n * sumRG - sumR * sumG;
    const int32_t covRB = n * sumRB - sumR * sumB;
    const int32_t covGB = n * sumGB - sumG * sumB;
    if (maxG != minG) {
        if (covRG < 0) std::swap(e0r, e1r);
        if (covGB < 0) std::swap(e0b, e1b);
    } else {
        if (covRB < 0) std::swap(e0b, e1b);
    }

    uint16_t c0 = PackRgb565(e0r, e0g, e0b);
    uint16_t c1 = PackRgb565(e1r, e1g, e1b);
    if (c0 < c1) {
        std::swap(c0, c1);
    }
    if (c0 == c1) {
        StoreLe16(out8 + 0U, c0);
        StoreLe16(out8 + 2U, c1);
        StoreLe32(out8 + 4U, 0U);
        return;
    }

    uint8_t idx[16];
    uint32_t packed = 0U;
    uint32_t bestErr = ScoreBc1PaletteScalar(r, g, b, active, c0, c1, idx, packed);

    uint16_t nc0 = 0U;
    uint16_t nc1 = 0U;
    if (RefineBc1EndpointsLeastSquares(r, g, b, active, idx, nc0, nc1) && (nc0 != c0 || nc1 != c1)) {
        uint8_t refIdx[16];
        uint32_t refPacked = 0U;
        const uint32_t refErr = ScoreBc1PaletteScalar(r, g, b, active, nc0, nc1, refIdx, refPacked);
        if (refErr < bestErr) {
            c0 = nc0;
            c1 = nc1;
            packed = refPacked;
        }
    }

    StoreLe16(out8 + 0U, c0);
    StoreLe16(out8 + 2U, c1);
    StoreLe32(out8 + 4U, packed);
}

void EncodeBc1BlockNeon(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                        uint8_t out8[8], bool weightByAlpha) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    alignas(16) uint8_t block[64];
    FetchBlock4x4(rgba8, width, height, x0, y0, block);
    const uint8x16x4_t px = vld4q_u8(block);
    const uint8x16_t vr = px.val[0];
    const uint8x16_t vg = px.val[1];
    const uint8x16_t vb = px.val[2];
    const uint8x16_t va = px.val[3];

    uint8x16_t vmask = vdupq_n_u8(0xFFU);
    uint32_t activeCount = 16U;
    if (weightByAlpha) {
        vmask = vcgtq_u8(va, vdupq_n_u8(0U));
        activeCount = vaddlvq_u8(vandq_u8(vmask, vdupq_n_u8(1U)));
        if (activeCount == 0U) {
            vmask = vdupq_n_u8(0xFFU);
            activeCount = 16U;
        }
    }

    const uint8x16_t v255 = vdupq_n_u8(255U);
    const uint8x16_t v0 = vdupq_n_u8(0U);
    const uint8_t minR = vminvq_u8(vbslq_u8(vmask, vr, v255));
    const uint8_t maxR = vmaxvq_u8(vbslq_u8(vmask, vr, v0));
    const uint8_t minG = vminvq_u8(vbslq_u8(vmask, vg, v255));
    const uint8_t maxG = vmaxvq_u8(vbslq_u8(vmask, vg, v0));
    const uint8_t minB = vminvq_u8(vbslq_u8(vmask, vb, v255));
    const uint8_t maxB = vmaxvq_u8(vbslq_u8(vmask, vb, v0));

    if (minR == maxR && minG == maxG && minB == maxB) {
        const uint16_t c = PackRgb565(minR, minG, minB);
        StoreLe16(out8 + 0U, c);
        StoreLe16(out8 + 2U, c);
        StoreLe32(out8 + 4U, 0U);
        return;
    }

    const uint8x16_t vrAct = vandq_u8(vr, vmask);
    const uint8x16_t vgAct = vandq_u8(vg, vmask);
    const uint8x16_t vbAct = vandq_u8(vb, vmask);
    const int32_t sumR = static_cast<int32_t>(vaddlvq_u8(vrAct));
    const int32_t sumG = static_cast<int32_t>(vaddlvq_u8(vgAct));
    const int32_t sumB = static_cast<int32_t>(vaddlvq_u8(vbAct));
    const int32_t sumRG = static_cast<int32_t>(NeonDotU8(vrAct, vgAct));
    const int32_t sumRB = static_cast<int32_t>(NeonDotU8(vrAct, vbAct));
    const int32_t sumGB = static_cast<int32_t>(NeonDotU8(vgAct, vbAct));

    const uint8_t insetR = static_cast<uint8_t>((maxR - minR) >> 4U);
    const uint8_t insetG = static_cast<uint8_t>((maxG - minG) >> 4U);
    const uint8_t insetB = static_cast<uint8_t>((maxB - minB) >> 4U);
    uint8_t e0r = static_cast<uint8_t>(maxR - insetR);
    uint8_t e1r = static_cast<uint8_t>(minR + insetR);
    uint8_t e0g = static_cast<uint8_t>(maxG - insetG);
    uint8_t e1g = static_cast<uint8_t>(minG + insetG);
    uint8_t e0b = static_cast<uint8_t>(maxB - insetB);
    uint8_t e1b = static_cast<uint8_t>(minB + insetB);

    const int32_t n = static_cast<int32_t>(activeCount);
    const int32_t covRG = n * sumRG - sumR * sumG;
    const int32_t covRB = n * sumRB - sumR * sumB;
    const int32_t covGB = n * sumGB - sumG * sumB;
    if (maxG != minG) {
        if (covRG < 0) std::swap(e0r, e1r);
        if (covGB < 0) std::swap(e0b, e1b);
    } else {
        if (covRB < 0) std::swap(e0b, e1b);
    }

    uint16_t c0 = PackRgb565(e0r, e0g, e0b);
    uint16_t c1 = PackRgb565(e1r, e1g, e1b);
    if (c0 < c1) {
        std::swap(c0, c1);
    }
    if (c0 == c1) {
        StoreLe16(out8 + 0U, c0);
        StoreLe16(out8 + 2U, c1);
        StoreLe32(out8 + 4U, 0U);
        return;
    }

    alignas(16) uint8_t idx[16];
    uint32_t packed = 0U;
    const uint32_t bestErr = ScoreBc1PaletteNeon(vr, vg, vb, vmask, c0, c1, idx, packed);

    alignas(16) uint8_t r[16], g[16], b[16], active[16];
    vst1q_u8(r, vr);
    vst1q_u8(g, vg);
    vst1q_u8(b, vb);
    vst1q_u8(active, vandq_u8(vmask, vdupq_n_u8(1U)));

    uint16_t nc0 = 0U;
    uint16_t nc1 = 0U;
    if (RefineBc1EndpointsLeastSquares(r, g, b, active, idx, nc0, nc1) && (nc0 != c0 || nc1 != c1)) {
        alignas(16) uint8_t refIdx[16];
        uint32_t refPacked = 0U;
        const uint32_t refErr = ScoreBc1PaletteNeon(vr, vg, vb, vmask, nc0, nc1, refIdx, refPacked);
        if (refErr < bestErr) {
            c0 = nc0;
            c1 = nc1;
            packed = refPacked;
        }
    }

    StoreLe16(out8 + 0U, c0);
    StoreLe16(out8 + 2U, c1);
    StoreLe32(out8 + 4U, packed);
#else
    EncodeBc1BlockScalar(rgba8, width, height, x0, y0, out8, weightByAlpha);
#endif
}

void EncodeBc3BlockScalar(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                          uint8_t out16[16]) noexcept {
    uint8_t block[64];
    FetchBlock4x4(rgba8, width, height, x0, y0, block);
    uint8_t a[16];
    for (uint32_t i = 0U; i < 16U; ++i) {
        a[i] = block[i * 4U + 3U];
    }
    EncodeBc3AlphaBlockScalar(a, out16);
    EncodeBc1BlockScalar(block, 4U, 4U, 0U, 0U, out16 + 8U, /*weightByAlpha=*/true);
}

void EncodeBc3BlockNeon(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                        uint8_t out16[16]) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    alignas(16) uint8_t block[64];
    FetchBlock4x4(rgba8, width, height, x0, y0, block);
    const uint8x16x4_t px = vld4q_u8(block);
    EncodeBc3AlphaBlockNeon(px.val[3], out16);
    EncodeBc1BlockNeon(block, 4U, 4U, 0U, 0U, out16 + 8U, /*weightByAlpha=*/true);
#else
    EncodeBc3BlockScalar(rgba8, width, height, x0, y0, out16);
#endif
}

bool EncodeRgba8ToBc1(const uint8_t* rgba8, uint32_t width, uint32_t height, std::vector<uint8_t>& out,
                      SbtYieldCallback yieldCb, void* yieldUser) {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const uint32_t blkW = (width + 3U) / 4U;
    const uint32_t blkH = (height + 3U) / 4U;
    out.resize(static_cast<size_t>(blkW) * static_cast<size_t>(blkH) * 8U);
    uint8_t* dst = out.data();
    for (uint32_t by = 0U; by < blkH; ++by) {
        if (yieldCb != nullptr && by > 0U && (by & 63U) == 0U) {
            if (!yieldCb(yieldUser)) {
                return false;
            }
        }
        const uint32_t y0 = by * 4U;
        for (uint32_t bx = 0U; bx < blkW; ++bx, dst += 8U) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            EncodeBc1BlockNeon(rgba8, width, height, bx * 4U, y0, dst, false);
#else
            EncodeBc1BlockScalar(rgba8, width, height, bx * 4U, y0, dst, false);
#endif
        }
    }
    return true;
}

bool EncodeRgba8ToBc3(const uint8_t* rgba8, uint32_t width, uint32_t height, std::vector<uint8_t>& out,
                      SbtYieldCallback yieldCb, void* yieldUser) {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const uint32_t blkW = (width + 3U) / 4U;
    const uint32_t blkH = (height + 3U) / 4U;
    out.resize(static_cast<size_t>(blkW) * static_cast<size_t>(blkH) * 16U);
    uint8_t* dst = out.data();
    for (uint32_t by = 0U; by < blkH; ++by) {
        if (yieldCb != nullptr && by > 0U && (by & 63U) == 0U) {
            if (!yieldCb(yieldUser)) {
                return false;
            }
        }
        const uint32_t y0 = by * 4U;
        for (uint32_t bx = 0U; bx < blkW; ++bx, dst += 16U) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            EncodeBc3BlockNeon(rgba8, width, height, bx * 4U, y0, dst);
#else
            EncodeBc3BlockScalar(rgba8, width, height, bx * 4U, y0, dst);
#endif
        }
    }
    return true;
}

bool EncodeRgba8ToBc1Scalar(const uint8_t* rgba8, uint32_t width, uint32_t height, std::vector<uint8_t>& out) {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const uint32_t blkW = (width + 3U) / 4U;
    const uint32_t blkH = (height + 3U) / 4U;
    out.resize(static_cast<size_t>(blkW) * static_cast<size_t>(blkH) * 8U);
    uint8_t* dst = out.data();
    for (uint32_t by = 0U; by < blkH; ++by) {
        const uint32_t y0 = by * 4U;
        for (uint32_t bx = 0U; bx < blkW; ++bx, dst += 8U) {
            EncodeBc1BlockScalar(rgba8, width, height, bx * 4U, y0, dst, false);
        }
    }
    return true;
}

bool EncodeRgba8ToBc3Scalar(const uint8_t* rgba8, uint32_t width, uint32_t height, std::vector<uint8_t>& out) {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const uint32_t blkW = (width + 3U) / 4U;
    const uint32_t blkH = (height + 3U) / 4U;
    out.resize(static_cast<size_t>(blkW) * static_cast<size_t>(blkH) * 16U);
    uint8_t* dst = out.data();
    for (uint32_t by = 0U; by < blkH; ++by) {
        const uint32_t y0 = by * 4U;
        for (uint32_t bx = 0U; bx < blkW; ++bx, dst += 16U) {
            EncodeBc3BlockScalar(rgba8, width, height, bx * 4U, y0, dst);
        }
    }
    return true;
}

bool TryLoadSbtFile(const std::filesystem::path& cacheDir, uint64_t srcPathHash, uint64_t expectedSrcFileSize,
                    int64_t expectedSrcMtimeSec, uint32_t expectedEncodeFlags, bool generateMipmaps,
                    SbtLoadedTexture& out) {
    if (cacheDir.empty() || expectedSrcFileSize == 0U) {
        return false;
    }
    const std::filesystem::path path = cacheDir / SbtCacheFilename(srcPathHash);
    std::FILE* fp = std::fopen(path.string().c_str(), "rb");
    if (fp == nullptr) {
        return false;
    }
    struct FileGuard {
        std::FILE* Fp = nullptr;
        ~FileGuard() {
            if (Fp != nullptr) {
                std::fclose(Fp);
            }
        }
    } guard{fp};

    std::array<uint8_t, 64> rawHeader{};
    if (std::fread(rawHeader.data(), 1U, rawHeader.size(), fp) != rawHeader.size()) {
        return false;
    }
    const SbtFileHeader header = DeserializeSbtHeader(rawHeader);
    const uint32_t blockBytes = SbtFormatBlockBytes(header.Format);
    if (header.Magic != kSbtMagic || header.Version != kSbtVersion || blockBytes == 0U ||
        header.MipCount == 0U || header.MipCount > kSbtMaxMipLevels || header.Reserved != 0U ||
        header.Width < 4U || header.Height < 4U || header.Width > 4096U || header.Height > 4096U ||
        (header.Width % 4U) != 0U || (header.Height % 4U) != 0U) {
        return false;
    }
    if (header.SrcPathHash != srcPathHash || header.SrcFileSize != expectedSrcFileSize) {
        return false;
    }
    const bool pcPrebaked = (header.EncodeFlags & kSbtFlagPcPrebaked) != 0U;
    if ((header.EncodeFlags & ~kSbtFlagPcPrebaked) != (expectedEncodeFlags & ~kSbtFlagPcPrebaked)) {
        return false;
    }
    if (!pcPrebaked && header.SrcMtimeSec != expectedSrcMtimeSec) {
        return false;
    }
    const uint32_t neededMips = SbtExpectedMipCount(header.Width, header.Height, generateMipmaps);
    if (generateMipmaps && header.MipCount < neededMips) {
        return false;
    }
    const uint64_t expectedPayload = SbtTotalPayloadBytes(header.Width, header.Height, header.MipCount, blockBytes);
    if (expectedPayload == 0U || header.PayloadBytes != expectedPayload ||
        expectedPayload > (64ULL << 20)) {
        return false;
    }

    std::vector<uint8_t> payload(static_cast<size_t>(expectedPayload));
    if (std::fread(payload.data(), 1U, payload.size(), fp) != payload.size()) {
        return false;
    }
    // Reject trailing garbage bytes so truncated/corrupted files never pass.
    uint8_t extraByte = 0U;
    if (std::fread(&extraByte, 1U, 1U, fp) != 0U) {
        return false;
    }

    const uint64_t computedChecksum = SbtFnv1a64(payload, SbtFnv1a64(std::span<const uint8_t>(rawHeader.data(), 56U)));
    if (computedChecksum != header.Checksum) {
        return false;
    }

    const uint32_t returnMips = std::min<uint32_t>(header.MipCount, neededMips);
    const size_t baseBytes = static_cast<size_t>(SbtMipLevelBytes(header.Width, header.Height, blockBytes));
    auto basePixels = std::make_shared<std::vector<uint8_t>>(payload.begin(), payload.begin() + baseBytes);
    std::shared_ptr<std::vector<std::vector<uint8_t>>> extraMips;
    if (returnMips > 1U) {
        extraMips = std::make_shared<std::vector<std::vector<uint8_t>>>();
        extraMips->reserve(returnMips - 1U);
        size_t offset = baseBytes;
        uint32_t w = std::max<uint32_t>(1U, header.Width >> 1U);
        uint32_t h = std::max<uint32_t>(1U, header.Height >> 1U);
        for (uint32_t level = 1U; level < returnMips; ++level) {
            const size_t levelBytes = static_cast<size_t>(SbtMipLevelBytes(w, h, blockBytes));
            if (offset + levelBytes > payload.size()) {
                return false;
            }
            extraMips->emplace_back(payload.begin() + offset, payload.begin() + offset + levelBytes);
            offset += levelBytes;
            w = std::max<uint32_t>(1U, w >> 1U);
            h = std::max<uint32_t>(1U, h >> 1U);
        }
    }

    out.Format = header.Format;
    out.Width = header.Width;
    out.Height = header.Height;
    out.BasePixels = std::move(basePixels);
    out.ExtraMips = std::move(extraMips);
    return true;
}

bool WriteSbtFileAtomic(const std::filesystem::path& cacheDir, uint64_t srcPathHash, const SbtFileHeader& headerIn,
                        std::span<const uint8_t> payload, uint64_t* outWrittenBytes) {
    if (outWrittenBytes != nullptr) {
        *outWrittenBytes = 0U;
    }
    if (cacheDir.empty() || payload.empty()) {
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(cacheDir, ec);
    if (ec) {
        return false;
    }
    SbtFileHeader header = headerIn;
    header.Magic = kSbtMagic;
    header.Version = kSbtVersion;
    header.Reserved = 0U;
    header.SrcPathHash = srcPathHash;
    header.PayloadBytes = payload.size();
    header.Checksum = ComputeSbtChecksum(header, payload);
    const auto headerBytes = SerializeSbtHeader(header);

    const std::string filename = SbtCacheFilename(srcPathHash);
    const std::filesystem::path finalPath = cacheDir / filename;
    const std::filesystem::path tmpPath = cacheDir / (filename + ".tmp");

    std::FILE* fp = std::fopen(tmpPath.string().c_str(), "wb");
    if (fp == nullptr) {
        return false;
    }
    const bool writeOk =
        (std::fwrite(headerBytes.data(), 1U, headerBytes.size(), fp) == headerBytes.size()) &&
        (std::fwrite(payload.data(), 1U, payload.size(), fp) == payload.size()) &&
        (std::fflush(fp) == 0);
    const bool closeOk = (std::fclose(fp) == 0);
    if (!writeOk || !closeOk) {
        std::filesystem::remove(tmpPath, ec);
        return false;
    }

    // FAT32 / Horizon OS safe atomic replacement: remove existing final before rename.
    std::filesystem::remove(finalPath, ec);
    ec.clear();
    std::filesystem::rename(tmpPath, finalPath, ec);
    if (ec) {
        std::filesystem::remove(tmpPath, ec);
        return false;
    }
    if (outWrittenBytes != nullptr) {
        *outWrittenBytes = headerBytes.size() + payload.size();
    }
    return true;
}

void CleanupOrphanedSbtTempFiles(const std::filesystem::path& cacheDir) noexcept {
    if (cacheDir.empty()) {
        return;
    }
    std::error_code ec;
    if (!std::filesystem::exists(cacheDir, ec) || ec) {
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(cacheDir, ec)) {
        if (ec) {
            break;
        }
        std::error_code entryEc;
        if (!entry.is_regular_file(entryEc) || entryEc) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (name.ends_with(".sbt.tmp")) {
            std::filesystem::remove(entry.path(), entryEc);
        }
    }
}

uint64_t ScanSbtCacheBytes(const std::filesystem::path& cacheDir) noexcept {
    if (cacheDir.empty()) {
        return 0U;
    }
    std::error_code ec;
    if (!std::filesystem::exists(cacheDir, ec) || ec) {
        return 0U;
    }
    uint64_t total = 0U;
    for (const auto& entry : std::filesystem::directory_iterator(cacheDir, ec)) {
        if (ec) {
            break;
        }
        std::error_code entryEc;
        if (!entry.is_regular_file(entryEc) || entryEc) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (!name.ends_with(".sbt")) {
            continue;
        }
        const auto sz = entry.file_size(entryEc);
        if (!entryEc) {
            total += static_cast<uint64_t>(sz);
        }
    }
    return total;
}

uint64_t EnforceSbtCacheQuota(const std::filesystem::path& cacheDir, uint64_t maxBytes) noexcept {
    if (cacheDir.empty() || maxBytes == 0U) {
        return 0U;
    }
    std::error_code ec;
    if (!std::filesystem::exists(cacheDir, ec) || ec) {
        return 0U;
    }
    struct Entry {
        std::filesystem::path Path;
        uint64_t Size = 0U;
        int64_t MtimeSec = 0;
    };
    std::vector<Entry> entries;
    uint64_t totalBytes = 0U;
    for (const auto& dirEntry : std::filesystem::directory_iterator(cacheDir, ec)) {
        if (ec) {
            break;
        }
        std::error_code entryEc;
        if (!dirEntry.is_regular_file(entryEc) || entryEc) {
            continue;
        }
        const std::string name = dirEntry.path().filename().string();
        if (!name.ends_with(".sbt")) {
            continue;
        }
        uint64_t sz = 0U;
        int64_t mtime = 0;
        if (QueryFileSizeAndMtime(dirEntry.path(), sz, mtime)) {
            totalBytes += sz;
            entries.push_back({dirEntry.path(), sz, mtime});
        }
    }
    if (totalBytes <= maxBytes) {
        return totalBytes;
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.MtimeSec != b.MtimeSec) {
            return a.MtimeSec < b.MtimeSec;
        }
        return a.Path < b.Path;
    });
    for (const Entry& e : entries) {
        if (totalBytes <= maxBytes) {
            break;
        }
        std::error_code rmEc;
        if (std::filesystem::remove(e.Path, rmEc) && !rmEc) {
            totalBytes -= std::min(totalBytes, e.Size);
        }
    }
    return totalBytes;
}

} // namespace Sm3dl::Renderer
