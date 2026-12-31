#pragma once

// Pure, host-testable dirty-tile incremental dynamic atlas planner and
// title-agnostic sub-tile HD texture-pack compositing rules for deko3d.
//
// Zero deko3d/Switch headers and zero title-specific identifiers: compiles on
// both host unit tests (sm3dl_deko3d_backend_tests) and Switch aarch64.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace Fast::Deko3d {

inline constexpr uint32_t kDirtyAtlasTileSize = 8U;
inline constexpr uint32_t kDirtyAtlasHaloTexels = 2U; // xBRZ Freescale 5x5 diamond tap radius
inline constexpr size_t kDirtyAtlasMaxRects = 16U;
inline constexpr uint32_t kDirtyAtlasFullRefreshDivisor = 4U; // > totalTiles / 4 -> full refresh

struct DirtyAtlasRect {
    uint32_t X = 0U;
    uint32_t Y = 0U;
    uint32_t W = 0U;
    uint32_t H = 0U;

    constexpr bool operator==(const DirtyAtlasRect&) const noexcept = default;

    [[nodiscard]] constexpr bool Empty() const noexcept {
        return W == 0U || H == 0U;
    }

    [[nodiscard]] constexpr uint64_t Area() const noexcept {
        return static_cast<uint64_t>(W) * static_cast<uint64_t>(H);
    }

    [[nodiscard]] constexpr bool Intersects(const DirtyAtlasRect& other) const noexcept {
        return !Empty() && !other.Empty() &&
               X < other.X + other.W && other.X < X + W &&
               Y < other.Y + other.H && other.Y < Y + H;
    }
};

// Bytes occupied by one 8x8 PICA swizzled/compressed tile for formats
// supported by the incremental dirty-tile dynamic atlas path. Returns 0 for
// unsupported formats (falling back to the regular full-upload path).
[[nodiscard]] constexpr uint32_t DirtyTileBytesPer8x8Block(uint8_t nativeFormat) noexcept {
    switch (nativeFormat) {
        case 0U:  return 256U; // RGBA8  (64 * 4 B)
        case 2U:  return 128U; // RGB5A1 (64 * 2 B)
        case 3U:  return 128U; // RGB565 (64 * 2 B)
        case 4U:  return 128U; // RGBA4  (64 * 2 B)
        case 12U: return 32U;  // ETC1   (4 * 8 B)
        case 13U: return 64U;  // ETC1A4 (4 * 16 B)
        default:  return 0U;
    }
}

[[nodiscard]] constexpr bool IsDirtyTileAtlasFormatSupported(uint8_t nativeFormat) noexcept {
    return DirtyTileBytesPer8x8Block(nativeFormat) != 0U;
}

[[nodiscard]] constexpr size_t DirtyTileBaseLevelBytes(uint8_t nativeFormat, uint32_t width,
                                                       uint32_t height) noexcept {
    const uint32_t tileBytes = DirtyTileBytesPer8x8Block(nativeFormat);
    if (tileBytes == 0U || width < kDirtyAtlasTileSize || height < kDirtyAtlasTileSize ||
        (width % kDirtyAtlasTileSize) != 0U || (height % kDirtyAtlasTileSize) != 0U) {
        return 0U;
    }
    const uint64_t tilesX = width / kDirtyAtlasTileSize;
    const uint64_t tilesY = height / kDirtyAtlasTileSize;
    const uint64_t total = tilesX * tilesY * static_cast<uint64_t>(tileBytes);
    if (total > 0x7FFFFFFFULL) {
        return 0U;
    }
    return static_cast<size_t>(total);
}

// Fast 8x8 PICA tile equality check. tileBytes is always a multiple of 32
// (32 for ETC1, 64 for ETC1A4, 128 for 16bpp, 256 for RGBA8).
[[nodiscard]] inline bool IsDirtyAtlasTileEqual(const uint8_t* a, const uint8_t* b,
                                                size_t tileBytes) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    uint8x16_t acc = vdupq_n_u8(0U);
    for (size_t offset = 0U; offset < tileBytes; offset += 16U) {
        const uint8x16_t va = vld1q_u8(a + offset);
        const uint8x16_t vb = vld1q_u8(b + offset);
        acc = vorrq_u8(acc, veorq_u8(va, vb));
    }
    return vmaxvq_u32(vreinterpretq_u32_u8(acc)) == 0U;
#else
    uint64_t diff = 0U;
    for (size_t offset = 0U; offset < tileBytes; offset += 8U) {
        uint64_t wa = 0U;
        uint64_t wb = 0U;
        std::memcpy(&wa, a + offset, sizeof(wa));
        std::memcpy(&wb, b + offset, sizeof(wb));
        diff |= (wa ^ wb);
    }
    return diff == 0U;
#endif
}

// Fast 8x8 PICA tile all-zero check. Every supported dirty-tile format decodes
// an all-zero 8x8 block to a spatially constant pixel value, so a tile whose
// 3x3 tile neighborhood is all-zero already matches EASU output after linear
// seeding.
[[nodiscard]] inline bool IsDirtyAtlasTileAllZero(const uint8_t* tile, size_t tileBytes) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    uint8x16_t acc = vdupq_n_u8(0U);
    for (size_t offset = 0U; offset < tileBytes; offset += 16U) {
        acc = vorrq_u8(acc, vld1q_u8(tile + offset));
    }
    return vmaxvq_u32(vreinterpretq_u32_u8(acc)) == 0U;
#else
    uint64_t acc = 0U;
    for (size_t offset = 0U; offset < tileBytes; offset += 8U) {
        uint64_t w = 0U;
        std::memcpy(&w, tile + offset, sizeof(w));
        acc |= w;
    }
    return acc == 0U;
#endif
}

// Copies only the raw 8x8 tiles inside `rect` (source texels, multiple of 8)
// from `srcRaw` into `dstRaw` so incremental shadow updates touch only dirty
// tiles rather than copying the entire atlas.
inline bool CopyDirtyAtlasRectRawTiles(std::span<const uint8_t> srcRaw, std::span<uint8_t> dstRaw,
                                       uint32_t atlasWidth, uint32_t atlasHeight, uint8_t nativeFormat,
                                       const DirtyAtlasRect& rect) noexcept {
    const uint32_t tileBytes = DirtyTileBytesPer8x8Block(nativeFormat);
    const size_t expectedBytes = DirtyTileBaseLevelBytes(nativeFormat, atlasWidth, atlasHeight);
    if (tileBytes == 0U || expectedBytes == 0U || srcRaw.size() < expectedBytes || dstRaw.size() < expectedBytes ||
        rect.Empty() || (rect.X % kDirtyAtlasTileSize) != 0U || (rect.Y % kDirtyAtlasTileSize) != 0U ||
        (rect.W % kDirtyAtlasTileSize) != 0U || (rect.H % kDirtyAtlasTileSize) != 0U ||
        rect.X + rect.W > atlasWidth || rect.Y + rect.H > atlasHeight) {
        return false;
    }
    const uint32_t tilesX = atlasWidth / kDirtyAtlasTileSize;
    const uint32_t tx0 = rect.X / kDirtyAtlasTileSize;
    const uint32_t ty0 = rect.Y / kDirtyAtlasTileSize;
    const uint32_t tw = rect.W / kDirtyAtlasTileSize;
    const uint32_t th = rect.H / kDirtyAtlasTileSize;
    const size_t rowCopyBytes = static_cast<size_t>(tw) * tileBytes;
    for (uint32_t dy = 0U; dy < th; ++dy) {
        const size_t rowOffset = (static_cast<size_t>(ty0 + dy) * tilesX + tx0) * tileBytes;
        std::memcpy(dstRaw.data() + rowOffset, srcRaw.data() + rowOffset, rowCopyBytes);
    }
    return true;
}

enum class DirtyAtlasUpdateMode : uint8_t {
    NoOp = 0,        // Zero dirty tiles: reuse existing upscaled target with 0 CPU/GPU work.
    Incremental = 1, // 1..25% dirty tiles: partial CPU decode + sub-upload + scissored xBRZ.
    FullRefresh = 2, // >25% dirty tiles or initial/invalidated shadow: full decode + full xBRZ.
};

struct DirtyAtlasUpdatePlan {
    DirtyAtlasUpdateMode Mode = DirtyAtlasUpdateMode::FullRefresh;
    uint32_t TotalTiles = 0U;
    uint32_t DirtyTiles = 0U;
    std::vector<DirtyAtlasRect> DirtyRects;          // tile-aligned source rects (CPU decode + CopyBufferToImage)
    std::vector<DirtyAtlasRect> HaloSourceRects;     // 2-texel halo-expanded source rects (xBRZ tap footprint)
    std::vector<DirtyAtlasRect> UpscaleScissorRects; // HaloSourceRects scaled into output pixels

    void Clear() noexcept {
        Mode = DirtyAtlasUpdateMode::FullRefresh;
        TotalTiles = 0U;
        DirtyTiles = 0U;
        DirtyRects.clear();
        HaloSourceRects.clear();
        UpscaleScissorRects.clear();
    }
};

namespace detail {

[[nodiscard]] constexpr DirtyAtlasRect UnionRect(const DirtyAtlasRect& a, const DirtyAtlasRect& b) noexcept {
    const uint32_t x0 = std::min(a.X, b.X);
    const uint32_t y0 = std::min(a.Y, b.Y);
    const uint32_t x1 = std::max(a.X + a.W, b.X + b.W);
    const uint32_t y1 = std::max(a.Y + a.H, b.Y + b.H);
    return {x0, y0, x1 - x0, y1 - y0};
}

// Collapses overlapping rectangles and greedily merges minimum-waste pairs
// until `rects.size() <= maxRects`.
inline void CoalesceRectsToLimit(std::vector<DirtyAtlasRect>& rects, size_t maxRects) {
    bool mergedOverlap = true;
    while (mergedOverlap) {
        mergedOverlap = false;
        for (size_t i = 0U; i < rects.size() && !mergedOverlap; ++i) {
            for (size_t j = i + 1U; j < rects.size(); ++j) {
                if (rects[i].Intersects(rects[j])) {
                    rects[i] = UnionRect(rects[i], rects[j]);
                    rects.erase(rects.begin() + static_cast<std::ptrdiff_t>(j));
                    mergedOverlap = true;
                    break;
                }
            }
        }
    }
    while (rects.size() > maxRects) {
        size_t bestI = 0U;
        size_t bestJ = 1U;
        uint64_t bestWaste = ~0ULL;
        uint64_t bestUnionArea = ~0ULL;
        for (size_t i = 0U; i < rects.size(); ++i) {
            for (size_t j = i + 1U; j < rects.size(); ++j) {
                const DirtyAtlasRect u = UnionRect(rects[i], rects[j]);
                const uint64_t unionArea = u.Area();
                const uint64_t sumArea = rects[i].Area() + rects[j].Area();
                const uint64_t waste = unionArea > sumArea ? (unionArea - sumArea) : 0ULL;
                if (waste < bestWaste || (waste == bestWaste && unionArea < bestUnionArea)) {
                    bestWaste = waste;
                    bestUnionArea = unionArea;
                    bestI = i;
                    bestJ = j;
                }
            }
        }
        rects[bestI] = UnionRect(rects[bestI], rects[bestJ]);
        rects.erase(rects.begin() + static_cast<std::ptrdiff_t>(bestJ));
        // Absorb any third rect now overlapped by the merged bounding box.
        for (size_t k = 0U; k < rects.size();) {
            if (k != bestI && rects[bestI].Intersects(rects[k])) {
                rects[bestI] = UnionRect(rects[bestI], rects[k]);
                if (k < bestI) {
                    --bestI;
                }
                rects.erase(rects.begin() + static_cast<std::ptrdiff_t>(k));
            } else {
                ++k;
            }
        }
    }
}

inline void FillFullRefreshPlan(uint32_t srcW, uint32_t srcH, uint32_t scaleFactor, uint32_t totalTiles,
                                uint32_t dirtyTiles, DirtyAtlasUpdatePlan& outPlan) {
    outPlan.Mode = DirtyAtlasUpdateMode::FullRefresh;
    outPlan.TotalTiles = totalTiles;
    outPlan.DirtyTiles = dirtyTiles;
    outPlan.DirtyRects.clear();
    outPlan.HaloSourceRects.clear();
    outPlan.UpscaleScissorRects.clear();
    if (srcW > 0U && srcH > 0U && scaleFactor > 0U) {
        const DirtyAtlasRect fullSrc{0U, 0U, srcW, srcH};
        outPlan.DirtyRects.push_back(fullSrc);
        outPlan.HaloSourceRects.push_back(fullSrc);
        outPlan.UpscaleScissorRects.push_back({0U, 0U, srcW * scaleFactor, srcH * scaleFactor});
    }
}

} // namespace detail

// Computes an incremental dirty-tile update plan by diffing `curRaw` against
// `prevRaw` at 8x8 PICA tile granularity, coalescing dirty runs into compact
// bounding rectangles, expanding by the 2-texel xBRZ halo clamped to
// [0..srcW, 0..srcH], and scaling into output pixel scissor rects.
inline void PlanDirtyTileAtlasUpdate(uint8_t nativeFormat, uint32_t srcW, uint32_t srcH, uint32_t scaleFactor,
                                     std::span<const uint8_t> prevRaw, std::span<const uint8_t> curRaw,
                                     DirtyAtlasUpdatePlan& outPlan, bool wrapRepeatS = false,
                                     bool wrapRepeatT = false,
                                     std::span<const uint64_t> prev4KPageHashes = {},
                                     std::span<const uint64_t> cur4KPageHashes = {}) {
    outPlan.Clear();
    const uint32_t tileBytes = DirtyTileBytesPer8x8Block(nativeFormat);
    const size_t expectedBytes = DirtyTileBaseLevelBytes(nativeFormat, srcW, srcH);
    if (tileBytes == 0U || expectedBytes == 0U || scaleFactor == 0U) {
        detail::FillFullRefreshPlan(srcW, srcH, scaleFactor, 0U, 0U, outPlan);
        return;
    }
    const uint32_t tilesX = srcW / kDirtyAtlasTileSize;
    const uint32_t tilesY = srcH / kDirtyAtlasTileSize;
    const uint32_t totalTiles = tilesX * tilesY;
    if (prevRaw.size() < expectedBytes || curRaw.size() < expectedBytes) {
        detail::FillFullRefreshPlan(srcW, srcH, scaleFactor, totalTiles, totalTiles, outPlan);
        return;
    }

    const uint32_t maxIncrementalTiles = std::max<uint32_t>(1U, totalTiles / kDirtyAtlasFullRefreshDivisor);
    const uint8_t* const prevBase = prevRaw.data();
    const uint8_t* const curBase = curRaw.data();
    const size_t rowTileBytes = static_cast<size_t>(tilesX) * tileBytes;
    const size_t baseFullPages = expectedBytes >> 12U;
    const bool usePageHashes =
        baseFullPages > 0U && prev4KPageHashes.size() >= baseFullPages &&
        cur4KPageHashes.size() >= baseFullPages;

    std::vector<DirtyAtlasRect> tileRects;
    tileRects.reserve(kDirtyAtlasMaxRects * 2U);
    uint32_t dirtyTiles = 0U;

    for (uint32_t ty = 0U; ty < tilesY; ++ty) {
        const size_t rowByteStart = static_cast<size_t>(ty) * rowTileBytes;
        const size_t rowByteEnd = rowByteStart + rowTileBytes;
        if (usePageHashes) {
            const size_t p0 = rowByteStart >> 12U;
            const size_t p1 = (rowByteEnd - 1U) >> 12U;
            if (p1 < baseFullPages) {
                bool rowClean = true;
                for (size_t p = p0; p <= p1; ++p) {
                    if (prev4KPageHashes[p] != cur4KPageHashes[p]) {
                        rowClean = false;
                        break;
                    }
                }
                if (rowClean) {
                    continue;
                }
            }
        }
        const uint8_t* const prevRow = prevBase + rowByteStart;
        const uint8_t* const curRow = curBase + rowByteStart;
        if (std::memcmp(prevRow, curRow, rowTileBytes) == 0) {
            continue;
        }
        uint32_t tx = 0U;
        while (tx < tilesX) {
            if (usePageHashes) {
                const size_t tileByteStart = rowByteStart + static_cast<size_t>(tx) * tileBytes;
                const size_t p = tileByteStart >> 12U;
                const size_t pEnd = (tileByteStart + tileBytes - 1U) >> 12U;
                if (p == pEnd && p < baseFullPages && prev4KPageHashes[p] == cur4KPageHashes[p]) {
                    const size_t nextPageByte = (p + 1U) << 12U;
                    const size_t skipBytes = std::min<size_t>(nextPageByte, rowByteEnd) - tileByteStart;
                    const uint32_t skipTiles = static_cast<uint32_t>(skipBytes / tileBytes);
                    tx += std::max<uint32_t>(1U, skipTiles);
                    continue;
                }
            }
            if (IsDirtyAtlasTileEqual(prevRow + static_cast<size_t>(tx) * tileBytes,
                                      curRow + static_cast<size_t>(tx) * tileBytes, tileBytes)) {
                ++tx;
                continue;
            }
            const uint32_t runStart = tx;
            ++tx;
            while (tx < tilesX && !IsDirtyAtlasTileEqual(prevRow + static_cast<size_t>(tx) * tileBytes,
                                                         curRow + static_cast<size_t>(tx) * tileBytes, tileBytes)) {
                ++tx;
            }
            const uint32_t runWidth = tx - runStart;
            dirtyTiles += runWidth;
            if (dirtyTiles > maxIncrementalTiles) {
                detail::FillFullRefreshPlan(srcW, srcH, scaleFactor, totalTiles, dirtyTiles, outPlan);
                return;
            }
            bool mergedUp = false;
            for (size_t idx = tileRects.size(); idx > 0U; --idx) {
                DirtyAtlasRect& prev = tileRects[idx - 1U];
                if (prev.Y + prev.H < ty) {
                    break;
                }
                if (prev.Y + prev.H == ty && prev.X == runStart && prev.W == runWidth) {
                    ++prev.H;
                    mergedUp = true;
                    break;
                }
            }
            if (!mergedUp) {
                tileRects.push_back({runStart, ty, runWidth, 1U});
            }
        }
    }

    outPlan.TotalTiles = totalTiles;
    outPlan.DirtyTiles = dirtyTiles;
    if (dirtyTiles == 0U) {
        outPlan.Mode = DirtyAtlasUpdateMode::NoOp;
        return;
    }

    detail::CoalesceRectsToLimit(tileRects, kDirtyAtlasMaxRects);

    uint64_t coveredTiles = 0U;
    for (const DirtyAtlasRect& tr : tileRects) {
        coveredTiles += tr.Area();
    }
    if (coveredTiles > static_cast<uint64_t>(totalTiles) / 2ULL) {
        detail::FillFullRefreshPlan(srcW, srcH, scaleFactor, totalTiles, dirtyTiles, outPlan);
        return;
    }

    outPlan.Mode = DirtyAtlasUpdateMode::Incremental;
    outPlan.DirtyRects.reserve(tileRects.size());
    outPlan.HaloSourceRects.reserve(tileRects.size());
    for (const DirtyAtlasRect& tr : tileRects) {
        const DirtyAtlasRect srcRect{
            tr.X * kDirtyAtlasTileSize,
            tr.Y * kDirtyAtlasTileSize,
            tr.W * kDirtyAtlasTileSize,
            tr.H * kDirtyAtlasTileSize,
        };
        outPlan.DirtyRects.push_back(srcRect);

        const uint32_t hx0 = srcRect.X > kDirtyAtlasHaloTexels ? (srcRect.X - kDirtyAtlasHaloTexels) : 0U;
        const uint32_t hy0 = srcRect.Y > kDirtyAtlasHaloTexels ? (srcRect.Y - kDirtyAtlasHaloTexels) : 0U;
        const uint32_t hx1 = std::min<uint32_t>(srcW, srcRect.X + srcRect.W + kDirtyAtlasHaloTexels);
        const uint32_t hy1 = std::min<uint32_t>(srcH, srcRect.Y + srcRect.H + kDirtyAtlasHaloTexels);
        const DirtyAtlasRect haloRect{hx0, hy0, hx1 - hx0, hy1 - hy0};
        outPlan.HaloSourceRects.push_back(haloRect);

        // Preserve seamless edges when a repeating/mirrored dynamic texture
        // mutates tiles within the 2-texel xBRZ tap halo of a wrap boundary.
        if (wrapRepeatS) {
            if (srcRect.X < kDirtyAtlasHaloTexels && srcW > kDirtyAtlasHaloTexels) {
                outPlan.HaloSourceRects.push_back(
                    {srcW - kDirtyAtlasHaloTexels, hy0, kDirtyAtlasHaloTexels, hy1 - hy0});
            }
            if (srcRect.X + srcRect.W + kDirtyAtlasHaloTexels > srcW && srcW > kDirtyAtlasHaloTexels) {
                outPlan.HaloSourceRects.push_back({0U, hy0, kDirtyAtlasHaloTexels, hy1 - hy0});
            }
        }
        if (wrapRepeatT) {
            if (srcRect.Y < kDirtyAtlasHaloTexels && srcH > kDirtyAtlasHaloTexels) {
                outPlan.HaloSourceRects.push_back(
                    {hx0, srcH - kDirtyAtlasHaloTexels, hx1 - hx0, kDirtyAtlasHaloTexels});
            }
            if (srcRect.Y + srcRect.H + kDirtyAtlasHaloTexels > srcH && srcH > kDirtyAtlasHaloTexels) {
                outPlan.HaloSourceRects.push_back({hx0, 0U, hx1 - hx0, kDirtyAtlasHaloTexels});
            }
        }
    }

    detail::CoalesceRectsToLimit(outPlan.HaloSourceRects, kDirtyAtlasMaxRects);
    outPlan.UpscaleScissorRects.reserve(outPlan.HaloSourceRects.size());
    for (const DirtyAtlasRect& hr : outPlan.HaloSourceRects) {
        outPlan.UpscaleScissorRects.push_back({
            hr.X * scaleFactor,
            hr.Y * scaleFactor,
            hr.W * scaleFactor,
            hr.H * scaleFactor,
        });
    }
}

// ---- Progressive band-sliced full-atlas refresh planner --------------------
//
// Full-atlas 4x EASU shading on a 1024x1024 -> 4096x4096 dynamic atlas shades
// 16.78M pixels, which exceeds a 16.67 ms frame on both docked (768 MHz) and
// handheld (307-461 MHz) hardware if run in one shot or in 512 Kpx bands.
// Instead, initial seeding populates the target in mip-aligned 2D linear blit
// strips (zero garbage/stale pixels anywhere) and progressive EASU bands
// advance one horizontal strip per frame sized to stay inside the per-frame
// GPU ScaleForce budget (128 Kpx handheld live = 128 bands @ ~2.5 ms; 256 Kpx
// docked live / handheld blackout = 64 bands; 512 Kpx docked blackout = 32
// bands) so 60 FPS scenes stay hitch-free and DRS never drops during refresh.

inline constexpr uint64_t kProgressiveAtlasBandThresholdPixels = 2048ULL * 2048ULL;
inline constexpr uint64_t kProgressiveAtlasBandTargetPixelsDocked = 256ULL * 1024ULL;
inline constexpr uint64_t kProgressiveAtlasBandTargetPixelsHandheld = 128ULL * 1024ULL;
inline constexpr uint64_t kProgressiveAtlasBandTargetPixelsBlackoutDocked = 512ULL * 1024ULL;
inline constexpr uint64_t kProgressiveAtlasBandTargetPixelsBlackoutHandheld = 256ULL * 1024ULL;
inline constexpr uint32_t kProgressiveAtlasMinBands = 2U;
inline constexpr uint32_t kProgressiveAtlasMaxBands = 128U;

[[nodiscard]] constexpr uint32_t ComputeProgressiveAtlasBandCount(uint32_t srcW, uint32_t srcH,
                                                                  uint32_t scaleFactor,
                                                                  bool docked,
                                                                  bool opaqueBlackout = false,
                                                                  uint64_t maxBandPixelsOverride = 0U) noexcept {
    if (srcW == 0U || srcH < kDirtyAtlasTileSize * 2U || scaleFactor == 0U) {
        return 1U;
    }
    const uint64_t dstPixels =
        static_cast<uint64_t>(srcW) * scaleFactor * static_cast<uint64_t>(srcH) * scaleFactor;
    if (dstPixels < kProgressiveAtlasBandThresholdPixels) {
        return 1U;
    }
    uint64_t targetBandPixels =
        opaqueBlackout
            ? (docked ? kProgressiveAtlasBandTargetPixelsBlackoutDocked
                      : kProgressiveAtlasBandTargetPixelsBlackoutHandheld)
            : (docked ? kProgressiveAtlasBandTargetPixelsDocked
                      : kProgressiveAtlasBandTargetPixelsHandheld);
    if (!opaqueBlackout && maxBandPixelsOverride > 0U) {
        targetBandPixels = std::min(targetBandPixels, maxBandPixelsOverride);
    }
    const uint64_t rawBands = (dstPixels + targetBandPixels - 1ULL) / targetBandPixels;
    const uint32_t clamped = static_cast<uint32_t>(
        std::clamp<uint64_t>(rawBands, kProgressiveAtlasMinBands, kProgressiveAtlasMaxBands));
    const uint32_t maxTileBands = srcH / kDirtyAtlasTileSize;
    return std::max<uint32_t>(1U, std::min<uint32_t>(clamped, maxTileBands));
}

inline constexpr uint64_t kProgressiveSeedStripTargetPixels = 2048ULL * 1024ULL;
inline constexpr uint32_t kProgressiveSeedMaxStrips = 8U;

// Slices initial full-atlas dynamic seed blits (e.g. 4096x4096 Mip0..2 = 84 MiB)
// into mip-aligned horizontal strips (~2 MiPx Mip0 = 10.5 MiB with Mip0..2 per
// frame) so course/stage entry never dumps 84 MiB of 2D blit writes into a
// single frame while DynamicSource renders the complete native atlas cleanly.
[[nodiscard]] constexpr uint32_t ComputeProgressiveSeedStripCount(uint32_t srcW, uint32_t srcH,
                                                                  uint32_t scaleFactor) noexcept {
    if (srcW == 0U || srcH < kDirtyAtlasTileSize * 2U || scaleFactor == 0U) {
        return 1U;
    }
    const uint64_t dstPixels =
        static_cast<uint64_t>(srcW) * scaleFactor * static_cast<uint64_t>(srcH) * scaleFactor;
    if (dstPixels <= kProgressiveSeedStripTargetPixels) {
        return 1U;
    }
    const uint64_t rawStrips =
        (dstPixels + kProgressiveSeedStripTargetPixels - 1ULL) / kProgressiveSeedStripTargetPixels;
    uint32_t chosen = static_cast<uint32_t>(
        std::clamp<uint64_t>(rawStrips, 2ULL, static_cast<uint64_t>(kProgressiveSeedMaxStrips)));
    // Keep every strip height dividing srcH evenly and >= 8 texels so Mip 1
    // (dstH/2) and Mip 2 (dstH/4) strip bounds are exact integers with zero seams.
    while (chosen > 1U && ((srcH % chosen) != 0U || (srcH / chosen) < kDirtyAtlasTileSize)) {
        --chosen;
    }
    return std::max<uint32_t>(1U, chosen);
}

struct ProgressiveSeedStrip {
    uint32_t StripIndex = 0U;
    uint32_t StripCount = 1U;
    DirtyAtlasRect SrcRect{};
    DirtyAtlasRect DstRect{};
    bool FinalStrip = true;

    constexpr bool operator==(const ProgressiveSeedStrip&) const noexcept = default;
};

struct ProgressiveAtlasBand {
    uint32_t BandIndex = 0U;
    uint32_t BandCount = 1U;
    DirtyAtlasRect SrcRect{};
    DirtyAtlasRect DstRect{};
    bool NeedsSeedBlit = false; // true only on Band 0 of a multi-band progressive refresh

    constexpr bool operator==(const ProgressiveAtlasBand&) const noexcept = default;
};

struct ProgressiveAtlasRefreshState {
    uint32_t SrcWidth = 0U;
    uint32_t SrcHeight = 0U;
    uint32_t ScaleFactor = 0U;
    uint32_t BandCount = 0U;
    uint32_t NextBand = 0U;
    uint32_t NextSrcX = 0U;
    uint64_t LastBandFrame = ~0ULL;
    uint32_t SeedStripCount = 0U;
    uint32_t NextSeedStrip = 0U;
    uint64_t LastSeedFrame = ~0ULL;

    constexpr void Reset() noexcept {
        SrcWidth = 0U;
        SrcHeight = 0U;
        ScaleFactor = 0U;
        BandCount = 0U;
        NextBand = 0U;
        NextSrcX = 0U;
        LastBandFrame = ~0ULL;
        SeedStripCount = 0U;
        NextSeedStrip = 0U;
        LastSeedFrame = ~0ULL;
    }

    [[nodiscard]] constexpr bool SeedPending() const noexcept {
        return SeedStripCount > 0U && NextSeedStrip < SeedStripCount;
    }

    [[nodiscard]] constexpr bool CanAdvanceSeedOnFrame(uint64_t frame) const noexcept {
        return SeedPending() && LastSeedFrame != frame;
    }

    [[nodiscard]] constexpr uint32_t SeededSrcRows() const noexcept {
        if (!SeedPending() || SeedStripCount == 0U) {
            return SrcHeight;
        }
        return (SrcHeight * NextSeedStrip) / SeedStripCount;
    }

    [[nodiscard]] constexpr uint64_t NextSeedStripDstPixels() const noexcept {
        if (!SeedPending()) {
            return 0ULL;
        }
        const uint32_t k = NextSeedStrip;
        const uint32_t srcY0 = (SrcHeight * k) / SeedStripCount;
        const uint32_t srcY1 = (SrcHeight * (k + 1U)) / SeedStripCount;
        return static_cast<uint64_t>(SrcWidth) * ScaleFactor *
               static_cast<uint64_t>(srcY1 - srcY0) * ScaleFactor;
    }

    [[nodiscard]] constexpr bool Active() const noexcept {
        return SeedPending() || (BandCount > 1U && NextBand < BandCount);
    }

    [[nodiscard]] constexpr bool CanAdvanceOnFrame(uint64_t frame) const noexcept {
        return !SeedPending() && BandCount > 1U && NextBand < BandCount && LastBandFrame != frame;
    }

    [[nodiscard]] static constexpr uint32_t ComputeChunkSrcWidth(uint32_t srcW, uint32_t rowSrcH,
                                                                 uint32_t scaleFactor,
                                                                 uint64_t maxBandDstPixels) noexcept {
        if (maxBandDstPixels == 0U || srcW == 0U || rowSrcH == 0U || scaleFactor == 0U) {
            return srcW;
        }
        const uint64_t rowDstH = static_cast<uint64_t>(rowSrcH) * scaleFactor;
        const uint64_t fullRowDstPx = static_cast<uint64_t>(srcW) * scaleFactor * rowDstH;
        if (fullRowDstPx <= maxBandDstPixels) {
            return srcW;
        }
        const uint64_t tileColDstPx = static_cast<uint64_t>(kDirtyAtlasTileSize) * scaleFactor * rowDstH;
        if (tileColDstPx == 0U) {
            return srcW;
        }
        const uint64_t fitTiles = std::max<uint64_t>(1ULL, maxBandDstPixels / tileColDstPx);
        const uint64_t rawChunkW = std::min<uint64_t>(fitTiles * kDirtyAtlasTileSize, srcW);
        // Snap down to the largest power-of-two multiple of kDirtyAtlasTileSize
        // (e.g. 512, 256, 128, 64, 32, 16, 8) so horizontal sub-chunks align
        // cleanly with 16x16/32x32/64x64 HD sub-tile grids and divide power-of-2
        // atlas widths evenly with zero seam overlap.
        uint32_t pow2Chunk = kDirtyAtlasTileSize;
        while (static_cast<uint64_t>(pow2Chunk) * 2ULL <= rawChunkW) {
            pow2Chunk *= 2U;
        }
        return std::min<uint32_t>(pow2Chunk, srcW);
    }

    [[nodiscard]] constexpr uint64_t NextBandDstPixels(uint64_t maxBandDstPixels = 0U) const noexcept {
        if (SeedPending() || !(BandCount > 1U && NextBand < BandCount)) {
            return 0ULL;
        }
        const uint32_t k = NextBand;
        const uint32_t srcY0 = (SrcHeight * k) / BandCount;
        const uint32_t srcY1 = (SrcHeight * (k + 1U)) / BandCount;
        const uint32_t rowSrcH = srcY1 - srcY0;
        const uint32_t x0 = NextSrcX < SrcWidth ? NextSrcX : 0U;
        const uint32_t remW = SrcWidth - x0;
        const uint32_t chunkW =
            std::min<uint32_t>(remW, ComputeChunkSrcWidth(SrcWidth, rowSrcH, ScaleFactor, maxBandDstPixels));
        return static_cast<uint64_t>(chunkW) * ScaleFactor *
               static_cast<uint64_t>(rowSrcH) * ScaleFactor;
    }

    // Starts a full refresh and returns Band 0 (or the full atlas as a single
    // 1-of-1 band with NeedsSeedBlit=false when below the threshold).
    [[nodiscard]] constexpr ProgressiveAtlasBand Begin(uint32_t srcW, uint32_t srcH, uint32_t scaleFactor,
                                                       bool docked, uint64_t frame,
                                                       bool opaqueBlackout = false) noexcept {
        Reset();
        const uint32_t bands = ComputeProgressiveAtlasBandCount(srcW, srcH, scaleFactor, docked, opaqueBlackout);
        if (bands <= 1U) {
            return {0U, 1U, {0U, 0U, srcW, srcH}, {0U, 0U, srcW * scaleFactor, srcH * scaleFactor}, false};
        }
        SrcWidth = srcW;
        SrcHeight = srcH;
        ScaleFactor = scaleFactor;
        BandCount = bands;
        NextBand = 0U;
        LastBandFrame = ~0ULL;
        ProgressiveAtlasBand out{};
        (void)AdvanceBand(frame, out);
        return out;
    }

    // Starts a multi-band refresh with ONLY the fast 2D seed blit on `frame`
    // (leaving Band 0 queued for the next frame) when another ScaleForce pass
    // already spent the current frame's pixel budget.
    constexpr void BeginDeferredAfterSeed(uint32_t srcW, uint32_t srcH, uint32_t scaleFactor,
                                          uint32_t bands, uint64_t frame) noexcept {
        Reset();
        if (bands <= 1U) {
            return;
        }
        SrcWidth = srcW;
        SrcHeight = srcH;
        ScaleFactor = scaleFactor;
        BandCount = bands;
        NextBand = 0U;
        LastBandFrame = frame;
    }

    // Starts a banded seed-blit + multi-band progressive refresh and returns
    // Seed Strip 0 for `frame`. While SeedPending() remains true, callers bind
    // the already-complete DynamicSource image and advance one strip per frame;
    // once the final seed strip runs, SeedPending() clears and Band 0..N-1
    // progressive xBRZ/sub-tile refresh begins on the following frame.
    [[nodiscard]] constexpr ProgressiveSeedStrip BeginBandedSeed(
        uint32_t srcW, uint32_t srcH, uint32_t scaleFactor, uint32_t bands, uint64_t frame) noexcept {
        Reset();
        const uint32_t strips = ComputeProgressiveSeedStripCount(srcW, srcH, scaleFactor);
        SrcWidth = srcW;
        SrcHeight = srcH;
        ScaleFactor = scaleFactor;
        BandCount = (bands > 1U) ? bands : 0U;
        NextBand = 0U;
        LastBandFrame = frame;
        SeedStripCount = strips;
        NextSeedStrip = 0U;
        LastSeedFrame = ~0ULL;
        ProgressiveSeedStrip strip{};
        (void)AdvanceSeedStrip(frame, strip);
        return strip;
    }

    // Advances one horizontal seed strip (at most once per host frame).
    [[nodiscard]] constexpr bool AdvanceSeedStrip(uint64_t frame, ProgressiveSeedStrip& outStrip) noexcept {
        outStrip = {};
        if (!CanAdvanceSeedOnFrame(frame)) {
            return false;
        }
        const uint32_t k = NextSeedStrip;
        const uint32_t srcY0 = (SrcHeight * k) / SeedStripCount;
        const uint32_t srcY1 = (SrcHeight * (k + 1U)) / SeedStripCount;
        outStrip.StripIndex = k;
        outStrip.StripCount = SeedStripCount;
        outStrip.SrcRect = {0U, srcY0, SrcWidth, srcY1 - srcY0};
        outStrip.DstRect = {0U, srcY0 * ScaleFactor, SrcWidth * ScaleFactor, (srcY1 - srcY0) * ScaleFactor};
        ++NextSeedStrip;
        LastSeedFrame = frame;
        LastBandFrame = frame;
        outStrip.FinalStrip = (NextSeedStrip >= SeedStripCount);
        if (outStrip.FinalStrip) {
            SeedStripCount = 0U;
            NextSeedStrip = 0U;
        }
        return true;
    }

    // Advances to the next horizontal strip or tile-aligned sub-chunk (at most
    // once per host frame unless `allowSameFrame` is explicitly set to skip past
    // an already-empty chunk). When `maxBandDstPixels > 0` and a full-width row
    // exceeds that budget (e.g. a 4096x32 = 128 Kpx band on a paced 64 Kpx /
    // 32 Kpx handheld frame), the row is cleanly split horizontally into
    // 8-texel-aligned chunks without changing BandCount or introducing seams.
    // Returns false when inactive, still seeding, or already advanced on `frame`.
    [[nodiscard]] constexpr bool AdvanceBand(uint64_t frame, ProgressiveAtlasBand& outBand,
                                             bool allowSameFrame = false,
                                             uint64_t maxBandDstPixels = 0U) noexcept {
        outBand = {};
        if (SeedPending() || !(BandCount > 1U && NextBand < BandCount) ||
            (!allowSameFrame && LastBandFrame == frame)) {
            return false;
        }
        const uint32_t k = NextBand;
        const uint32_t srcY0 = (SrcHeight * k) / BandCount;
        const uint32_t srcY1 = (SrcHeight * (k + 1U)) / BandCount;
        const uint32_t rowSrcH = srcY1 - srcY0;
        const uint32_t x0 = NextSrcX < SrcWidth ? NextSrcX : 0U;
        const uint32_t remW = SrcWidth - x0;
        const uint32_t chunkW =
            std::min<uint32_t>(remW, ComputeChunkSrcWidth(SrcWidth, rowSrcH, ScaleFactor, maxBandDstPixels));
        outBand.BandIndex = k;
        outBand.BandCount = BandCount;
        outBand.SrcRect = {x0, srcY0, chunkW, rowSrcH};
        outBand.DstRect = {x0 * ScaleFactor, srcY0 * ScaleFactor, chunkW * ScaleFactor, rowSrcH * ScaleFactor};
        outBand.NeedsSeedBlit = (k == 0U && x0 == 0U);
        LastBandFrame = frame;
        if (x0 + chunkW < SrcWidth) {
            NextSrcX = x0 + chunkW;
        } else {
            NextSrcX = 0U;
            ++NextBand;
            if (NextBand >= BandCount) {
                BandCount = 0U;
                NextBand = 0U;
            }
        }
        return true;
    }
};

// Computes the conservative halo-inclusive destination pixel area shaded by
// xBRZ for a list of dirty source rectangles (matching the +/- haloSrcTexels
// expansion applied when building GPU scissor rects).
[[nodiscard]] inline uint64_t ComputeDynamicDirtyXbrzHaloDstPixels(std::span<const DirtyAtlasRect> srcRects,
                                                                   uint32_t scaleFactor,
                                                                   uint32_t haloSrcTexels = 0U) noexcept {
    if (srcRects.empty() || scaleFactor == 0U) {
        return 0U;
    }
    const uint64_t scaleSq = static_cast<uint64_t>(scaleFactor) * static_cast<uint64_t>(scaleFactor);
    const uint64_t haloPad = static_cast<uint64_t>(haloSrcTexels) * 2ULL;
    uint64_t total = 0U;
    for (const DirtyAtlasRect& r : srcRects) {
        if (r.Empty()) {
            continue;
        }
        total += (static_cast<uint64_t>(r.W) + haloPad) * (static_cast<uint64_t>(r.H) + haloPad) * scaleSq;
    }
    return total;
}

// Partitions tile-aligned dirty source rectangles into an immediate xBRZ set
// bounded by `maxXbrzDstPixels` and an overflow set that can be updated
// immediately via a fast 2D linear blit on Frame N (zero stale/flickering
// animation frames) and upgraded to crisp xBRZ on subsequent frame(s).
// Single rects larger than `maxXbrzDstPixels` are split cleanly along 8x8 tile
// boundaries (row-first, then column-wise) with zero dropped or duplicated area.
// When `haloSrcTexels > 0`, charges conservative (W + 2*halo) * (H + 2*halo)
// shaded destination pixels so scattered small tiles cannot expand 1.6-2.25x
// past the GPU pixel cap after scissor halo expansion.
inline void PartitionDynamicDirtyXbrzRects(std::span<const DirtyAtlasRect> srcRects, uint32_t scaleFactor,
                                           uint64_t maxXbrzDstPixels,
                                           std::vector<DirtyAtlasRect>& outImmediateSrcRects,
                                           std::vector<DirtyAtlasRect>& outDeferredSrcRects,
                                           uint32_t haloSrcTexels = 0U) {
    outImmediateSrcRects.clear();
    outDeferredSrcRects.clear();
    if (srcRects.empty() || scaleFactor == 0U) {
        return;
    }
    const uint64_t scaleSq = static_cast<uint64_t>(scaleFactor) * static_cast<uint64_t>(scaleFactor);
    const uint64_t haloPad = static_cast<uint64_t>(haloSrcTexels) * 2ULL;
    const auto rectShadedDstPx = [scaleSq, haloPad](uint32_t w, uint32_t h) noexcept -> uint64_t {
        return (static_cast<uint64_t>(w) + haloPad) * (static_cast<uint64_t>(h) + haloPad) * scaleSq;
    };
    uint64_t remainingDstPx = maxXbrzDstPixels;
    for (const DirtyAtlasRect& r : srcRects) {
        if (r.Empty()) {
            continue;
        }
        const uint64_t rectDstPx = rectShadedDstPx(r.W, r.H);
        if (remainingDstPx == ~0ULL || rectDstPx <= remainingDstPx) {
            outImmediateSrcRects.push_back(r);
            if (remainingDstPx != ~0ULL) {
                remainingDstPx -= rectDstPx;
            }
            continue;
        }
        if (remainingDstPx == 0U) {
            outDeferredSrcRects.push_back(r);
            continue;
        }
        const uint32_t tileStep =
            ((r.W % kDirtyAtlasTileSize) == 0U && (r.H % kDirtyAtlasTileSize) == 0U)
                ? kDirtyAtlasTileSize
                : 1U;
        const uint64_t rowHaloWidthDst = (static_cast<uint64_t>(r.W) + haloPad) * scaleSq;
        if (rowHaloWidthDst > 0U) {
            const uint64_t maxSrcHWithHalo = remainingDstPx / rowHaloWidthDst;
            if (maxSrcHWithHalo > haloPad) {
                const uint32_t fitStrips = static_cast<uint32_t>(
                    std::min<uint64_t>((maxSrcHWithHalo - haloPad) / tileStep, r.H / tileStep));
                const uint32_t takeH = fitStrips * tileStep;
                if (takeH > 0U && takeH < r.H) {
                    const DirtyAtlasRect head{r.X, r.Y, r.W, takeH};
                    const uint64_t headPx = rectShadedDstPx(head.W, head.H);
                    if (headPx <= remainingDstPx) {
                        outImmediateSrcRects.push_back(head);
                        remainingDstPx -= headPx;
                        outDeferredSrcRects.push_back({r.X, r.Y + takeH, r.W, r.H - takeH});
                        continue;
                    }
                }
            }
        }
        const uint32_t stripH = std::min<uint32_t>(r.H, tileStep);
        const uint64_t stripHaloHeightDst = (static_cast<uint64_t>(stripH) + haloPad) * scaleSq;
        if (stripHaloHeightDst > 0U) {
            const uint64_t maxSrcWWithHalo = remainingDstPx / stripHaloHeightDst;
            if (maxSrcWWithHalo > haloPad) {
                const uint32_t fitCols = static_cast<uint32_t>(
                    std::min<uint64_t>((maxSrcWWithHalo - haloPad) / tileStep, r.W / tileStep));
                const uint32_t takeW = fitCols * tileStep;
                if (takeW > 0U && takeW < r.W) {
                    const DirtyAtlasRect head{r.X, r.Y, takeW, stripH};
                    const uint64_t headPx = rectShadedDstPx(head.W, head.H);
                    if (headPx <= remainingDstPx) {
                        outImmediateSrcRects.push_back(head);
                        remainingDstPx -= headPx;
                        outDeferredSrcRects.push_back({r.X + takeW, r.Y, r.W - takeW, stripH});
                        if (r.H > stripH) {
                            outDeferredSrcRects.push_back({r.X, r.Y + stripH, r.W, r.H - stripH});
                        }
                        continue;
                    }
                }
            }
        }
        outDeferredSrcRects.push_back(r);
    }
}

// Appends deferred xBRZ source rects and coalesces overlaps while keeping the
// pending queue bounded to `kDirtyAtlasMaxRects`.
inline void MergeDeferredDirtyXbrzRects(std::vector<DirtyAtlasRect>& deferred,
                                        std::span<const DirtyAtlasRect> addRects) {
    if (addRects.empty()) {
        return;
    }
    deferred.reserve(deferred.size() + addRects.size());
    for (const DirtyAtlasRect& r : addRects) {
        if (!r.Empty()) {
            deferred.push_back(r);
        }
    }
    if (deferred.size() > 1U) {
        detail::CoalesceRectsToLimit(deferred, kDirtyAtlasMaxRects);
    }
}

// Conservatively trims 8x8 tile spans inside `inputSrcRects` whose entire 3x3
// tile neighborhood (8 texels in every direction >> 2-texel EASU tap radius)
// consists of all-zero raw blocks. Preserves bit-identical output against the
// linear-seeded target while skipping empty/transparent atlas bands and runs.
inline void BuildNonZeroProgressiveBandSourceRects(uint8_t nativeFormat, uint32_t srcW, uint32_t srcH,
                                                   std::span<const uint8_t> atlasRawBytes,
                                                   std::span<const DirtyAtlasRect> inputSrcRects,
                                                   std::vector<DirtyAtlasRect>& outNonZeroSrcRects,
                                                   bool wrapRepeatS = false,
                                                   bool wrapRepeatT = false) {
    outNonZeroSrcRects.clear();
    if (inputSrcRects.empty()) {
        return;
    }
    const uint32_t tileBytes = DirtyTileBytesPer8x8Block(nativeFormat);
    const size_t expectedBytes = DirtyTileBaseLevelBytes(nativeFormat, srcW, srcH);
    if (tileBytes == 0U || expectedBytes == 0U || atlasRawBytes.size() < expectedBytes) {
        outNonZeroSrcRects.assign(inputSrcRects.begin(), inputSrcRects.end());
        return;
    }
    const uint32_t tilesX = srcW / kDirtyAtlasTileSize;
    const uint32_t tilesY = srcH / kDirtyAtlasTileSize;
    const uint8_t* const base = atlasRawBytes.data();
    const auto tileNonZero = [&](uint32_t tx, uint32_t ty) noexcept -> bool {
        const size_t off = (static_cast<size_t>(ty) * tilesX + tx) * tileBytes;
        return !IsDirtyAtlasTileAllZero(base + off, tileBytes);
    };
    const auto neighborTile = [](uint32_t coord, int32_t delta, uint32_t limit, bool wrap) noexcept -> uint32_t {
        if (delta < 0) {
            return coord > 0U ? (coord - 1U) : (wrap ? (limit - 1U) : 0U);
        }
        if (delta > 0) {
            return (coord + 1U < limit) ? (coord + 1U) : (wrap ? 0U : (limit - 1U));
        }
        return coord;
    };

    std::vector<DirtyAtlasRect> tileRects;
    tileRects.reserve(kDirtyAtlasMaxRects * 2U);
    for (const DirtyAtlasRect& r : inputSrcRects) {
        if (r.Empty()) {
            continue;
        }
        if ((r.X % kDirtyAtlasTileSize) != 0U || (r.Y % kDirtyAtlasTileSize) != 0U ||
            (r.W % kDirtyAtlasTileSize) != 0U || (r.H % kDirtyAtlasTileSize) != 0U ||
            r.X + r.W > srcW || r.Y + r.H > srcH) {
            outNonZeroSrcRects.push_back(r);
            continue;
        }
        const uint32_t tx0 = r.X / kDirtyAtlasTileSize;
        const uint32_t ty0 = r.Y / kDirtyAtlasTileSize;
        const uint32_t tx1 = tx0 + r.W / kDirtyAtlasTileSize;
        const uint32_t ty1 = ty0 + r.H / kDirtyAtlasTileSize;
        for (uint32_t ty = ty0; ty < ty1; ++ty) {
            const uint32_t tyPrev = neighborTile(ty, -1, tilesY, wrapRepeatT);
            const uint32_t tyNext = neighborTile(ty, +1, tilesY, wrapRepeatT);
            auto colActive = [&](uint32_t cx) noexcept -> bool {
                return tileNonZero(cx, ty) ||
                       (tyPrev != ty && tileNonZero(cx, tyPrev)) ||
                       (tyNext != ty && tileNonZero(cx, tyNext));
            };
            uint32_t tx = tx0;
            while (tx < tx1) {
                const uint32_t txL = neighborTile(tx, -1, tilesX, wrapRepeatS);
                const uint32_t txR = neighborTile(tx, +1, tilesX, wrapRepeatS);
                const bool active = colActive(tx) ||
                                    (txL != tx && colActive(txL)) ||
                                    (txR != tx && colActive(txR));
                if (!active) {
                    ++tx;
                    continue;
                }
                const uint32_t runStart = tx;
                ++tx;
                while (tx < tx1) {
                    const uint32_t nxL = neighborTile(tx, -1, tilesX, wrapRepeatS);
                    const uint32_t nxR = neighborTile(tx, +1, tilesX, wrapRepeatS);
                    const bool nextActive = colActive(tx) ||
                                            (nxL != tx && colActive(nxL)) ||
                                            (nxR != tx && colActive(nxR));
                    if (!nextActive) {
                        break;
                    }
                    ++tx;
                }
                const uint32_t runWidth = tx - runStart;
                bool mergedUp = false;
                for (size_t idx = tileRects.size(); idx > 0U; --idx) {
                    DirtyAtlasRect& prev = tileRects[idx - 1U];
                    if (prev.Y + prev.H < ty) {
                        break;
                    }
                    if (prev.Y + prev.H == ty && prev.X == runStart && prev.W == runWidth) {
                        ++prev.H;
                        mergedUp = true;
                        break;
                    }
                }
                if (!mergedUp) {
                    tileRects.push_back({runStart, ty, runWidth, 1U});
                }
            }
        }
    }
    if (!tileRects.empty()) {
        detail::CoalesceRectsToLimit(tileRects, kDirtyAtlasMaxRects);
        outNonZeroSrcRects.reserve(outNonZeroSrcRects.size() + tileRects.size());
        for (const DirtyAtlasRect& tr : tileRects) {
            outNonZeroSrcRects.push_back({
                tr.X * kDirtyAtlasTileSize,
                tr.Y * kDirtyAtlasTileSize,
                tr.W * kDirtyAtlasTileSize,
                tr.H * kDirtyAtlasTileSize,
            });
        }
    }
}

    // Dirty-rect hardware 2D linear downsample rects for Mip0..2 on 4x dynamic
    // atlases. Expands the dirty Mip-0 rect by 4 px (>= 2 Mip-1 texels, >= 1
    // Mip-2 texel) and aligns outward to 4-px boundaries clamped to [0, dstW]
    // x [0, dstH] so Mip 0 -> Mip 1 and Mip 1 -> Mip 2 blits have exact 2:1
    // integer bounds with zero seam bleed across dirty tile boundaries.
    struct ScaleForceMipDownsampleRects {
        DirtyAtlasRect Mip0{};
        DirtyAtlasRect Mip1{};
        DirtyAtlasRect Mip2{};

        [[nodiscard]] constexpr bool Empty() const noexcept {
            return Mip0.Empty() || Mip1.Empty() || Mip2.Empty();
        }
        constexpr bool operator==(const ScaleForceMipDownsampleRects&) const noexcept = default;
    };

    [[nodiscard]] constexpr ScaleForceMipDownsampleRects ComputeScaleForceMipDownsampleRects(
        const DirtyAtlasRect& dirtyMip0, uint32_t dstW, uint32_t dstH) noexcept {
        if (dirtyMip0.Empty() || dstW < 4U || dstH < 4U || (dstW & 3U) != 0U || (dstH & 3U) != 0U) {
            return {};
        }
        const uint32_t clampedX0 = std::min(dirtyMip0.X, dstW);
        const uint32_t clampedY0 = std::min(dirtyMip0.Y, dstH);
        const uint64_t endX64 = static_cast<uint64_t>(dirtyMip0.X) + static_cast<uint64_t>(dirtyMip0.W);
        const uint64_t endY64 = static_cast<uint64_t>(dirtyMip0.Y) + static_cast<uint64_t>(dirtyMip0.H);
        const uint32_t clampedX1 = static_cast<uint32_t>(std::min<uint64_t>(endX64, static_cast<uint64_t>(dstW)));
        const uint32_t clampedY1 = static_cast<uint32_t>(std::min<uint64_t>(endY64, static_cast<uint64_t>(dstH)));
        if (clampedX1 <= clampedX0 || clampedY1 <= clampedY0) {
            return {};
        }
        const uint32_t x0 = (clampedX0 > 4U) ? ((clampedX0 - 4U) & ~3U) : 0U;
        const uint32_t y0 = (clampedY0 > 4U) ? ((clampedY0 - 4U) & ~3U) : 0U;
        const uint32_t x1 = static_cast<uint32_t>(
            std::min<uint64_t>(static_cast<uint64_t>(dstW), (static_cast<uint64_t>(clampedX1) + 7ULL) & ~3ULL));
        const uint32_t y1 = static_cast<uint32_t>(
            std::min<uint64_t>(static_cast<uint64_t>(dstH), (static_cast<uint64_t>(clampedY1) + 7ULL) & ~3ULL));
        if (x1 <= x0 || y1 <= y0) {
            return {};
        }
        const uint32_t w0 = x1 - x0;
        const uint32_t h0 = y1 - y0;
        return {
            {x0, y0, w0, h0},
            {x0 >> 1U, y0 >> 1U, w0 >> 1U, h0 >> 1U},
            {x0 >> 2U, y0 >> 2U, w0 >> 2U, h0 >> 2U},
        };
    }

// ---- Title-agnostic sub-tile HD texture-pack compositing API --------------

#define STARBOARD_HAS_SUBTILE_FALLBACK_RECOLOR 1

struct DynamicAtlasSubTileReplacement {
    uint32_t AtlasWidth = 0U;        // e.g. 1024
    uint32_t AtlasHeight = 0U;       // e.g. 1024
    uint8_t AtlasFormat = 0U;        // e.g. 13 (ETC1A4)
    uint16_t CellX = 0U;             // destination cell top-left in source texels (multiple of 8)
    uint16_t CellY = 0U;
    uint16_t CellW = 0U;             // destination cell size in source texels (multiple of 8)
    uint16_t CellH = 0U;
    uint64_t RawTileHash = 0U;       // 64-bit FNV-1a of the cell's raw 8x8 PICA blocks in row-major tile order
    uint32_t PackSourceWidth = 0U;   // native texture key width in AzaharTexturePackRuntime
    uint32_t PackSourceHeight = 0U;  // native texture key height in AzaharTexturePackRuntime
    uint8_t PackSourceFormat = 0U;   // native texture key format
    uint64_t PackSourceHash = 0U;    // Azahar texture pack hash of the source sprite/tile sheet
    uint16_t PackSrcX = 0U;          // crop top-left in native (PackSourceWidth x PackSourceHeight) coordinates
    uint16_t PackSrcY = 0U;
    uint16_t PackSrcW = 0U;          // crop size in native coordinates (scaled automatically to decoded PNG size)
    uint16_t PackSrcH = 0U;
    // Optional title-agnostic fallback pack source + HSV recolor transform
    // applied ONLY when PackSourceHash has no dedicated pack replacement (e.g.
    // palette-variant animated strips that share bit-exact alpha/geometry with
    // an installed HD pack sheet).
    uint64_t FallbackPackSourceHash = 0U;
    float FallbackHueShiftDeg = 0.0F;
    float FallbackSatScale = 1.0F;
    float FallbackValScale = 1.0F;

    constexpr bool operator==(const DynamicAtlasSubTileReplacement&) const noexcept = default;
};

// In-place HSV recolor transform for RGBA8 sub-tile pack images. Preserves
// alpha bit-for-bit and leaves neutral white/gray highlights unshifted when
// saturation is near zero.
inline void ApplySubTileHsvRecolorRgba8(std::span<uint8_t> rgba8,
                                        float hueShiftDeg,
                                        float satScale,
                                        float valScale) noexcept {
    if (rgba8.size() < 4U) {
        return;
    }
    const bool identity = (std::fabs(hueShiftDeg) < 1.0e-4F) &&
                          (std::fabs(satScale - 1.0F) < 1.0e-4F) &&
                          (std::fabs(valScale - 1.0F) < 1.0e-4F);
    if (identity) {
        return;
    }
    const float dh = std::fmod(hueShiftDeg / 360.0F, 1.0F);
    const float sMul = std::max(0.0F, satScale);
    const float vMul = std::max(0.0F, valScale);
    const size_t count = rgba8.size() & ~size_t{3U};
    for (size_t i = 0U; i < count; i += 4U) {
        if (rgba8[i + 3U] == 0U) {
            continue;
        }
        const float r = static_cast<float>(rgba8[i + 0U]) * (1.0F / 255.0F);
        const float g = static_cast<float>(rgba8[i + 1U]) * (1.0F / 255.0F);
        const float b = static_cast<float>(rgba8[i + 2U]) * (1.0F / 255.0F);
        const float cMax = std::max(r, std::max(g, b));
        const float cMin = std::min(r, std::min(g, b));
        const float delta = cMax - cMin;

        float h = 0.0F;
        if (delta > 1.0e-6F) {
            if (cMax == r) {
                h = (g - b) / delta;
                if (h < 0.0F) h += 6.0F;
            } else if (cMax == g) {
                h = ((b - r) / delta) + 2.0F;
            } else {
                h = ((r - g) / delta) + 4.0F;
            }
            h *= (1.0F / 6.0F);
        }
        const float s = (cMax > 1.0e-6F) ? (delta / cMax) : 0.0F;
        const float v = cMax;

        float outH = h + dh;
        outH -= std::floor(outH);
        const float outS = std::clamp(s * sMul, 0.0F, 1.0F);
        const float outV = std::clamp(v * vMul, 0.0F, 1.0F);

        float nr = outV;
        float ng = outV;
        float nb = outV;
        if (outS > 1.0e-6F) {
            const float sector = outH * 6.0F;
            const int idx = static_cast<int>(std::floor(sector)) % 6;
            const float frac = sector - std::floor(sector);
            const float p = outV * (1.0F - outS);
            const float q = outV * (1.0F - outS * frac);
            const float t = outV * (1.0F - outS * (1.0F - frac));
            switch (idx) {
                case 0: nr = outV; ng = t;    nb = p;    break;
                case 1: nr = q;    ng = outV; nb = p;    break;
                case 2: nr = p;    ng = outV; nb = t;    break;
                case 3: nr = p;    ng = q;    nb = outV; break;
                case 4: nr = t;    ng = p;    nb = outV; break;
                default: nr = outV; ng = p;   nb = q;    break;
            }
        }
        rgba8[i + 0U] = static_cast<uint8_t>(std::clamp(std::lround(nr * 255.0F), 0L, 255L));
        rgba8[i + 1U] = static_cast<uint8_t>(std::clamp(std::lround(ng * 255.0F), 0L, 255L));
        rgba8[i + 2U] = static_cast<uint8_t>(std::clamp(std::lround(nb * 255.0F), 0L, 255L));
    }
}

inline constexpr uint64_t kSubTileFnv1aOffset = 14695981039346656037ULL;
inline constexpr uint64_t kSubTileFnv1aPrime = 1099511628211ULL;

namespace subtile_hash_detail {

inline constexpr uint64_t kMixPrime1 = 0x9E3779B185EBCA87ULL;
inline constexpr uint64_t kMixPrime2 = 0xC2B2AE3D27D4EB4FULL;
inline constexpr uint64_t kMixPrime3 = 0x165667B19E3779F9ULL;
inline constexpr uint64_t kMixPrime4 = 0x85EBCA77C2B2AE63ULL;

// 4-lane 64-bit word-at-a-time block hasher (32 bytes/iter). All supported
// 8x8 PICA tile block sizes are multiples of 32 bytes (32/64/128/256 B), so
// row-by-row streaming in HashSubTileRawBlocks feeds the exact same 32-byte
// sequence as HashRawTileBlockBytes on contiguous tile blocks while running
// ~30-50x faster than byte-by-byte FNV-1a on ARM64.
struct FastBlockHasher {
    uint64_t H0 = kSubTileFnv1aOffset ^ kMixPrime1;
    uint64_t H1 = kSubTileFnv1aOffset ^ kMixPrime2;
    uint64_t H2 = kSubTileFnv1aOffset ^ kMixPrime3;
    uint64_t H3 = kSubTileFnv1aOffset ^ kMixPrime4;
    uint64_t TotalBytes = 0U;

    inline void FeedAligned32(const uint8_t* ptr, size_t byteCount) noexcept {
        TotalBytes += byteCount;
        const uint8_t* const end = ptr + byteCount;
        while (ptr < end) {
            uint64_t w0 = 0U;
            uint64_t w1 = 0U;
            uint64_t w2 = 0U;
            uint64_t w3 = 0U;
            std::memcpy(&w0, ptr + 0U, sizeof(w0));
            std::memcpy(&w1, ptr + 8U, sizeof(w1));
            std::memcpy(&w2, ptr + 16U, sizeof(w2));
            std::memcpy(&w3, ptr + 24U, sizeof(w3));
            H0 = (H0 ^ (w0 * kMixPrime2)) * kMixPrime1;
            H1 = (H1 ^ (w1 * kMixPrime3)) * kMixPrime2;
            H2 = (H2 ^ (w2 * kMixPrime4)) * kMixPrime3;
            H3 = (H3 ^ (w3 * kMixPrime1)) * kMixPrime4;
            ptr += 32U;
        }
    }

    inline void FeedTail(const uint8_t* ptr, size_t byteCount) noexcept {
        TotalBytes += byteCount;
        for (size_t i = 0U; i < byteCount; ++i) {
            H0 ^= static_cast<uint64_t>(ptr[i]);
            H0 *= kSubTileFnv1aPrime;
        }
    }

    [[nodiscard]] inline uint64_t Finalize() const noexcept {
        uint64_t h = H0 ^ ((H1 << 13U) | (H1 >> 51U)) ^ ((H2 << 29U) | (H2 >> 35U)) ^
                     ((H3 << 47U) | (H3 >> 17U)) ^ (TotalBytes * kMixPrime1);
        h ^= h >> 33U;
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= h >> 33U;
        h *= 0xC4CEB9FE1A85EC53ULL;
        h ^= h >> 33U;
        return h == 0U ? 1ULL : h;
    }
};

} // namespace subtile_hash_detail

// Deterministic 64-bit hash over a contiguous sequence of raw 8x8 PICA tile
// blocks in row-major tile order. Title hooks extracting a sub-tile directly
// from a RomFS sheet hash the exact same byte sequence as HashSubTileRawBlocks.
// Never returns 0 for non-empty input (0 is reserved for invalid/unset).
[[nodiscard]] inline uint64_t HashRawTileBlockBytes(std::span<const uint8_t> contiguousTileBlocks) noexcept {
    if (contiguousTileBlocks.empty()) {
        return 0U;
    }
    subtile_hash_detail::FastBlockHasher hasher{};
    const size_t alignedBytes = contiguousTileBlocks.size() & ~static_cast<size_t>(31U);
    if (alignedBytes != 0U) {
        hasher.FeedAligned32(contiguousTileBlocks.data(), alignedBytes);
    }
    if (alignedBytes < contiguousTileBlocks.size()) {
        hasher.FeedTail(contiguousTileBlocks.data() + alignedBytes, contiguousTileBlocks.size() - alignedBytes);
    }
    return hasher.Finalize();
}

// Deterministic 64-bit hash of the raw 8x8 PICA blocks inside
// [cellX..cellX+cellW, cellY..cellY+cellH) of a native atlas buffer, visited
// in row-major 8x8 tile order (ty ascending, tx ascending).
[[nodiscard]] inline uint64_t HashSubTileRawBlocks(std::span<const uint8_t> atlasRawBytes, uint32_t atlasWidth,
                                                   uint32_t atlasHeight, uint8_t atlasFormat, uint16_t cellX,
                                                   uint16_t cellY, uint16_t cellW, uint16_t cellH) noexcept {
    const uint32_t tileBytes = DirtyTileBytesPer8x8Block(atlasFormat);
    const size_t expectedBytes = DirtyTileBaseLevelBytes(atlasFormat, atlasWidth, atlasHeight);
    if (tileBytes == 0U || expectedBytes == 0U || atlasRawBytes.size() < expectedBytes || cellW == 0U || cellH == 0U ||
        (cellX % kDirtyAtlasTileSize) != 0U || (cellY % kDirtyAtlasTileSize) != 0U ||
        (cellW % kDirtyAtlasTileSize) != 0U || (cellH % kDirtyAtlasTileSize) != 0U ||
        static_cast<uint32_t>(cellX) + cellW > atlasWidth || static_cast<uint32_t>(cellY) + cellH > atlasHeight) {
        return 0U;
    }
    const uint32_t tilesX = atlasWidth / kDirtyAtlasTileSize;
    const uint32_t tx0 = cellX / kDirtyAtlasTileSize;
    const uint32_t ty0 = cellY / kDirtyAtlasTileSize;
    const uint32_t tw = cellW / kDirtyAtlasTileSize;
    const uint32_t th = cellH / kDirtyAtlasTileSize;
    const size_t rowSpanBytes = static_cast<size_t>(tw) * tileBytes;
    const uint8_t* const base = atlasRawBytes.data();
    subtile_hash_detail::FastBlockHasher hasher{};
    for (uint32_t dy = 0U; dy < th; ++dy) {
        const uint8_t* const rowPtr = base + (static_cast<size_t>(ty0 + dy) * tilesX + tx0) * tileBytes;
        hasher.FeedAligned32(rowPtr, rowSpanBytes);
    }
    return hasher.Finalize();
}

struct SubTileBlitPlan {
    DirtyAtlasRect SrcRect{};
    DirtyAtlasRect DstRect{};
    bool UseLinearFilter = false;

    constexpr bool operator==(const SubTileBlitPlan&) const noexcept = default;
};

// Returns true when a decoded sub-tile pack PNG carries strictly more detail
// than native resolution (or targetScale == 1). Rejecting <= 1x de-artifacted
// pack sheets when targetScale > 1 prevents bilinear-stretched 1x blits from
// overwriting crisp 2x/4x xBRZ Freescale tiles in the dynamic atlas.
[[nodiscard]] constexpr bool IsSubTilePackResolutionEligible(uint32_t packActualW, uint32_t packActualH,
                                                             uint32_t packSourceW, uint32_t packSourceH,
                                                             uint32_t targetScale) noexcept {
    if (packActualW == 0U || packActualH == 0U || packSourceW == 0U || packSourceH == 0U || targetScale == 0U) {
        return false;
    }
    if (targetScale > 1U && packActualW <= packSourceW && packActualH <= packSourceH) {
        return false;
    }
    return true;
}

// Maps a matched DynamicAtlasSubTileReplacement rule from native pack coords
// into actual decoded HD pack PNG pixels and upscaled target atlas pixels.
[[nodiscard]] constexpr bool ComputeSubTileBlitPlan(const DynamicAtlasSubTileReplacement& rule, uint32_t packActualW,
                                                    uint32_t packActualH, uint32_t targetScale, uint32_t targetDstW,
                                                    uint32_t targetDstH, SubTileBlitPlan& out) noexcept {
    out = {};
    if (rule.AtlasWidth == 0U || rule.AtlasHeight == 0U || rule.CellW == 0U || rule.CellH == 0U ||
        rule.PackSrcW == 0U || rule.PackSrcH == 0U ||
        !IsSubTilePackResolutionEligible(packActualW, packActualH, rule.PackSourceWidth, rule.PackSourceHeight,
                                         targetScale)) {
        return false;
    }
    if (static_cast<uint32_t>(rule.CellX) + rule.CellW > rule.AtlasWidth ||
        static_cast<uint32_t>(rule.CellY) + rule.CellH > rule.AtlasHeight ||
        static_cast<uint32_t>(rule.PackSrcX) + rule.PackSrcW > rule.PackSourceWidth ||
        static_cast<uint32_t>(rule.PackSrcY) + rule.PackSrcH > rule.PackSourceHeight) {
        return false;
    }
    const uint64_t sx0 = (static_cast<uint64_t>(rule.PackSrcX) * packActualW) / rule.PackSourceWidth;
    const uint64_t sy0 = (static_cast<uint64_t>(rule.PackSrcY) * packActualH) / rule.PackSourceHeight;
    const uint64_t sx1 =
        (static_cast<uint64_t>(rule.PackSrcX + rule.PackSrcW) * packActualW) / rule.PackSourceWidth;
    const uint64_t sy1 =
        (static_cast<uint64_t>(rule.PackSrcY + rule.PackSrcH) * packActualH) / rule.PackSourceHeight;
    const uint64_t dx = static_cast<uint64_t>(rule.CellX) * targetScale;
    const uint64_t dy = static_cast<uint64_t>(rule.CellY) * targetScale;
    const uint64_t dw = static_cast<uint64_t>(rule.CellW) * targetScale;
    const uint64_t dh = static_cast<uint64_t>(rule.CellH) * targetScale;
    if (sx1 <= sx0 || sy1 <= sy0 || sx1 > packActualW || sy1 > packActualH ||
        dx + dw > targetDstW || dy + dh > targetDstH) {
        return false;
    }
    const uint32_t sw = static_cast<uint32_t>(sx1 - sx0);
    const uint32_t sh = static_cast<uint32_t>(sy1 - sy0);
    out.SrcRect = {static_cast<uint32_t>(sx0), static_cast<uint32_t>(sy0), sw, sh};
    out.DstRect = {static_cast<uint32_t>(dx), static_cast<uint32_t>(dy), static_cast<uint32_t>(dw),
                   static_cast<uint32_t>(dh)};
    out.UseLinearFilter = (sw != out.DstRect.W || sh != out.DstRect.H);
    return true;
}

// Clips a computed SubTileBlitPlan to the intersection of the rule's atlas cell
// and `clipSrcRect` (in native source texels) when the pack image maps at exact
// integer pixels per native texel. Prevents progressive band ticks and 2-texel
// halo overlaps from re-blitting entire 512x512 quadrants or wide static bands.
[[nodiscard]] constexpr bool ClipSubTileBlitPlanToSourceRect(
    const DynamicAtlasSubTileReplacement& rule, uint32_t packActualW, uint32_t packActualH,
    uint32_t targetScale, const DirtyAtlasRect& clipSrcRect, const SubTileBlitPlan& fullPlan,
    SubTileBlitPlan& outClipped) noexcept {
    outClipped = {};
    const DirtyAtlasRect cellRect{rule.CellX, rule.CellY, rule.CellW, rule.CellH};
    if (!cellRect.Intersects(clipSrcRect)) {
        return false;
    }
    const uint32_t ix0 = std::max(cellRect.X, clipSrcRect.X);
    const uint32_t iy0 = std::max(cellRect.Y, clipSrcRect.Y);
    const uint32_t ix1 = std::min(cellRect.X + cellRect.W, clipSrcRect.X + clipSrcRect.W);
    const uint32_t iy1 = std::min(cellRect.Y + cellRect.H, clipSrcRect.Y + clipSrcRect.H);
    if (ix1 <= ix0 || iy1 <= iy0) {
        return false;
    }
    if (ix0 == cellRect.X && iy0 == cellRect.Y && ix1 == cellRect.X + cellRect.W &&
        iy1 == cellRect.Y + cellRect.H) {
        outClipped = fullPlan;
        return true;
    }
    if (rule.CellW != rule.PackSrcW || rule.CellH != rule.PackSrcH ||
        rule.PackSourceWidth == 0U || rule.PackSourceHeight == 0U ||
        (packActualW % rule.PackSourceWidth) != 0U || (packActualH % rule.PackSourceHeight) != 0U) {
        outClipped = fullPlan;
        return true;
    }
    const uint32_t packScaleX = packActualW / rule.PackSourceWidth;
    const uint32_t packScaleY = packActualH / rule.PackSourceHeight;
    const uint32_t relX = ix0 - cellRect.X;
    const uint32_t relY = iy0 - cellRect.Y;
    const uint32_t relW = ix1 - ix0;
    const uint32_t relH = iy1 - iy0;
    outClipped.SrcRect = {
        fullPlan.SrcRect.X + relX * packScaleX,
        fullPlan.SrcRect.Y + relY * packScaleY,
        relW * packScaleX,
        relH * packScaleY,
    };
    outClipped.DstRect = {
        ix0 * targetScale,
        iy0 * targetScale,
        relW * targetScale,
        relH * targetScale,
    };
    outClipped.UseLinearFilter =
        (outClipped.SrcRect.W != outClipped.DstRect.W || outClipped.SrcRect.H != outClipped.DstRect.H);
    return true;
}

// Fast grouped cell index over DynamicAtlasSubTileReplacement rules.
// Computes HashSubTileRawBlocks at most ONCE per unique touched cell rect even
// when dozens of animation frames share the same (CellX, CellY, CellW, CellH).
class DynamicAtlasSubTileIndex {
  public:
    void Build(std::span<const DynamicAtlasSubTileReplacement> rules) {
        mRules.clear();
        mAtlases.clear();
        if (rules.empty()) {
            return;
        }
        mRules.reserve(rules.size());
        for (const DynamicAtlasSubTileReplacement& r : rules) {
            if (r.AtlasWidth == 0U || r.AtlasHeight == 0U || !IsDirtyTileAtlasFormatSupported(r.AtlasFormat) ||
                r.CellW == 0U || r.CellH == 0U || (r.CellX % kDirtyAtlasTileSize) != 0U ||
                (r.CellY % kDirtyAtlasTileSize) != 0U || (r.CellW % kDirtyAtlasTileSize) != 0U ||
                (r.CellH % kDirtyAtlasTileSize) != 0U ||
                static_cast<uint32_t>(r.CellX) + r.CellW > r.AtlasWidth ||
                static_cast<uint32_t>(r.CellY) + r.CellH > r.AtlasHeight ||
                r.RawTileHash == 0U || r.PackSourceWidth == 0U || r.PackSourceHeight == 0U ||
                r.PackSourceHash == 0U || r.PackSrcW == 0U || r.PackSrcH == 0U) {
                continue;
            }
            const uint32_t ruleIdx = static_cast<uint32_t>(mRules.size());
            mRules.push_back(r);

            AtlasGroup* group = nullptr;
            for (AtlasGroup& existing : mAtlases) {
                if (existing.Width == r.AtlasWidth && existing.Height == r.AtlasHeight &&
                    existing.Format == r.AtlasFormat) {
                    group = &existing;
                    break;
                }
            }
            if (group == nullptr) {
                mAtlases.push_back({r.AtlasWidth, r.AtlasHeight, r.AtlasFormat, {}});
                group = &mAtlases.back();
            }

            const DirtyAtlasRect cellRect{r.CellX, r.CellY, r.CellW, r.CellH};
            CellGroup* cell = nullptr;
            for (CellGroup& existingCell : group->Cells) {
                if (existingCell.Rect == cellRect) {
                    cell = &existingCell;
                    break;
                }
            }
            if (cell == nullptr) {
                group->Cells.push_back({cellRect, {}});
                cell = &group->Cells.back();
            }
            cell->Entries.push_back({r.RawTileHash, ruleIdx});
        }
        for (AtlasGroup& group : mAtlases) {
            for (CellGroup& cell : group.Cells) {
                std::sort(cell.Entries.begin(), cell.Entries.end(),
                          [](const HashEntry& a, const HashEntry& b) noexcept {
                              return a.Hash < b.Hash;
                          });
            }
        }
    }

    [[nodiscard]] bool Empty() const noexcept { return mRules.empty(); }
    [[nodiscard]] size_t RuleCount() const noexcept { return mRules.size(); }

    [[nodiscard]] bool HasRulesForAtlas(uint32_t atlasWidth, uint32_t atlasHeight,
                                        uint8_t atlasFormat) const noexcept {
        for (const AtlasGroup& group : mAtlases) {
            if (group.Width == atlasWidth && group.Height == atlasHeight && group.Format == atlasFormat) {
                return !group.Cells.empty();
            }
        }
        return false;
    }

    // Evaluates all unique cells belonging to (atlasWidth, atlasHeight,
    // atlasFormat) that intersect any rectangle in `touchedSourceRects`.
    // Pass `HaloSourceRects` (not just `DirtyRects`) so any HD-composited cell
    // whose border was overlapped by an adjacent dirty tile's 2-texel xBRZ
    // halo is cleanly re-composited.
    void MatchTouchedCells(uint32_t atlasWidth, uint32_t atlasHeight, uint8_t atlasFormat,
                           std::span<const uint8_t> atlasRawBytes,
                           std::span<const DirtyAtlasRect> touchedSourceRects,
                           std::vector<const DynamicAtlasSubTileReplacement*>& outMatches) const {
        outMatches.clear();
        if (mAtlases.empty() || touchedSourceRects.empty()) {
            return;
        }
        const AtlasGroup* group = nullptr;
        for (const AtlasGroup& candidate : mAtlases) {
            if (candidate.Width == atlasWidth && candidate.Height == atlasHeight &&
                candidate.Format == atlasFormat) {
                group = &candidate;
                break;
            }
        }
        if (group == nullptr) {
            return;
        }
        for (const CellGroup& cell : group->Cells) {
            bool touched = false;
            for (const DirtyAtlasRect& r : touchedSourceRects) {
                if (cell.Rect.Intersects(r)) {
                    touched = true;
                    break;
                }
            }
            if (!touched) {
                continue;
            }
            const uint64_t h = HashSubTileRawBlocks(
                atlasRawBytes, atlasWidth, atlasHeight, atlasFormat, static_cast<uint16_t>(cell.Rect.X),
                static_cast<uint16_t>(cell.Rect.Y), static_cast<uint16_t>(cell.Rect.W),
                static_cast<uint16_t>(cell.Rect.H));
            if (h == 0U) {
                continue;
            }
            const auto it = std::lower_bound(cell.Entries.begin(), cell.Entries.end(), h,
                                             [](const HashEntry& entry, uint64_t key) noexcept {
                                                 return entry.Hash < key;
                                             });
            if (it != cell.Entries.end() && it->Hash == h) {
                outMatches.push_back(&mRules[it->RuleIndex]);
            }
        }
    }

  private:
    struct HashEntry {
        uint64_t Hash = 0U;
        uint32_t RuleIndex = 0U;
    };
    struct CellGroup {
        DirtyAtlasRect Rect{};
        std::vector<HashEntry> Entries;
    };
    struct AtlasGroup {
        uint32_t Width = 0U;
        uint32_t Height = 0U;
        uint8_t Format = 0U;
        std::vector<CellGroup> Cells;
    };

    std::vector<DynamicAtlasSubTileReplacement> mRules;
    std::vector<AtlasGroup> mAtlases;
};

} // namespace Fast::Deko3d
