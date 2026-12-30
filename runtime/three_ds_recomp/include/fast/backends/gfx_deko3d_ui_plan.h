#pragma once

// Pure parts of the deko3d UI path (package 6, docs/DEKO3D_PROGRESSO.md):
// the TopScreen UI (Fast3dUiRenderBackend) and ImGui drawn on the window.
// No deko3d types here, so the host tests cover them.

#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/renderer3ds/pica_native_state.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <unordered_set>

namespace Fast::Deko3d {

// ---- rects ----------------------------------------------------------------

struct UiRect {
    uint32_t X = 0;
    uint32_t Y = 0;
    uint32_t Width = 0;
    uint32_t Height = 0;
    bool operator==(const UiRect&) const = default;
};

// A glViewport/glScissor rect (origin bottom-left unless the framebuffer is
// drawn with invertY) as a deko3d rect (origin upper-left), clamped to the
// framebuffer.
[[nodiscard]] constexpr UiRect GlRectToUpperLeft(int x, int y, int width, int height, uint32_t fbWidth,
                                                 uint32_t fbHeight, bool invertY) noexcept {
    const int64_t left = std::clamp<int64_t>(x, 0, fbWidth);
    const int64_t right = std::clamp<int64_t>(static_cast<int64_t>(x) + std::max(width, 0), 0, fbWidth);
    int64_t top = y;
    int64_t bottom = static_cast<int64_t>(y) + std::max(height, 0);
    if (!invertY) {
        top = static_cast<int64_t>(fbHeight) - bottom;
        bottom = static_cast<int64_t>(fbHeight) - y;
    }
    top = std::clamp<int64_t>(top, 0, fbHeight);
    bottom = std::clamp<int64_t>(bottom, 0, fbHeight);
    return {static_cast<uint32_t>(left), static_cast<uint32_t>(top), static_cast<uint32_t>(right - left),
            static_cast<uint32_t>(bottom - top)};
}

// Clip-space y of the UI follows GL for the framebuffer's invertY (top row
// = +1 without it); with OriginUpperLeft the top row is -1, so y is negated
// unless the framebuffer is drawn inverted.
[[nodiscard]] constexpr float UiClipYScale(bool invertY) noexcept {
    return invertY ? 1.0F : -1.0F;
}

// deko3d 0.5.0's clip space has y up (GL) while OriginUpperLeft stores row 0
// at the top: NDC y = -1 landed on the last row, the opposite of GL memory
// (row 0 = NDC -1) that the whole backend assumes (p6 on the console: UI
// upside down, the top screen turned 180 degrees, sky dome culled so the
// uncleared top scene smeared). A NegativeY viewport swizzle puts NDC -1 on
// row 0 everywhere and mirrors the window-space winding with it. (p6b used a
// negative-height viewport: deko3d derives the hardware clip rect from it,
// so everything was clipped.)
[[nodiscard]] constexpr bool ClipYSwizzleNegates(bool flipY) noexcept {
    return flipY;
}

// ---- vertices ---------------------------------------------------------------

// The two UI programs (sm3dl_legacy_ui_adapters.cpp): solid = shade colour,
// textured = TEXEL0 * shade. Their DrawTriangles layouts: position xyzw,
// [uv], rgba.
enum class UiVertexLayout : uint8_t { Unsupported, Solid, Textured };

inline constexpr uint32_t kUiSolidFloats = 8U;
inline constexpr uint32_t kUiTexturedFloats = 10U;

[[nodiscard]] constexpr UiVertexLayout ClassifyUiVertices(size_t floats, size_t triangles) noexcept {
    if (triangles == 0U || floats == 0U || floats % (triangles * 3U) != 0U) {
        return UiVertexLayout::Unsupported;
    }
    switch (floats / (triangles * 3U)) {
        case kUiSolidFloats: return UiVertexLayout::Solid;
        case kUiTexturedFloats: return UiVertexLayout::Textured;
        default: return UiVertexLayout::Unsupported;
    }
}

// ImGui vertex (pixels, origin upper-left of the display) as a textured UI
// vertex in GL clip space of a non-inverted framebuffer.
[[nodiscard]] constexpr std::array<float, kUiTexturedFloats>
ImGuiVertexToUi(float px, float py, float u, float v, uint32_t rgba, float displayX, float displayY,
                float displayWidth, float displayHeight) noexcept {
    const float w = displayWidth > 0.0F ? displayWidth : 1.0F;
    const float h = displayHeight > 0.0F ? displayHeight : 1.0F;
    return {(px - displayX) / w * 2.0F - 1.0F,
            1.0F - (py - displayY) / h * 2.0F,
            0.0F,
            1.0F,
            u,
            v,
            static_cast<float>(rgba & 0xFFU) / 255.0F,
            static_cast<float>((rgba >> 8U) & 0xFFU) / 255.0F,
            static_cast<float>((rgba >> 16U) & 0xFFU) / 255.0F,
            static_cast<float>((rgba >> 24U) & 0xFFU) / 255.0F};
}

// An ImGui clip rect (pixels, upper-left) as a scissor in the window.
[[nodiscard]] constexpr UiRect ImGuiClipToScissor(float x0, float y0, float x1, float y1, float displayX,
                                                  float displayY, uint32_t fbWidth, uint32_t fbHeight) noexcept {
    const auto clampTo = [](float value, uint32_t limit) {
        return static_cast<uint32_t>(std::clamp(value, 0.0F, static_cast<float>(limit)));
    };
    const uint32_t left = clampTo(x0 - displayX, fbWidth);
    const uint32_t top = clampTo(y0 - displayY, fbHeight);
    const uint32_t right = clampTo(x1 - displayX, fbWidth);
    const uint32_t bottom = clampTo(y1 - displayY, fbHeight);
    return {left, top, right > left ? right - left : 0U, bottom > top ? bottom - top : 0U};
}

// Maps an ImGui clip rect into a centered TV overscan safe area inside the
// swapchain window. At 100% (safe == {0, 0, fbWidth, fbHeight}) this matches
// ImGuiClipToScissor verbatim.
[[nodiscard]] constexpr UiRect ImGuiClipToSafeScissor(float x0, float y0, float x1, float y1, float displayX,
                                                      float displayY, float displayWidth, float displayHeight,
                                                      uint32_t safeX, uint32_t safeY, uint32_t safeWidth,
                                                      uint32_t safeHeight, uint32_t fbWidth,
                                                      uint32_t fbHeight) noexcept {
    if (safeWidth == 0U || safeHeight == 0U || fbWidth == 0U || fbHeight == 0U) {
        return {0U, 0U, 0U, 0U};
    }
    const float w = displayWidth > 0.0F ? displayWidth : static_cast<float>(safeWidth);
    const float h = displayHeight > 0.0F ? displayHeight : static_cast<float>(safeHeight);
    const float sx = static_cast<float>(safeWidth) / w;
    const float sy = static_cast<float>(safeHeight) / h;
    const uint32_t maxX = safeX + safeWidth <= fbWidth ? safeX + safeWidth : fbWidth;
    const uint32_t maxY = safeY + safeHeight <= fbHeight ? safeY + safeHeight : fbHeight;
    const auto clampAxis = [](float value, uint32_t lo, uint32_t hi) noexcept {
        return static_cast<uint32_t>(std::clamp(value, static_cast<float>(lo), static_cast<float>(hi)));
    };
    const uint32_t left = clampAxis(static_cast<float>(safeX) + (x0 - displayX) * sx, safeX, maxX);
    const uint32_t top = clampAxis(static_cast<float>(safeY) + (y0 - displayY) * sy, safeY, maxY);
    const uint32_t right = clampAxis(static_cast<float>(safeX) + (x1 - displayX) * sx, safeX, maxX);
    const uint32_t bottom = clampAxis(static_cast<float>(safeY) + (y1 - displayY) * sy, safeY, maxY);
    return {left, top, right > left ? right - left : 0U, bottom > top ? bottom - top : 0U};
}

// ---- samplers ---------------------------------------------------------------

[[nodiscard]] constexpr PicaWrap UiWrap(Renderer3ds::NativeTextureWrap wrap) noexcept {
    switch (wrap) {
        case Renderer3ds::NativeTextureWrap::Repeat: return PicaWrap::Repeat;
        case Renderer3ds::NativeTextureWrap::MirroredRepeat: return PicaWrap::MirroredRepeat;
        default: return PicaWrap::ClampToEdge;
    }
}

[[nodiscard]] constexpr bool UiFilterLinear(Renderer3ds::NativeTextureFilter filter) noexcept {
    return filter == Renderer3ds::NativeTextureFilter::Linear ||
           filter == Renderer3ds::NativeTextureFilter::LinearMipmapNearest ||
           filter == Renderer3ds::NativeTextureFilter::LinearMipmapLinear;
}

// SetNativeSamplerParameters: UI textures have one level (no mips).
[[nodiscard]] constexpr PicaSamplerKey UiSamplerKey(const Renderer3ds::NativeSamplerState& state) noexcept {
    PicaSamplerKey key;
    key.MinLinear = UiFilterLinear(state.MinFilter);
    key.MagLinear = UiFilterLinear(state.MagFilter);
    key.WrapS = UiWrap(state.WrapS);
    key.WrapT = UiWrap(state.WrapT);
    return key;
}

// SetSamplerParameters (Fast3D, N64 cms/cmt bits: 1 mirror, 2 clamp).
[[nodiscard]] constexpr PicaSamplerKey UiLegacySamplerKey(bool linear, uint32_t cms, uint32_t cmt) noexcept {
    const auto wrap = [](uint32_t bits) {
        return (bits & 2U) != 0U ? PicaWrap::ClampToEdge
                                 : ((bits & 1U) != 0U ? PicaWrap::MirroredRepeat : PicaWrap::Repeat);
    };
    PicaSamplerKey key;
    key.MinLinear = linear;
    key.MagLinear = linear;
    key.WrapS = wrap(cms);
    key.WrapT = wrap(cmt);
    return key;
}

// Alpha-weighted mip level count for custom ImGui / Title Overlay RGBA8
// textures (4x HD HUD icons, badges, and 16px-aligned icon atlases) so 4x
// artwork minifies cleanly at 720p handheld without rough stair-stepped edges.
// Requires 16px alignment on both axes so unpadded non-16px grids (such as
// 240x135 rewind thumbnail strips) remain single-level with zero cell bleed.
[[nodiscard]] constexpr uint8_t UiCustomTextureMipLevels(uint32_t width, uint32_t height) noexcept {
    if (width < 32U || height < 32U || (width & 15U) != 0U || (height & 15U) != 0U) {
        return 1U;
    }
    return (width >= 64U && height >= 64U) ? 3U : 2U;
}

[[nodiscard]] constexpr PicaSamplerKey UiCustomTextureSamplerKey(uint8_t mipLevels) noexcept {
    PicaSamplerKey key;
    key.MinLinear = true;
    key.MagLinear = true;
    key.WrapS = PicaWrap::ClampToEdge;
    key.WrapT = PicaWrap::ClampToEdge;
    if (mipLevels > 1U) {
        key.Mip = PicaMipFilter::Linear;
        key.MinLevel = 0U;
        key.MaxLevel = static_cast<uint8_t>(mipLevels - 1U);
    }
    return key;
}

// ---- budgeted non-blocking custom ImGui RGBA8 upload planner ----------------
//
// Large custom ImGui / title-overlay atlases (e.g. 1024x1024 or 2048x2048
// 3-mip RGBA8 = 5..21 MiB) previously stalled Core 2 for ~100-155 ms between
// AcquireWindow and SubmitTail via synchronous MakeBlock + CPU mipgen +
// AcquireLargeStaging + cache flush. Routing them through async block
// allocation + incremental row-banded mipgen + shared strip-ring copies in
// EnsureFrame keeps every frame well within budget and avoids permanent
// multi-MiB staging allocations.
inline constexpr uint32_t kUiCustomImmediateMaxBytes = 256U << 10;
inline constexpr uint32_t kUiCustomImmediateFrameBudgetBytes = 512U << 10;
inline constexpr uint32_t kUiCustomStripTargetBytes = 512U << 10;
inline constexpr uint32_t kUiCustomStripFallbackMaxBytes = 256U << 10;
// Matches the 2 MiB per-slot shared strip staging ring while remaining strictly
// bounded by kUiCustomStripFrameBudgetNs (1.2 ms) on the render thread.
inline constexpr uint32_t kUiCustomStripFrameBudgetBytes = 2U << 20;
inline constexpr uint64_t kUiCustomStripFrameBudgetNs = 1'200'000ULL;
inline constexpr uint32_t kUiCustomMipGenRowBandPixels = 131072U;

struct UiCustomMipLevelLayout {
    uint8_t MipLevels = 1U;
    std::array<uint32_t, 3> Width{};
    std::array<uint32_t, 3> Height{};
    std::array<uint32_t, 3> Bytes{};
    std::array<uint32_t, 3> AlignedOffsets{};
    uint32_t TotalStagingBytes = 0U;
    uint32_t TotalPixelBytes = 0U;
};

[[nodiscard]] constexpr UiCustomMipLevelLayout PlanUiCustomMipLevels(uint32_t width, uint32_t height,
                                                                     uint8_t requestedMipLevels) noexcept {
    UiCustomMipLevelLayout out{};
    if (width == 0U || height == 0U) {
        out.MipLevels = 0U;
        return out;
    }
    const uint8_t levels = requestedMipLevels < 1U ? uint8_t{1U}
                                                   : (requestedMipLevels > 3U ? uint8_t{3U} : requestedMipLevels);
    out.MipLevels = levels;
    uint32_t alignedTotal = 0U;
    uint32_t pixelTotal = 0U;
    for (uint8_t lvl = 0U; lvl < levels; ++lvl) {
        const uint32_t w = (lvl == 0U) ? width : (out.Width[lvl - 1U] > 1U ? (out.Width[lvl - 1U] >> 1U) : 1U);
        const uint32_t h = (lvl == 0U) ? height : (out.Height[lvl - 1U] > 1U ? (out.Height[lvl - 1U] >> 1U) : 1U);
        const uint32_t bytes = w * h * 4U;
        const uint32_t off = (lvl == 0U) ? 0U : ((alignedTotal + 255U) & ~uint32_t{255U});
        out.Width[lvl] = w;
        out.Height[lvl] = h;
        out.Bytes[lvl] = bytes;
        out.AlignedOffsets[lvl] = off;
        alignedTotal = off + bytes;
        pixelTotal += bytes;
    }
    out.TotalStagingBytes = alignedTotal;
    out.TotalPixelBytes = pixelTotal;
    return out;
}

[[nodiscard]] constexpr bool ShouldUploadCustomUiTextureImmediately(
    uint32_t totalStagingBytes, uint32_t immediateUsedBytesThisFrame, bool hasNonBlockingImageBlock) noexcept {
    if (!hasNonBlockingImageBlock || totalStagingBytes == 0U) {
        return false;
    }
    if (totalStagingBytes > kUiCustomImmediateMaxBytes) {
        return false;
    }
    return immediateUsedBytesThisFrame <= kUiCustomImmediateFrameBudgetBytes &&
           totalStagingBytes <= (kUiCustomImmediateFrameBudgetBytes - immediateUsedBytesThisFrame);
}

// Incremental state machine for generating RGBA8 mips (levels 1..MipLevels-1)
// in bounded horizontal bands and copying Mip0..Mip(N-1) in bounded strips.
struct UiCustomMipStripPlan {
    UiCustomMipLevelLayout Layout{};
    uint8_t MipGenLevel = 1U;
    uint32_t MipGenY = 0U;
    uint8_t CopyLevel = 0U;
    uint32_t CopyY = 0U;
    uint32_t StripsSubmitted = 0U;

    [[nodiscard]] constexpr bool Init(uint32_t width, uint32_t height, uint8_t requestedMipLevels) noexcept {
        if (width == 0U || height == 0U || width > 2048U || height > 2048U) {
            return false;
        }
        Layout = PlanUiCustomMipLevels(width, height, requestedMipLevels);
        MipGenLevel = 1U;
        MipGenY = 0U;
        CopyLevel = 0U;
        CopyY = 0U;
        StripsSubmitted = 0U;
        return Layout.MipLevels >= 1U;
    }

    [[nodiscard]] constexpr bool IsMipGenDone() const noexcept {
        return MipGenLevel >= Layout.MipLevels;
    }

    [[nodiscard]] constexpr bool IsCopyDone() const noexcept {
        return CopyLevel >= Layout.MipLevels;
    }

    // Mip0 pixels are already resident at registration time, so Mip0 strip
    // copies can overlap with background or incremental Mip1..Mip(N-1) mipgen.
    // Higher mip levels wait until that level has finished generating.
    [[nodiscard]] constexpr bool CanCopyCurrentLevel() const noexcept {
        if (IsCopyDone()) {
            return false;
        }
        return CopyLevel == 0U || MipGenLevel > CopyLevel;
    }

    // Mip0 is safe to release once Mip0 strip copies have finished AND Mip1
    // generation (the only mipgen stage reading Mip0) has completed.
    [[nodiscard]] constexpr bool CanReleaseMip0() const noexcept {
        return CopyLevel >= 1U && (Layout.MipLevels <= 1U || MipGenLevel >= 2U);
    }

    constexpr void MarkMipGenDone() noexcept {
        MipGenLevel = Layout.MipLevels;
        MipGenY = 0U;
    }

    // Returns the next horizontal output band for mip generation (dstLevel in
    // 1..MipLevels-1). Each output row y depends strictly on source rows 2*y
    // and 2*y+1 (clamped when srcH == 1), matching full-image downscale bit-for-bit.
    [[nodiscard]] constexpr bool PeekNextMipGenBand(uint32_t maxOutputPixels, uint8_t& outDstLevel,
                                                    uint32_t& outDstY, uint32_t& outDstRows,
                                                    uint32_t& outSrcY, uint32_t& outSrcRows) const noexcept {
        if (IsMipGenDone()) {
            return false;
        }
        const uint32_t dstW = Layout.Width[MipGenLevel];
        const uint32_t dstH = Layout.Height[MipGenLevel];
        const uint32_t srcH = Layout.Height[MipGenLevel - 1U];
        if (dstW == 0U || dstH == 0U || MipGenY >= dstH) {
            return false;
        }
        const uint32_t budgetPx = maxOutputPixels > 0U ? maxOutputPixels : dstW;
        const uint32_t maxRows = budgetPx >= dstW ? (budgetPx / dstW) : 1U;
        const uint32_t remRows = dstH - MipGenY;
        const uint32_t dstRows = remRows < maxRows ? remRows : maxRows;
        const uint32_t srcY = srcH == 1U ? 0U : (MipGenY * 2U);
        const uint32_t srcRows = srcH == 1U ? 1U : std::min<uint32_t>(dstRows * 2U, srcH - srcY);
        outDstLevel = MipGenLevel;
        outDstY = MipGenY;
        outDstRows = dstRows;
        outSrcY = srcY;
        outSrcRows = srcRows;
        return true;
    }

    constexpr void AdvanceMipGenBand(uint32_t dstRows) noexcept {
        if (IsMipGenDone() || dstRows == 0U) {
            return;
        }
        const uint32_t dstH = Layout.Height[MipGenLevel];
        if (dstRows >= dstH - MipGenY) {
            ++MipGenLevel;
            MipGenY = 0U;
        } else {
            MipGenY += dstRows;
        }
    }

    // Returns the next horizontal strip to copy into the GPU image.
    [[nodiscard]] constexpr bool PeekNextCopyStrip(uint32_t maxStripBytes, uint8_t& outLevel, uint32_t& outY,
                                                   uint32_t& outRows, uint32_t& outByteSize) const noexcept {
        if (IsCopyDone()) {
            return false;
        }
        const uint32_t w = Layout.Width[CopyLevel];
        const uint32_t h = Layout.Height[CopyLevel];
        if (w == 0U || h == 0U || CopyY >= h) {
            return false;
        }
        const uint32_t rowBytes = w * 4U;
        if (rowBytes == 0U) {
            return false;
        }
        const uint32_t maxRows = maxStripBytes >= rowBytes ? (maxStripBytes / rowBytes) : 1U;
        const uint32_t remRows = h - CopyY;
        const uint32_t rows = remRows < maxRows ? remRows : maxRows;
        outLevel = CopyLevel;
        outY = CopyY;
        outRows = rows;
        outByteSize = rows * rowBytes;
        return true;
    }

    constexpr void AdvanceCopyStrip(uint32_t rows) noexcept {
        if (IsCopyDone() || rows == 0U) {
            return;
        }
        ++StripsSubmitted;
        const uint32_t h = Layout.Height[CopyLevel];
        if (rows >= h - CopyY) {
            ++CopyLevel;
            CopyY = 0U;
        } else {
            CopyY += rows;
        }
    }
};

// Shortest-job-first scheduler for queued custom ImGui RGBA8 uploads so small
// UI plates and backdrops (e.g. 256 KiB..2 MiB) become GPU-ready in 1-2 frames
// instead of waiting behind multi-MiB 2048x2048 atlases.
inline constexpr size_t kNoCustomUiUpload = ~size_t{0};

struct UiCustomUploadCandidate {
    uint32_t TotalStagingBytes = 0U;
    bool HasAllocation = false;
    bool MipGenDone = false;
    bool MipGenNeedsCpu = false;
    bool CanCopyNow = false;
    bool CopyDone = false;
    bool InProgress = false;
};

// Returns the index of the highest-priority actionable upload, or
// kNoCustomUiUpload if every pending entry is currently waiting on async block
// allocation or off-thread mipgen.
// Priority tiers:
//   0: Ready to finalize immediately (HasAllocation && MipGenDone && CopyDone).
//   1: Ready to stream strips (HasAllocation && CanCopyNow && !CopyDone),
//      ordered by smallest TotalStagingBytes first, then InProgress, then FIFO.
//   2: Needs fallback CPU mipgen (!MipGenDone && MipGenNeedsCpu), ordered by
//      smallest TotalStagingBytes first, then InProgress, then FIFO.
[[nodiscard]] constexpr size_t SelectNextCustomUiUploadIndex(
    std::span<const UiCustomUploadCandidate> candidates,
    bool allowCopy = true,
    bool allowCpuMipGen = true) noexcept {
    size_t bestIdx = kNoCustomUiUpload;
    uint8_t bestTier = 255U;
    uint32_t bestBytes = ~uint32_t{0};
    bool bestInProgress = false;
    for (size_t i = 0U; i < candidates.size(); ++i) {
        const UiCustomUploadCandidate& c = candidates[i];
        uint8_t tier = 255U;
        if (c.HasAllocation && c.MipGenDone && c.CopyDone) {
            tier = 0U;
        } else if (allowCopy && c.HasAllocation && c.CanCopyNow && !c.CopyDone) {
            tier = 1U;
        } else if (allowCpuMipGen && !c.MipGenDone && c.MipGenNeedsCpu) {
            tier = 2U;
        } else {
            continue;
        }
        const bool better =
            (bestIdx == kNoCustomUiUpload) ||
            (tier < bestTier) ||
            (tier == bestTier && c.TotalStagingBytes < bestBytes) ||
            (tier == bestTier && c.TotalStagingBytes == bestBytes && c.InProgress && !bestInProgress);
        if (better) {
            bestIdx = i;
            bestTier = tier;
            bestBytes = c.TotalStagingBytes;
            bestInProgress = c.InProgress;
        }
    }
    return bestIdx;
}

// Lock-free GPU readiness tracker for custom ImGui texture keys (0x40000001..).
// The first 1,024 keys resolve with a single acquire atomic load; any key
// outside that range falls back to a mutex-guarded overflow set.
class CustomUiTextureReadyTracker {
  public:
    static constexpr uint32_t kKeyBase = 0x40000001U;
    static constexpr size_t kFastWords = 16U;
    static constexpr uint32_t kFastKeyCount = static_cast<uint32_t>(kFastWords * 64U);

    CustomUiTextureReadyTracker() noexcept {
        for (auto& word : mFastBits) {
            word.store(0ULL, std::memory_order_relaxed);
        }
    }

    void MarkReady(uint32_t key) {
        if (key == 0U) {
            return;
        }
        if (key >= kKeyBase && key - kKeyBase < kFastKeyCount) {
            const uint32_t idx = key - kKeyBase;
            mFastBits[idx >> 6U].fetch_or(uint64_t{1} << (idx & 63U), std::memory_order_release);
            return;
        }
        std::lock_guard<std::mutex> lock(mOverflowMutex);
        mOverflowReady.insert(key);
        mHasOverflow.store(true, std::memory_order_release);
    }

    void MarkNotReady(uint32_t key) {
        if (key == 0U) {
            return;
        }
        if (key >= kKeyBase && key - kKeyBase < kFastKeyCount) {
            const uint32_t idx = key - kKeyBase;
            mFastBits[idx >> 6U].fetch_and(~(uint64_t{1} << (idx & 63U)), std::memory_order_release);
            return;
        }
        if (!mHasOverflow.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mOverflowMutex);
        mOverflowReady.erase(key);
        if (mOverflowReady.empty()) {
            mHasOverflow.store(false, std::memory_order_release);
        }
    }

    void ClearAll() {
        for (auto& word : mFastBits) {
            word.store(0ULL, std::memory_order_release);
        }
        if (mHasOverflow.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mOverflowMutex);
            mOverflowReady.clear();
            mHasOverflow.store(false, std::memory_order_release);
        }
    }

    [[nodiscard]] bool IsReady(uint32_t key) const noexcept {
        if (key == 0U) {
            return false;
        }
        if (key >= kKeyBase && key - kKeyBase < kFastKeyCount) {
            const uint32_t idx = key - kKeyBase;
            return (mFastBits[idx >> 6U].load(std::memory_order_acquire) &
                    (uint64_t{1} << (idx & 63U))) != 0ULL;
        }
        if (!mHasOverflow.load(std::memory_order_acquire)) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mOverflowMutex);
        return mOverflowReady.find(key) != mOverflowReady.end();
    }

  private:
    std::array<std::atomic<uint64_t>, kFastWords> mFastBits{};
    mutable std::mutex mOverflowMutex;
    std::unordered_set<uint32_t> mOverflowReady;
    std::atomic<bool> mHasOverflow{false};
};

} // namespace Fast::Deko3d
