#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace Fast {

inline constexpr size_t kMaxPicaDepthProbes = 8U;
inline constexpr size_t kPicaDepthProbeGridTaps = 9U;
inline constexpr uint32_t kPicaDepthProbeMaxZ24 = 0x00FFFFFFU;
inline constexpr size_t kPicaDepthProbeRingSlots = 3U;

// Generic request to test a small screen-space depth neighborhood on the
// primary top-screen 3D depth target asynchronously (1-2 frames lagged, zero
// GPU pipeline stalls).
//
// Landscape UV convention (matches 3DS top-screen presentation):
//   U in [0.0, 1.0]: 0.0 = left edge, 1.0 = right edge.
//   V in [0.0, 1.0]: 0.0 = top edge,  1.0 = bottom edge.
//   StepU / StepV: 1 native pixel step (default 1/400, 1/240 for 400x240 top).
//   RefDepth24: 24-bit normalized depth in [0..0x00FFFFFF] (0 = near, 0x00FFFFFF = far).
//     A sample counts as visible (unoccluded) when sceneDepth24 >= RefDepth24
//     (equivalently probeZ <= sceneZ under standard [0, 1] Z24 depth).
struct PicaDepthProbeRequest {
    uint32_t Tag = 0U;
    float U = 0.0F;
    float V = 0.0F;
    float StepU = 1.0F / 400.0F;
    float StepV = 1.0F / 240.0F;
    uint32_t RefDepth24 = kPicaDepthProbeMaxZ24;
    bool Neighborhood3x3 = true;
    bool GuestNativeAspectUv = true;
};

// Result delivered asynchronously once the GPU finishes the sampled frame.
//
// Hardware occlusion backends populate BOTH:
//  - Visible / PassedSamples / TotalSamples (hardware depth-test sample counts), AND
//  - Depth24[0..ValidTapCount-1] (synthesized 24-bit depth values preserving
//    the exact majority-vote verdict: kPicaDepthProbeMaxZ24 for visible taps
//    and 1U (or 0U if RefDepth24 <= 1U) for occluded taps, with out-of-bounds
//    taps set to 0U), so callers may either consume Visible directly or run a
//    standard 3x3 Z24 majority vote.
struct PicaDepthProbeResult {
    uint32_t Tag = 0U;
    uint32_t RefDepth24 = 0U;
    uint64_t DeviceFrame = 0U;
    uint32_t PassedSamples = 0U;
    uint32_t TotalSamples = 0U;
    uint8_t ValidTapCount = 0U;
    bool Valid = false;
    bool Visible = false;
    std::array<uint32_t, kPicaDepthProbeGridTaps> Depth24{};
};

// Geometry and orientation of the portrait-rotated 3DS top-screen depth target
// on Deko3D (OriginUpperLeft + NegativeY viewport swizzle):
//   - Portrait X spans [ActiveX, ActiveX + ActiveWidth) and maps landscape
//     V in [0, 1] inversely: V = 0 (top) -> ActiveX + ActiveWidth,
//     V = 1 (bottom) -> ActiveX.
//   - Portrait Y spans [ActiveY, ActiveY + ActiveHeight) and maps landscape
//     U in [0, 1]: when FlipU == true (standard tiled-to-linear transfer),
//     U = 0 (left) -> ActiveY + ActiveHeight, U = 1 (right) -> ActiveY;
//     when FlipU == false, U = 0 -> ActiveY, U = 1 -> ActiveY + ActiveHeight.
struct PicaDepthProbeTargetDesc {
    uint32_t AllocWidth = 0U;
    uint32_t AllocHeight = 0U;
    uint32_t ActiveX = 0U;
    uint32_t ActiveY = 0U;
    uint32_t ActiveWidth = 0U;
    uint32_t ActiveHeight = 0U;
    float WideFactor = 1.0F;
    bool FlipU = true;
    uint8_t MsaaSamples = 1U;
};

struct PicaDepthProbeScissorPlan {
    bool InBounds = false;
    uint32_t ScissorX = 0U;
    uint32_t ScissorY = 0U;
    uint32_t ScissorWidth = 0U;
    uint32_t ScissorHeight = 0U;
    uint32_t PixelCount = 0U;
    uint8_t ValidTapCount = 0U;
    float ProbeZ = 1.0F;
};

[[nodiscard]] constexpr float PicaDepth24ToNormalizedFloat(uint32_t depth24) noexcept {
    const uint32_t clamped = depth24 > kPicaDepthProbeMaxZ24 ? kPicaDepthProbeMaxZ24 : depth24;
    return static_cast<float>(static_cast<double>(clamped) / static_cast<double>(kPicaDepthProbeMaxZ24));
}

[[nodiscard]] inline uint32_t QuantizeNormalizedDepthToZ24(float depth) noexcept {
    if (!std::isfinite(depth) || depth <= 0.0F) {
        return 0U;
    }
    if (depth >= 1.0F) {
        return kPicaDepthProbeMaxZ24;
    }
    const double scaled = static_cast<double>(depth) * static_cast<double>(kPicaDepthProbeMaxZ24);
    const auto rounded = static_cast<uint64_t>(std::llround(scaled));
    return rounded > kPicaDepthProbeMaxZ24 ? kPicaDepthProbeMaxZ24 : static_cast<uint32_t>(rounded);
}

[[nodiscard]] inline PicaDepthProbeScissorPlan PlanPicaDepthProbeScissor(
    const PicaDepthProbeRequest& req, const PicaDepthProbeTargetDesc& target) noexcept {
    PicaDepthProbeScissorPlan plan{};
    if (!std::isfinite(req.U) || !std::isfinite(req.V) ||
        target.AllocWidth == 0U || target.AllocHeight == 0U ||
        target.ActiveWidth == 0U || target.ActiveHeight == 0U ||
        target.ActiveX >= target.AllocWidth || target.ActiveY >= target.AllocHeight) {
        return plan;
    }
    const uint32_t activeW = std::min<uint32_t>(target.ActiveWidth, target.AllocWidth - target.ActiveX);
    const uint32_t activeH = std::min<uint32_t>(target.ActiveHeight, target.AllocHeight - target.ActiveY);
    if (activeW == 0U || activeH == 0U) {
        return plan;
    }

    const double wide = (std::isfinite(target.WideFactor) && target.WideFactor > 1.0F)
                            ? static_cast<double>(target.WideFactor)
                            : 1.0;
    const bool remapWide = req.GuestNativeAspectUv && wide > 1.0;
    const double uCenter = remapWide ? (0.5 + (static_cast<double>(req.U) - 0.5) / wide) : static_cast<double>(req.U);
    const double vCenter = static_cast<double>(req.V);
    const double stepU =
        (std::isfinite(req.StepU) && req.StepU > 0.0F) ? static_cast<double>(req.StepU) : (1.0 / 400.0);
    const double stepV =
        (std::isfinite(req.StepV) && req.StepV > 0.0F) ? static_cast<double>(req.StepV) : (1.0 / 240.0);
    const double duEff = remapWide ? (stepU / wide) : stepU;
    const double dvEff = stepV;

    double minTapU = 2.0;
    double maxTapU = -1.0;
    double minTapV = 2.0;
    double maxTapV = -1.0;
    uint8_t validTaps = 0U;
    if (req.Neighborhood3x3) {
        for (int dy = -1; dy <= 1; ++dy) {
            const double tv = vCenter + static_cast<double>(dy) * dvEff;
            if (tv < 0.0 || tv > 1.0) {
                continue;
            }
            for (int dx = -1; dx <= 1; ++dx) {
                const double tu = uCenter + static_cast<double>(dx) * duEff;
                if (tu < 0.0 || tu > 1.0) {
                    continue;
                }
                ++validTaps;
                minTapU = std::min(minTapU, tu);
                maxTapU = std::max(maxTapU, tu);
                minTapV = std::min(minTapV, tv);
                maxTapV = std::max(maxTapV, tv);
            }
        }
    } else if (uCenter >= 0.0 && uCenter <= 1.0 && vCenter >= 0.0 && vCenter <= 1.0) {
        validTaps = 1U;
        minTapU = maxTapU = uCenter;
        minTapV = maxTapV = vCenter;
    }

    if (validTaps == 0U) {
        return plan;
    }

    const double uLo = std::clamp(minTapU - 0.5 * duEff, 0.0, 1.0);
    const double uHi = std::clamp(maxTapU + 0.5 * duEff, 0.0, 1.0);
    const double vLo = std::clamp(minTapV - 0.5 * dvEff, 0.0, 1.0);
    const double vHi = std::clamp(maxTapV + 0.5 * dvEff, 0.0, 1.0);

    const double activeXD = static_cast<double>(target.ActiveX);
    const double activeYD = static_cast<double>(target.ActiveY);
    const double activeWD = static_cast<double>(activeW);
    const double activeHD = static_cast<double>(activeH);

    // Portrait X maps (1.0 - V) across [ActiveX, ActiveX + activeW).
    const double pxMinD = activeXD + (1.0 - vHi) * activeWD;
    const double pxMaxD = activeXD + (1.0 - vLo) * activeWD;

    // Portrait Y maps (FlipU ? (1.0 - U) : U) across [ActiveY, ActiveY + activeH).
    const double pyMinD = target.FlipU ? (activeYD + (1.0 - uHi) * activeHD) : (activeYD + uLo * activeHD);
    const double pyMaxD = target.FlipU ? (activeYD + (1.0 - uLo) * activeHD) : (activeYD + uHi * activeHD);

    const int64_t activeX0 = static_cast<int64_t>(target.ActiveX);
    const int64_t activeY0 = static_cast<int64_t>(target.ActiveY);
    const int64_t activeX1 = activeX0 + static_cast<int64_t>(activeW);
    const int64_t activeY1 = activeY0 + static_cast<int64_t>(activeH);

    constexpr double kSnapEps = 1.0e-3;
    const int64_t x0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(pxMinD + kSnapEps)), activeX0, activeX1 - 1);
    const int64_t x1 = std::clamp<int64_t>(static_cast<int64_t>(std::ceil(pxMaxD - kSnapEps)), x0 + 1, activeX1);
    const int64_t y0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(pyMinD + kSnapEps)), activeY0, activeY1 - 1);
    const int64_t y1 = std::clamp<int64_t>(static_cast<int64_t>(std::ceil(pyMaxD - kSnapEps)), y0 + 1, activeY1);

    plan.InBounds = true;
    plan.ScissorX = static_cast<uint32_t>(x0);
    plan.ScissorY = static_cast<uint32_t>(y0);
    plan.ScissorWidth = static_cast<uint32_t>(x1 - x0);
    plan.ScissorHeight = static_cast<uint32_t>(y1 - y0);
    plan.PixelCount = plan.ScissorWidth * plan.ScissorHeight;
    plan.ValidTapCount = validTaps;
    plan.ProbeZ = PicaDepth24ToNormalizedFloat(req.RefDepth24);
    return plan;
}

// Infers effective hardware SamplesPassed counts per rasterized pixel from the
// per-frame DkCompareOp_Always calibration draw (returns 0 when the occlusion
// counter is stubbed/unavailable so callers fail safe with Valid == false).
[[nodiscard]] constexpr uint32_t InferPicaDepthProbeSamplesPerPixel(
    uint64_t calibAlwaysSamples, uint32_t calibPixelCount, uint8_t targetMsaaSamples) noexcept {
    if (calibAlwaysSamples == 0U || calibPixelCount == 0U) {
        return 0U;
    }
    const uint64_t rounded = (calibAlwaysSamples + (static_cast<uint64_t>(calibPixelCount) / 2U)) /
                             static_cast<uint64_t>(calibPixelCount);
    const uint32_t maxSamples = targetMsaaSamples > 1U ? static_cast<uint32_t>(targetMsaaSamples) : 1U;
    if (rounded < 1U) {
        return 1U;
    }
    if (rounded > maxSamples) {
        return maxSamples;
    }
    return static_cast<uint32_t>(rounded);
}

[[nodiscard]] inline PicaDepthProbeResult ResolvePicaDepthProbeResult(
    const PicaDepthProbeRequest& req, const PicaDepthProbeScissorPlan& plan,
    uint64_t passedSamples, uint32_t samplesPerPixel, uint64_t deviceFrame) noexcept {
    PicaDepthProbeResult result{};
    result.Tag = req.Tag;
    result.RefDepth24 = req.RefDepth24 & kPicaDepthProbeMaxZ24;
    result.DeviceFrame = deviceFrame;
    result.ValidTapCount = plan.ValidTapCount;
    if (!plan.InBounds || plan.PixelCount == 0U || plan.ValidTapCount == 0U) {
        result.Valid = true;
        result.Visible = false;
        return result;
    }
    if (samplesPerPixel == 0U) {
        // Occlusion counter failed calibration (e.g. unsupported/stubbed query):
        // leave Valid == false so the caller does not falsely occlude the scene.
        result.Valid = false;
        return result;
    }
    const uint64_t total64 =
        static_cast<uint64_t>(plan.PixelCount) * static_cast<uint64_t>(samplesPerPixel);
    const uint64_t clampedPassed64 = std::min<uint64_t>(passedSamples, total64);
    result.PassedSamples = static_cast<uint32_t>(std::min<uint64_t>(clampedPassed64, 0xFFFFFFFFULL));
    result.TotalSamples = static_cast<uint32_t>(std::min<uint64_t>(total64, 0xFFFFFFFFULL));
    result.Valid = true;
    result.Visible = (clampedPassed64 * 2ULL) > total64;

    const uint8_t taps = std::min<uint8_t>(plan.ValidTapCount, static_cast<uint8_t>(kPicaDepthProbeGridTaps));
    uint32_t passedTaps = 0U;
    if (taps > 0U && total64 > 0U) {
        const uint64_t scaled = (clampedPassed64 * static_cast<uint64_t>(taps) + (total64 / 2ULL)) / total64;
        passedTaps = static_cast<uint32_t>(std::min<uint64_t>(scaled, static_cast<uint64_t>(taps)));
        if (result.Visible && passedTaps * 2U <= taps) {
            passedTaps = static_cast<uint32_t>(taps / 2U) + 1U;
        } else if (!result.Visible && passedTaps * 2U > taps) {
            passedTaps = static_cast<uint32_t>(taps / 2U);
        }
    }
    const uint32_t occludedZ24 = result.RefDepth24 > 1U ? 1U : 0U;
    for (uint8_t i = 0U; i < taps; ++i) {
        result.Depth24[i] = (i < passedTaps) ? kPicaDepthProbeMaxZ24 : occludedZ24;
    }
    return result;
}

// Resolves a probe directly on CPU when the target depth buffer still holds a
// pending clear (no 3D draws wrote depth since the last clear).
[[nodiscard]] inline PicaDepthProbeResult ResolvePicaDepthProbeFromClearDepth(
    const PicaDepthProbeRequest& req, const PicaDepthProbeScissorPlan& plan,
    float clearDepth, uint64_t deviceFrame) noexcept {
    const bool passes = std::isfinite(clearDepth) && plan.ProbeZ <= clearDepth;
    const uint64_t passedSamples = (plan.InBounds && passes) ? static_cast<uint64_t>(plan.PixelCount) : 0ULL;
    return ResolvePicaDepthProbeResult(req, plan, passedSamples, /*samplesPerPixel=*/1U, deviceFrame);
}

// Pure host-testable ring-buffer tracker for 3-slot asynchronous GPU depth
// probe readback: guarantees an in-flight slot is never overwritten before its
// GPU fence completes, and when multiple slots complete together, selects the
// strictly newest sequence while freeing all completed slots.
struct PicaDepthProbeRingTracker {
    struct SlotMeta {
        bool InFlight = false;
        uint64_t Sequence = 0U;
        uint64_t DeviceFrame = 0U;
        uint64_t SubmitCountAtRecord = 0U;
    };

    std::array<SlotMeta, kPicaDepthProbeRingSlots> Slots{};
    size_t NextWriteSlot = 0U;
    uint64_t NextSequence = 1U;

    [[nodiscard]] bool HasInFlight() const noexcept {
        for (const auto& s : Slots) {
            if (s.InFlight) {
                return true;
            }
        }
        return false;
    }

    // Returns a free slot index in [0, kPicaDepthProbeRingSlots), or
    // kPicaDepthProbeRingSlots when every slot is still in flight on the GPU.
    [[nodiscard]] size_t AcquireWriteSlot(uint64_t deviceFrame, uint64_t submitCountAtRecord) noexcept {
        for (size_t offset = 0U; offset < kPicaDepthProbeRingSlots; ++offset) {
            const size_t idx = (NextWriteSlot + offset) % kPicaDepthProbeRingSlots;
            if (!Slots[idx].InFlight) {
                Slots[idx].InFlight = true;
                Slots[idx].Sequence = NextSequence++;
                Slots[idx].DeviceFrame = deviceFrame;
                Slots[idx].SubmitCountAtRecord = submitCountAtRecord;
                NextWriteSlot = (idx + 1U) % kPicaDepthProbeRingSlots;
                return idx;
            }
        }
        return kPicaDepthProbeRingSlots;
    }

    [[nodiscard]] bool CanPollSlot(size_t idx, uint64_t currentDeviceFrame,
                                   uint64_t currentSubmitCount) const noexcept {
        if (idx >= kPicaDepthProbeRingSlots || !Slots[idx].InFlight) {
            return false;
        }
        return Slots[idx].DeviceFrame < currentDeviceFrame ||
               currentSubmitCount > Slots[idx].SubmitCountAtRecord;
    }

    // Polls all eligible in-flight slots using isFenceReady(slotIdx). Marks
    // every completed slot free and returns the slot index with the highest
    // Sequence (or kPicaDepthProbeRingSlots if none completed yet).
    template <typename FenceReadyFn>
    [[nodiscard]] size_t PollCompleted(uint64_t currentDeviceFrame, uint64_t currentSubmitCount,
                                       FenceReadyFn&& isFenceReady) noexcept {
        size_t newestSlot = kPicaDepthProbeRingSlots;
        uint64_t newestSeq = 0U;
        for (size_t idx = 0U; idx < kPicaDepthProbeRingSlots; ++idx) {
            if (!CanPollSlot(idx, currentDeviceFrame, currentSubmitCount)) {
                continue;
            }
            if (isFenceReady(idx)) {
                const uint64_t seq = Slots[idx].Sequence;
                Slots[idx].InFlight = false;
                if (newestSlot == kPicaDepthProbeRingSlots || seq > newestSeq) {
                    newestSlot = idx;
                    newestSeq = seq;
                }
            }
        }
        return newestSlot;
    }

    void Reset() noexcept {
        for (auto& s : Slots) {
            s = SlotMeta{};
        }
        NextWriteSlot = 0U;
    }
};

} // namespace Fast
