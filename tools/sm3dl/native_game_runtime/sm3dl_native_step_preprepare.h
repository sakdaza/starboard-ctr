#pragma once

// Adaptive pacer-wait pre-preparation policy for 60 FPS interpolated step
// frames (sm3dl_native_a32_window_frame.cpp).
//
// Under Half Lead 60 FPS interpolation, step frames run deferred plan
// resolution, Prepare(), Sample(0.5), and ExecuteVisualSample() back-to-back
// before the GPU can start rendering the step picture, whereas the preceding
// in-between frame finishes CPU submission in ~2-3 ms and then sleeps in the
// pacer for ~13-14 ms while the next guest step finishes early.
//
// This policy decides whether the render thread has enough remaining pacer
// budget before the in-between swap deadline to pre-resolve + Prepare() and
// (optionally) pre-Sample() the already-queued next step frame without ever
// delaying the in-between presentation.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Sm3dlNativeGame {

// Returns true when no in-between interpolated frame will be rendered after
// the current step frame (either cadence governor locked at 30 Hz or pacing
// governor stays in Dropped without recovering/probing). Step frames then
// bypass Prepare()/Sample() and async StepPrePrepare completely.
[[nodiscard]] constexpr bool ShouldBypassInterpolationStepPrepare(
    bool cadenceDropsInBetween, bool pacingNextInBetweenWillDrop) noexcept {
    return cadenceDropsInBetween || pacingNextInBetweenWillDrop;
}

// Pure gate for AsyncPrePrepareWorkerLoop: ensures StepPrePrepare never burns
// CPU during Dropped/bypass mode, never overwrites an unconsumed completed
// step, and never prepares against a stale N-1 base frame when Frame N is
// still in flight ahead of pending Frame N+1 (eliminating preprep_mis spirals).
[[nodiscard]] constexpr bool CanStartAsyncStepPrePrepare(
    bool hasPending, bool hasLatest, bool bypassInterpolation,
    bool hasUnconsumedCompleted, int leadMode,
    uint64_t pendingSeq, uint64_t expectedPrevSeq,
    uint64_t latestSeq) noexcept {
    if (!hasPending || !hasLatest || bypassInterpolation ||
        hasUnconsumedCompleted || leadMode > 1 || pendingSeq <= latestSeq) {
        return false;
    }
    if (expectedPrevSeq != 0U && latestSeq != expectedPrevSeq) {
        return false;
    }
    return true;
}

struct VisualStepPrePrepareStats {
    uint64_t Attempts = 0U;
    uint64_t PrepareRuns = 0U;
    uint64_t SampleRuns = 0U;
    uint64_t ConsumedPrepare = 0U;
    uint64_t ConsumedSample = 0U;
    uint64_t SkippedBudget = 0U;
    uint64_t DiscardedMismatch = 0U;
    uint64_t EarlyTightDeadline = 0U;
    uint64_t WaitTimedOut = 0U;
};

class VisualStepPrePreparePolicy final {
  public:
    static constexpr double kMinObservedMs = 0.25;
    static constexpr double kMaxObservedMs = 8.0;
    static constexpr double kDefaultPrepareMs = 2.5;
    static constexpr double kDefaultSampleMs = 3.5;
    static constexpr double kDefaultSafetyMarginMs = 2.0;
    static constexpr double kEmaAlpha = 0.2;

    explicit VisualStepPrePreparePolicy(
        double safetyMarginMs = kDefaultSafetyMarginMs,
        bool stage2SampleEnabled = false) noexcept
        : mSafetyMarginMs(std::clamp(safetyMarginMs, 0.25, 6.0)),
          mStage2SampleEnabled(stage2SampleEnabled) {}

    [[nodiscard]] bool Stage2SampleEnabled() const noexcept {
        return mStage2SampleEnabled;
    }

    void SetStage2SampleEnabled(bool enabled) noexcept {
        mStage2SampleEnabled = enabled;
    }

    [[nodiscard]] double PrepareEstimateMs() const noexcept {
        return mPrepareMsEma;
    }

    [[nodiscard]] double SampleEstimateMs() const noexcept {
        return mSampleMsEma;
    }

    [[nodiscard]] double SafetyMarginMs() const noexcept {
        return mSafetyMarginMs;
    }

    // Latest point before the presentation deadline where waking up to start
    // Stage 1 (Resolve + Prepare) still fits safely inside the pacer wait.
    [[nodiscard]] double WakeCutoffMs() const noexcept {
        return mPrepareMsEma + mSafetyMarginMs;
    }

    [[nodiscard]] bool CanStartPrepare(double remainingMs) const noexcept {
        return std::isfinite(remainingMs) &&
               remainingMs >= mPrepareMsEma + mSafetyMarginMs;
    }

    [[nodiscard]] bool CanStartSample(double remainingMs) const noexcept {
        return mStage2SampleEnabled && std::isfinite(remainingMs) &&
               remainingMs >= mSampleMsEma + mSafetyMarginMs;
    }

    void ObservePrepare(double elapsedMs) noexcept {
        if (!std::isfinite(elapsedMs) || elapsedMs < 0.0) {
            return;
        }
        const double clamped =
            std::clamp(elapsedMs, kMinObservedMs, kMaxObservedMs);
        if (!mHasPrepareSample) {
            mPrepareMsEma = clamped;
            mHasPrepareSample = true;
        } else {
            mPrepareMsEma =
                (1.0 - kEmaAlpha) * mPrepareMsEma + kEmaAlpha * clamped;
        }
    }

    void ObserveSample(double elapsedMs) noexcept {
        if (!std::isfinite(elapsedMs) || elapsedMs < 0.0) {
            return;
        }
        const double clamped =
            std::clamp(elapsedMs, kMinObservedMs, kMaxObservedMs);
        if (!mHasSampleSample) {
            mSampleMsEma = clamped;
            mHasSampleSample = true;
        } else {
            mSampleMsEma =
                (1.0 - kEmaAlpha) * mSampleMsEma + kEmaAlpha * clamped;
        }
    }

    void ResetEstimates() noexcept {
        mPrepareMsEma = kDefaultPrepareMs;
        mSampleMsEma = kDefaultSampleMs;
        mHasPrepareSample = false;
        mHasSampleSample = false;
    }

    VisualStepPrePrepareStats Stats{};

  private:
    double mPrepareMsEma = kDefaultPrepareMs;
    double mSampleMsEma = kDefaultSampleMs;
    double mSafetyMarginMs = kDefaultSafetyMarginMs;
    bool mStage2SampleEnabled = false;
    bool mHasPrepareSample = false;
    bool mHasSampleSample = false;
};

} // namespace Sm3dlNativeGame
