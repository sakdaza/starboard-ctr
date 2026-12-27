#include "sm3dl_native_load_cpu_boost.h"

#include <cstdio>
#include <cstdlib>

namespace {

void Require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "sm3dl_native_load_cpu_boost_tests: %s\n", message);
        std::exit(1);
    }
}

} // namespace

int main() {
    using Sm3dlNativeGame::NativeLoadCpuBoost;
    NativeLoadCpuBoost boost;
    for (int refresh = 0; refresh < 100; ++refresh) {
        Require(!boost.Observe(true), "off: fast load was asked for");
    }
    boost.SetEnabled(true);
    // A few loading refreshes in a row (a short hitch) do not switch it on.
    for (uint32_t refresh = 0; refresh + 1U < NativeLoadCpuBoost::kOnAfterRefreshes; ++refresh) {
        Require(!boost.Observe(true), "fast load asked for before the run was long enough");
    }
    Require(boost.Observe(true), "fast load not asked for after a run of loading refreshes");
    Require(boost.Observe(true) && boost.Wanted(), "fast load dropped during the load");
    // The first refresh without loading ends it at once.
    Require(!boost.Observe(false) && !boost.Wanted(), "fast load kept after the load");
    for (uint32_t refresh = 0; refresh + 1U < NativeLoadCpuBoost::kOnAfterRefreshes; ++refresh) {
        Require(!boost.Observe(true), "the run was not started again after the load");
    }
    Require(boost.Observe(true), "second load: fast load not asked for");
    // A run that never ends: off after the limit, and it stays off.
    for (uint32_t refresh = 0; refresh < 2U * NativeLoadCpuBoost::kMaximumRefreshes; ++refresh) {
        boost.Observe(true);
    }
    Require(!boost.Wanted() && !boost.Observe(true), "fast load kept past the limit");
    Require(!boost.Observe(false), "wanted without loading");
    for (uint32_t refresh = 0; refresh < NativeLoadCpuBoost::kOnAfterRefreshes; ++refresh) {
        boost.Observe(true);
    }
    Require(boost.Wanted(), "a new load after the limit does not get fast load");
    boost.SetEnabled(false);
    Require(!boost.Wanted() && !boost.Observe(true), "turned off: still wanted");

    // Verify lowered 3-refresh engagement threshold (~50 ms at 60 Hz).
    Require(NativeLoadCpuBoost::kOnAfterRefreshes == 3U,
            "kOnAfterRefreshes must be 3 refreshes (~50 ms)");

    // Hardware safety gate: ObserveRefresh must NEVER activate FastLoad when
    // hadDraws == true, even under sustained loader activity or CPU stalls.
    boost.SetEnabled(true);
    for (int refresh = 0; refresh < 100; ++refresh) {
        Require(!boost.ObserveRefresh(/*hadDraws=*/true, /*refreshBoosted=*/true,
                                      /*lowPriorityReady=*/true,
                                      /*refreshElapsedSeconds=*/0.050,
                                      /*loadBoostBudgetSeconds=*/0.011),
                "FastLoad must never activate during refreshes with active draws");
    }

    // Immediate engagement on a genuine >= 35 ms zero-draw synchronous stall.
    Require(boost.ObserveRefresh(false, false, false, 0.040, 0.011) && boost.Wanted(),
            "zero-draw >= 35 ms stall must engage FastLoad immediately");
    Require(!boost.ObserveRefresh(true, false, false, 0.016, 0.011) && !boost.Wanted(),
            "first draw refresh after slow stall did not immediately drop FastLoad");

    // 11 ms catch-22 fix: pure zero-draw loading refreshes that stalled >= 11 ms
    // (but < 35 ms) before load boost ran still engage FastLoad after
    // kOnAfterRefreshes consecutive refreshes.
    for (uint32_t i = 0; i + 1U < NativeLoadCpuBoost::kOnAfterRefreshes; ++i) {
        Require(!boost.ObserveRefresh(false, false, false, 0.012, 0.011),
                "zero-draw stall activated too early");
    }
    Require(boost.ObserveRefresh(false, false, false, 0.012, 0.011),
            "zero-draw >= 11 ms loading stall failed to engage FastLoad");
    // The very first draw refresh immediately drops FastLoad.
    Require(!boost.ObserveRefresh(true, true, true, 0.020, 0.011) && !boost.Wanted(),
            "first draw refresh did not immediately drop FastLoad");

    // Zero-draw refresh with low-priority thread still ready (e.g. catch-up pass
    // where loadBoost.Allows returned false so refreshBoosted == false) engages FastLoad.
    for (uint32_t i = 0; i + 1U < NativeLoadCpuBoost::kOnAfterRefreshes; ++i) {
        Require(!boost.ObserveRefresh(false, false, true, 0.005, 0.011),
                "zero-draw low-priority ready activated too early");
    }
    Require(boost.ObserveRefresh(false, false, true, 0.005, 0.011),
            "zero-draw low-priority ready failed to engage FastLoad");
    Require(!boost.ObserveRefresh(false, false, false, 0.002, 0.011) && !boost.Wanted(),
            "fast idle zero-draw refresh did not drop FastLoad");

    // Fast idle zero-draw refreshes (< 11 ms, no loader ready) never engage FastLoad.
    for (int refresh = 0; refresh < 50; ++refresh) {
        Require(!boost.ObserveRefresh(false, false, false, 0.002, 0.011),
                "fast idle zero-draw refreshes falsely engaged FastLoad");
    }

    // Foreground blackout decompression hitting the 9.5 ms wall-clock yield cap
    // engages FastLoad after GPU work finishes draining, and drops immediately
    // back to normal GPU clocks the instant 3D drawing resumes.
    Require(!boost.ObserveRefresh(/*hadDraws=*/false, /*refreshBoosted=*/false,
                                  /*lowPriorityReady=*/false,
                                  /*refreshElapsedSeconds=*/0.0095,
                                  /*loadBoostBudgetSeconds=*/0.011,
                                  /*gpuDrawsInFlight=*/true,
                                  /*foregroundBlackoutYielded=*/true),
            "blackout foreground yield must wait while GPU draws are still in flight");
    for (uint32_t g = 0U; g < NativeLoadCpuBoost::kGpuDrainGraceRefreshes; ++g) {
        Require(!boost.ObserveRefresh(false, false, false, 0.0095, 0.011,
                                      false, true),
                "blackout foreground yield must honor GPU drain grace refreshes");
    }
    for (uint32_t i = 0U; i + 1U < NativeLoadCpuBoost::kOnAfterRefreshes; ++i) {
        Require(!boost.ObserveRefresh(false, false, false, 0.0095, 0.011,
                                      false, true),
                "blackout foreground yield activated before kOnAfterRefreshes");
    }
    Require(boost.ObserveRefresh(false, false, false, 0.0095, 0.011,
                                 false, true) &&
                boost.Wanted(),
            "consecutive foreground blackout decompression yields must engage FastLoad");
    Require(!boost.ObserveRefresh(/*hadDraws=*/true, false, false, 0.0095, 0.011,
                                  false, true) &&
                !boost.Wanted(),
            "first 3D draw refresh after blackout decompression must immediately drop FastLoad");

    // Live non-blackout frames must NEVER engage FastLoad (which crushes Tegra X1 GPU to 76.8 MHz),
    // even when guest CPU exceeds 22 ms, foreground spin yields trigger, background FS/loader threads
    // are ready, or alternating 30fps refreshes have 0 or <= 16 draws.
    {
        NativeLoadCpuBoost liveGuard;
        liveGuard.SetEnabled(true);
        for (int i = 0; i < 20; ++i) {
            Require(!liveGuard.ObserveRefresh(/*hadDraws=*/false, /*refreshBoosted=*/true,
                                              /*lowPriorityReady=*/true,
                                              /*refreshElapsedSeconds=*/0.045,
                                              /*loadBoostBudgetSeconds=*/0.011,
                                              /*gpuDrawsInFlight=*/false,
                                              /*foregroundBlackoutYielded=*/false,
                                              /*drawCount=*/0U,
                                              /*foregroundSpinYielded=*/true,
                                              /*opaqueBlackoutActive=*/false,
                                              /*sysClkActive=*/false),
                    "non-blackout 0-draw refresh must never engage FastLoad");
            Require(!liveGuard.ObserveRefresh(/*hadDraws=*/true, /*refreshBoosted=*/true,
                                              /*lowPriorityReady=*/true,
                                              /*refreshElapsedSeconds=*/0.035,
                                              /*loadBoostBudgetSeconds=*/0.011,
                                              /*gpuDrawsInFlight=*/true,
                                              /*foregroundBlackoutYielded=*/false,
                                              /*drawCount=*/8U,
                                              /*foregroundSpinYielded=*/true,
                                              /*opaqueBlackoutActive=*/false,
                                              /*sysClkActive=*/false),
                    "non-blackout low-draw refresh must never engage spinner FastLoad");
        }
        // Exiting blackout must immediately drop an active blackout spinner lease.
        Require(!liveGuard.ObserveRefresh(true, false, false, 0.030, 0.011, true, false, 8U, false,
                                          /*opaqueBlackoutActive=*/true, /*sysClkActive=*/false),
                "blackout spinner arms on refresh 1");
        Require(liveGuard.ObserveRefresh(true, false, false, 0.030, 0.011, true, false, 8U, false,
                                         /*opaqueBlackoutActive=*/true, /*sysClkActive=*/false) &&
                    liveGuard.Wanted() && liveGuard.IsSpinnerActive(),
                "blackout spinner engages on refresh 2 inside genuine opaque blackout");
        Require(liveGuard.ShouldReleaseForTrackedDraws(4U, /*opaqueBlackoutActive=*/false),
                "ShouldReleaseForTrackedDraws must drop FastLoad on any draw once blackout ends");
        Require(!liveGuard.ObserveRefresh(true, false, false, 0.030, 0.011, true, false, 8U, false,
                                          /*opaqueBlackoutActive=*/false, /*sysClkActive=*/false) &&
                    !liveGuard.Wanted() && !liveGuard.IsSpinnerActive(),
                "leaving opaque blackout must immediately drop active spinner FastLoad");
    }

    // Zero-draw refreshes while GPU draws are still in flight must NEVER bypass
    // gpuDrawsInFlight / kGpuDrainGraceRefreshes via the spinner path.
    {
        NativeLoadCpuBoost zeroDrawInFlight;
        zeroDrawInFlight.SetEnabled(true);
        for (int i = 0; i < 10; ++i) {
            Require(!zeroDrawInFlight.ObserveRefresh(/*hadDraws=*/false, /*refreshBoosted=*/false,
                                                     /*lowPriorityReady=*/false,
                                                     /*refreshElapsedSeconds=*/0.030,
                                                     /*loadBoostBudgetSeconds=*/0.011,
                                                     /*gpuDrawsInFlight=*/true,
                                                     /*foregroundBlackoutYielded=*/false,
                                                     /*drawCount=*/0U,
                                                     /*foregroundSpinYielded=*/true,
                                                     /*opaqueBlackoutActive=*/true,
                                                     /*sysClkActive=*/false),
                    "0-draw refresh with GPU draws in flight must not engage spinner FastLoad");
        }
    }

    // When sys-clk is active, gameplay FastLoad must never engage (even inside opaque blackout)
    // and must immediately drop if already active.
    {
        NativeLoadCpuBoost sysClkGuard;
        sysClkGuard.SetEnabled(true);
        Require(sysClkGuard.ObserveRefresh(false, false, false, 0.040, 0.011, false, true, 0U, true,
                                           /*opaqueBlackoutActive=*/true, /*sysClkActive=*/false),
                "blackout slow stall engages without sys-clk");
        Require(!sysClkGuard.ObserveRefresh(false, false, false, 0.040, 0.011, false, true, 0U, true,
                                            /*opaqueBlackoutActive=*/true, /*sysClkActive=*/true) &&
                    !sysClkGuard.Wanted(),
                "sys-clk active must immediately drop gameplay FastLoad");
        for (int i = 0; i < 10; ++i) {
            Require(!sysClkGuard.ObserveRefresh(true, false, false, 0.035, 0.011, false, true, 8U, true,
                                                /*opaqueBlackoutActive=*/true, /*sysClkActive=*/true),
                    "sys-clk active must never engage spinner FastLoad");
        }
    }

    std::puts("sm3dl_native_load_cpu_boost_tests: ok");
    return 0;
}
