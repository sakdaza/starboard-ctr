#pragma once

// Switch thread placement (sm3dl_switch_threads.cpp; policy in
// sm3dl_switch_thread_layout.h). Every pthread starts as a service thread
// (priority 0x3B, cores 1|2, in the default layout); the ones that matter request
// their role at their start: render thread, PICA plan worker and host audio
// (the SDL audio thread is recognized by its TIME_CRITICAL request).
//
// Off the Switch everything here is a no-op.

#include "sm3dl_switch_thread_layout.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace Sm3dlNativeGame {

#if defined(__SWITCH__)
// Applies the active layout's priority and core mask for `role` to the
// calling thread and names it in the per-thread perf summary.
void PlaceSwitchThread(SwitchThreadRole role);
// Records the core the calling thread runs on now (render/plan loops call it
// once per command or batch): shows where a floating thread actually ran.
void NoteSwitchThreadCore();
// The layout read from config/thread_layout (once; fixed when absent).
SwitchThreadLayoutConfig ActiveSwitchThreadLayout();
// " threads: layout=fixed game=cpu%@cores ..." for logs/perf.txt: CPU share
// of each registered thread since the previous call and, for threads that
// note their core, the cores they were seen on.
std::string SwitchThreadPerfSummary();
// Updates the registered PicaPlan worker thread's core mask at runtime when
// the comparison cycle toggles `plan0`.
void ApplySwitchPicaPlanAbToggle(bool toggled);
// Priority inheritance and Core-2 pinning for StepPrePrepare while Render
// (0x2C, Core 2) blocks on its completion: temporarily pins the worker to
// Core 2 and raises it from 0x2D to 0x2C so it migrates off Core 1 (Audio+GX)
// immediately, then restores its normal StepPrePrepare priority and core mask.
void BoostSwitchStepPrePreparePriority(uint32_t threadHandle, bool boost) noexcept;
// Hang watchdog: handles and roles of the registered threads, without
// blocking (try_lock; 0 if the registry is busy) and without allocating.
size_t SnapshotSwitchThreads(uint32_t* handles, SwitchThreadRole* roles, size_t capacity) noexcept;
// Exit-time leak detector: returns the count of live non-main worker threads
// created via pthread_create or threadCreate (excluding the main Game thread
// and any optional excluded thread handle).
[[nodiscard]] size_t CountLiveSwitchWorkerThreads(uint32_t excludeHandle = 0U) noexcept;
// Diagnostic summary of any live non-main worker threads (empty when 0).
[[nodiscard]] std::string DescribeLiveSwitchWorkerThreads(uint32_t excludeHandle = 0U);
#else
inline void PlaceSwitchThread(SwitchThreadRole) {}
inline void NoteSwitchThreadCore() {}
inline SwitchThreadLayoutConfig ActiveSwitchThreadLayout() { return {}; }
inline std::string SwitchThreadPerfSummary() { return {}; }
inline void ApplySwitchPicaPlanAbToggle(bool) {}
inline void BoostSwitchStepPrePreparePriority(uint32_t, bool) noexcept {}
[[nodiscard]] inline size_t CountLiveSwitchWorkerThreads(uint32_t = 0U) noexcept { return 0U; }
[[nodiscard]] inline std::string DescribeLiveSwitchWorkerThreads(uint32_t = 0U) { return {}; }
#endif

// Pure, host-testable exit-time live-worker filtering & diagnostic formatting.
struct SwitchWorkerAccountingState {
    bool ThreadAccounted = false;
    bool ThreadRegistered = false;
};

// Models libnx's nested threadCreate -> RunThreadEntry -> pthread_wrapper ->
// RunPlaced -> pthread_exit() flow: acquiring twice on the same thread counts
// once, and releasing from either RunPlaced's exit guard, a pthread_key
// destructor, or RunThreadEntry's exit guard decrements and unregisters once.
[[nodiscard]] constexpr bool TryAcquireSwitchWorkerAccounting(
    SwitchWorkerAccountingState& threadState, size_t& liveWorkers) noexcept {
    if (threadState.ThreadAccounted) {
        return false;
    }
    threadState.ThreadAccounted = true;
    threadState.ThreadRegistered = true;
    ++liveWorkers;
    return true;
}

[[nodiscard]] constexpr bool TryReleaseSwitchWorkerAccounting(
    SwitchWorkerAccountingState& threadState, size_t& liveWorkers) noexcept {
    if (!threadState.ThreadAccounted) {
        return false;
    }
    threadState.ThreadAccounted = false;
    threadState.ThreadRegistered = false;
    if (liveWorkers > 0U) {
        --liveWorkers;
    }
    return true;
}

struct SwitchLiveWorkerSnapshot {
    uint32_t ThreadHandle = 0U;
    SwitchThreadRole Role = SwitchThreadRole::Service;
};

[[nodiscard]] inline bool IsCountedLiveWorkerRecord(
    uint32_t handle, SwitchThreadRole role, uint32_t selfHandle,
    uint32_t mainThreadHandle, uint32_t excludeHandle = 0U) noexcept {
    if (handle == 0U || handle == selfHandle ||
        (mainThreadHandle != 0U && handle == mainThreadHandle) ||
        (excludeHandle != 0U && handle == excludeHandle) ||
        role == SwitchThreadRole::Game) {
        return false;
    }
    return true;
}

[[nodiscard]] inline size_t ResolveLiveSwitchWorkerCount(
    size_t atomicLiveWorkers, bool excludeHandleMatchedRecord,
    size_t liveRecordCount) noexcept {
    const size_t adjustedAtomic =
        (excludeHandleMatchedRecord && atomicLiveWorkers > 0U)
            ? (atomicLiveWorkers - 1U)
            : atomicLiveWorkers;
    return liveRecordCount > adjustedAtomic ? liveRecordCount : adjustedAtomic;
}

[[nodiscard]] inline std::string FormatLiveSwitchWorkerThreads(
    size_t atomicLiveWorkers, const SwitchLiveWorkerSnapshot* entries,
    size_t entryCount, uint32_t selfHandle, uint32_t mainThreadHandle,
    uint32_t excludeHandle = 0U) {
    size_t liveRecords = 0U;
    bool excludeMatched = false;
    std::string listed;
    for (size_t i = 0U; entries != nullptr && i < entryCount; ++i) {
        const auto& e = entries[i];
        if (e.ThreadHandle == 0U) {
            continue;
        }
        if (excludeHandle != 0U && e.ThreadHandle == excludeHandle &&
            e.Role != SwitchThreadRole::Game && e.ThreadHandle != selfHandle &&
            (mainThreadHandle == 0U || e.ThreadHandle != mainThreadHandle)) {
            excludeMatched = true;
            continue;
        }
        if (!IsCountedLiveWorkerRecord(e.ThreadHandle, e.Role, selfHandle,
                                       mainThreadHandle, excludeHandle)) {
            continue;
        }
        if (liveRecords != 0U) {
            listed.append(", ");
        }
        listed.append(SwitchThreadRoleName(e.Role));
        listed.append(":0x");
        static constexpr char kHex[] = "0123456789abcdef";
        char digits[8];
        size_t n = 0U;
        uint32_t v = e.ThreadHandle;
        do {
            digits[n++] = kHex[v & 0xFU];
            v >>= 4U;
        } while (v != 0U);
        while (n != 0U) {
            listed.push_back(digits[--n]);
        }
        ++liveRecords;
    }
    const size_t total =
        ResolveLiveSwitchWorkerCount(atomicLiveWorkers, excludeMatched, liveRecords);
    if (total == 0U) {
        return {};
    }
    std::string out = "count=" + std::to_string(total);
    if (!listed.empty()) {
        out.append(" [");
        out.append(listed);
        out.push_back(']');
    }
    if (total > liveRecords) {
        out.append(" (+");
        out.append(std::to_string(total - liveRecords));
        out.append(" untracked)");
    }
    return out;
}

} // namespace Sm3dlNativeGame
