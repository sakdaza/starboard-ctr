#pragma once

// How much RAM the deko3d backend may pin in boot-time warm reserves (image,
// geometry and staging slabs, per-slot stream blocks) and how large the HD
// texture-pack residency budget may grow.
//
// dkMemBlockCreate without a storage pointer memalign()s every block from the
// newlib heap, so the limit is the heap [fake_heap_start, fake_heap_end), not
// InfoType_TotalMemorySize. Hidden Ryujinx gives the title a 3285 MiB process
// but a 1536 MiB heap: gating the "full title-override RAM" tier on the
// process total pinned ~390 MiB of mostly idle warm slabs (144 MiB of CPU
// cached geometry slabs for <1 MiB of live geometry) plus a 512 MiB pack
// budget inside that heap, and docked 1080p (4.5x targets) peaked at
// 1535.6 MiB and died with std::bad_alloc.
#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__SWITCH__)
#include <switch.h>
extern "C" {
extern char* fake_heap_start;
extern char* fake_heap_end;
}
#endif

namespace Fast::Deko3d::MemoryPolicy {

// Full Title Override sessions on the console (~3.2 GiB heap).
inline constexpr uint64_t kFullRamBytes = 2560ULL << 20;
inline constexpr uint32_t kSlabBytes = 16U << 20;

// The RAM the warm reserves can plan for: the smaller of the process total
// and the heap they are carved from (0 means "unknown" for either).
[[nodiscard]] constexpr uint64_t EffectiveRamBytes(uint64_t processTotalBytes,
                                                   uint64_t heapCapacityBytes) noexcept {
    if (heapCapacityBytes == 0U) {
        return processTotalBytes;
    }
    if (processTotalBytes == 0U) {
        return heapCapacityBytes;
    }
    return std::min(processTotalBytes, heapCapacityBytes);
}

[[nodiscard]] constexpr bool IsFullRam(uint64_t processTotalBytes, uint64_t heapCapacityBytes) noexcept {
    return EffectiveRamBytes(processTotalBytes, heapCapacityBytes) >= kFullRamBytes;
}

struct WarmReserve {
    uint32_t ImageSlabs = 2U;
    uint32_t LargeImageSlabs = 1U;
    uint32_t GeometrySlabs = 1U;
    // Image slabs pre-warmed once an HD texture pack is configured.
    uint32_t HdPackImageSlabs = 0U;
    // Extra 8 MiB CPU-cached staging block for HD pack uploads.
    bool HdPackExtraStaging = false;
    // 0 keeps the backend's applet-mode default per frame slot.
    uint32_t StreamBlockBytes = 0U;
    uint64_t PackBudgetBytes = 256ULL << 20;
};

[[nodiscard]] constexpr WarmReserve ComputeWarmReserve(bool fullRam) noexcept {
    WarmReserve reserve;
    if (fullRam) {
        reserve.ImageSlabs = 4U;
        reserve.LargeImageSlabs = 2U;
        reserve.GeometrySlabs = 9U;
        reserve.HdPackImageSlabs = 10U;
        reserve.HdPackExtraStaging = true;
        reserve.StreamBlockBytes = 10U << 20;
        reserve.PackBudgetBytes = 512ULL << 20;
    }
    return reserve;
}

// Heap bytes pinned at boot with an HD pack (slabs + extra staging + stream
// blocks for `frameSlots`), excluding the residency budget.
[[nodiscard]] constexpr uint64_t PinnedBytesWithPack(const WarmReserve& reserve, uint32_t frameSlots,
                                                     uint32_t defaultStreamBlockBytes) noexcept {
    const uint64_t imageSlabs = std::max(reserve.ImageSlabs, reserve.HdPackImageSlabs);
    const uint64_t slabs = (imageSlabs + reserve.LargeImageSlabs + reserve.GeometrySlabs) * kSlabBytes;
    const uint64_t staging = reserve.HdPackExtraStaging ? (8ULL << 20) : 0U;
    const uint64_t stream =
        static_cast<uint64_t>(frameSlots) *
        (reserve.StreamBlockBytes != 0U ? reserve.StreamBlockBytes : defaultStreamBlockBytes);
    return slabs + staging + stream;
}

#if defined(__SWITCH__)
[[nodiscard]] inline uint64_t QueryHeapCapacityBytes() noexcept {
    if (fake_heap_start == nullptr || fake_heap_end <= fake_heap_start) {
        return 0U;
    }
    return static_cast<uint64_t>(fake_heap_end - fake_heap_start);
}

[[nodiscard]] inline uint64_t QueryProcessTotalBytes() noexcept {
    uint64_t total = 0U;
    if (R_FAILED(svcGetInfo(&total, InfoType_TotalMemorySize, CUR_PROCESS_HANDLE, 0))) {
        return 0U;
    }
    return total;
}

[[nodiscard]] inline bool QueryFullRam() noexcept {
    return IsFullRam(QueryProcessTotalBytes(), QueryHeapCapacityBytes());
}
#endif

} // namespace Fast::Deko3d::MemoryPolicy
