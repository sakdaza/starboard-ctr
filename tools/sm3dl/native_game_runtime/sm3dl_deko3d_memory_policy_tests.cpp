// deko3d warm reserves are memalign()ed from the newlib heap: the full tier
// must follow the heap capacity, not InfoType_TotalMemorySize (docked 1080p
// std::bad_alloc on a 1536 MiB heap inside a 3285 MiB process).
#include "fast/backends/gfx_deko3d_memory_policy.h"

#include <cstdint>
#include <cstdio>

namespace {

using namespace Fast::Deko3d::MemoryPolicy;

int gFailures = 0;

void Check(bool ok, const char* what, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
        ++gFailures;
    }
}
#define CHECK(expr) Check((expr), #expr, __LINE__)

constexpr uint64_t kMiB = 1ULL << 20;
constexpr uint64_t kRyujinxProcess = 3285ULL * kMiB;
constexpr uint64_t kRyujinxHeap = 1536ULL * kMiB;
constexpr uint64_t kConsoleHeap = 3200ULL * kMiB;
constexpr uint32_t kSlots = 3U;
constexpr uint32_t kAppletStream = 4U << 20;

static_assert(!IsFullRam(kRyujinxProcess, kRyujinxHeap));
static_assert(IsFullRam(kRyujinxProcess, kConsoleHeap));

void HeapSmallerThanProcessSelectsLeanTier() {
    CHECK(EffectiveRamBytes(kRyujinxProcess, kRyujinxHeap) == kRyujinxHeap);
    CHECK(!IsFullRam(kRyujinxProcess, kRyujinxHeap));
}

void FullTitleOverrideHeapKeepsFullTier() {
    CHECK(IsFullRam(kRyujinxProcess, kConsoleHeap));
    const WarmReserve full = ComputeWarmReserve(true);
    CHECK(full.ImageSlabs == 4U && full.LargeImageSlabs == 2U && full.GeometrySlabs == 9U);
    CHECK(full.HdPackImageSlabs == 10U && full.HdPackExtraStaging);
    CHECK(full.PackBudgetBytes == 512ULL * kMiB);
    CHECK(full.StreamBlockBytes == (10U << 20));
}

void UnknownValuesFallBackToTheKnownOne() {
    CHECK(IsFullRam(kRyujinxProcess, 0U));
    CHECK(!IsFullRam(0U, kRyujinxHeap));
    CHECK(!IsFullRam(0U, 0U));
    CHECK(!IsFullRam(kFullRamBytes - 1U, kConsoleHeap));
    CHECK(IsFullRam(kFullRamBytes, kFullRamBytes));
}

void LeanTierPinsAtMostAQuarterOfA1536MiBHeap() {
    const WarmReserve lean = ComputeWarmReserve(IsFullRam(kRyujinxProcess, kRyujinxHeap));
    CHECK(lean.ImageSlabs == 2U && lean.LargeImageSlabs == 1U && lean.GeometrySlabs == 1U);
    CHECK(lean.HdPackImageSlabs == 0U && !lean.HdPackExtraStaging);
    CHECK(lean.StreamBlockBytes == 0U);
    CHECK(lean.PackBudgetBytes == 256ULL * kMiB);
    const uint64_t pinned = PinnedBytesWithPack(lean, kSlots, kAppletStream) + lean.PackBudgetBytes;
    CHECK(pinned <= kRyujinxHeap / 4U);
    // The old full tier on that heap pinned ~886 MiB (58% of it).
    const WarmReserve full = ComputeWarmReserve(true);
    const uint64_t oldPinned = PinnedBytesWithPack(full, kSlots, kAppletStream) + full.PackBudgetBytes;
    CHECK(oldPinned > kRyujinxHeap / 2U);
    CHECK(oldPinned - pinned >= 500ULL * kMiB);
}

void PinnedBytesCountsSlabsStagingAndStream() {
    // (10 image + 2 large + 9 geometry) * 16 MiB + 8 MiB + 3 * 10 MiB.
    CHECK(PinnedBytesWithPack(ComputeWarmReserve(true), kSlots, kAppletStream) ==
          (21U * 16U + 8U + 30U) * kMiB);
    // (2 image + 1 large + 1 geometry) * 16 MiB + 3 * 4 MiB.
    CHECK(PinnedBytesWithPack(ComputeWarmReserve(false), kSlots, kAppletStream) == (4U * 16U + 12U) * kMiB);
}

} // namespace

int main() {
    HeapSmallerThanProcessSelectsLeanTier();
    FullTitleOverrideHeapKeepsFullTier();
    UnknownValuesFallBackToTheKnownOne();
    LeanTierPinsAtMostAQuarterOfA1536MiBHeap();
    PinnedBytesCountsSlabsStagingAndStream();
    if (gFailures != 0) {
        std::fprintf(stderr, "sm3dl_deko3d_memory_policy_tests: %d failure(s)\n", gFailures);
        return 1;
    }
    std::printf("sm3dl_deko3d_memory_policy_tests passed\n");
    return 0;
}
