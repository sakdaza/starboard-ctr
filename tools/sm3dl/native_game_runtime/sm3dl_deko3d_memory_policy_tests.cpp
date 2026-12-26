// deko3d warm reserves are memalign()ed from the newlib heap: the full tier
// must follow the heap capacity, not InfoType_TotalMemorySize (docked 1080p
// std::bad_alloc on a 1536 MiB heap inside a 3285 MiB process).
#include "fast/backends/gfx_deko3d_memory_policy.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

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
    CHECK(full.PackBudgetBytes == 1152ULL * kMiB);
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

// A fake heap for the memory block handoff: hands out real aligned memory
// until `budget` allocations are spent, records what was freed.
struct FakeHeap {
    int Budget = 1 << 30;
    int Live = 0;
    std::vector<size_t> Alignments;
    std::vector<size_t> Sizes;
    void* Alloc(size_t alignment, size_t size) {
        if (Budget-- <= 0) {
            return nullptr;
        }
        Alignments.push_back(alignment);
        Sizes.push_back(size);
        ++Live;
        return std::aligned_alloc(alignment, AlignAllocationBytes(size, alignment));
    }
    void Release(void* mem) {
        if (mem != nullptr) {
            --Live;
            std::free(mem);
        }
    }
};

auto AllocOf(FakeHeap& heap) {
    return [&heap](size_t alignment, size_t size) { return heap.Alloc(alignment, size); };
}
auto ReleaseOf(FakeHeap& heap) {
    return [&heap](void* mem) { heap.Release(mem); };
}

static_assert(AlignAllocationBytes(1U, kBlockStorageAlignment) == kBlockStorageAlignment);
static_assert(AlignAllocationBytes(0x2001U, kBlockStorageAlignment) == 0x3000U);
static_assert(AlignAllocationBytes(80U, 16U) == 80U && AlignAllocationBytes(81U, 16U) == 96U);
static_assert(AlignAllocationBytes(7U, 0U) == 7U && AlignAllocationBytes(7U, 1U) == 7U);

// dkMemBlockCreate's two allocations (MemBlock object, then storage) are both
// served from the reserve; nothing is left for the leftover release.
void HandoffServesTheObjectAndTheStorage() {
    FakeHeap heap;
    const size_t bytes = 24U << 20; // a large HD pack replacement staging block
    BlockAllocHandoff handoff = ReserveBlockAlloc(bytes, AllocOf(heap), ReleaseOf(heap));
    CHECK(handoff.Armed());
    CHECK(heap.Live == 2);
    CHECK(heap.Alignments.size() == 2U && heap.Alignments[0] == kBlockObjectReserveAlignment &&
          heap.Alignments[1] == kBlockStorageAlignment);
    CHECK(heap.Sizes[1] == bytes);
    void* storage = handoff.Storage;
    void* object = handoff.Object;
    CHECK(handoff.Take(16U, 80U) == object);
    CHECK(handoff.Take(kBlockStorageAlignment, bytes) == storage);
    // Each reservation is handed over once.
    CHECK(handoff.Take(16U, 80U) == nullptr);
    CHECK(handoff.Take(kBlockStorageAlignment, bytes) == nullptr);
    CHECK(!ReleaseBlockAllocLeftovers(handoff, ReleaseOf(heap)));
    CHECK(heap.Live == 2); // deko3d owns both now
    heap.Release(object);
    heap.Release(storage);
    CHECK(heap.Live == 0);
}

// The storage request is matched whatever order deko3d asks in; requests the
// reserve does not cover (larger, more strictly aligned) are not served.
void HandoffMatchesOnlyCoveredRequests() {
    FakeHeap heap;
    BlockAllocHandoff handoff = ReserveBlockAlloc(0x3000U, AllocOf(heap), ReleaseOf(heap));
    CHECK(handoff.Armed() && handoff.StorageBytes == 0x3000U);
    CHECK(handoff.Take(kBlockStorageAlignment, 0x4000U) == nullptr);     // larger than reserved
    CHECK(handoff.Take(2U * kBlockStorageAlignment, 0x3000U) == nullptr); // stricter alignment
    CHECK(handoff.Take(32U, 64U) == nullptr);                             // object more strictly aligned
    CHECK(handoff.Take(16U, kBlockObjectReserveBytes + 1U) == nullptr);   // too big for the object reserve
    CHECK(handoff.Take(16U, 0x3000U) == nullptr);                         // storage-sized, not storage-aligned
    CHECK(handoff.Take(kBlockStorageAlignment, 0U) == nullptr);
    CHECK(handoff.Take(kBlockStorageAlignment, 0x3000U) != nullptr);      // storage first
    CHECK(handoff.Take(8U, 48U) != nullptr);
    CHECK(handoff.Object == nullptr && handoff.Storage == nullptr);
}

// A full heap fails the reservation, not dkMemBlockCreate: nothing is kept.
void FullHeapFailsTheReservationAndLeaksNothing() {
    FakeHeap noObject;
    noObject.Budget = 0;
    BlockAllocHandoff a = ReserveBlockAlloc(16U << 20, AllocOf(noObject), ReleaseOf(noObject));
    CHECK(!a.Armed() && a.Object == nullptr && a.Storage == nullptr && noObject.Live == 0);

    FakeHeap noStorage;
    noStorage.Budget = 1; // the object fits, the 16 MiB storage does not
    BlockAllocHandoff b = ReserveBlockAlloc(16U << 20, AllocOf(noStorage), ReleaseOf(noStorage));
    CHECK(!b.Armed() && b.Object == nullptr && b.Storage == nullptr && noStorage.Live == 0);
    CHECK(b.Take(16U, 80U) == nullptr);

    FakeHeap zero;
    BlockAllocHandoff c = ReserveBlockAlloc(0U, AllocOf(zero), ReleaseOf(zero));
    CHECK(!c.Armed() && zero.Live == 0 && zero.Sizes.empty());
}

// When deko3d does not use the reserve (dkMemBlockCreate failed before it,
// or allocated differently), the leftovers are freed and reported.
void LeftoversAreFreed() {
    FakeHeap heap;
    BlockAllocHandoff handoff = ReserveBlockAlloc(1U << 20, AllocOf(heap), ReleaseOf(heap));
    CHECK(handoff.Armed() && heap.Live == 2);
    void* object = handoff.Take(16U, 96U);
    CHECK(object != nullptr);
    CHECK(ReleaseBlockAllocLeftovers(handoff, ReleaseOf(heap)));
    CHECK(heap.Live == 1 && !handoff.Armed() && handoff.StorageBytes == 0U);
    heap.Release(object);
    CHECK(heap.Live == 0);
}

} // namespace

int main() {
    HeapSmallerThanProcessSelectsLeanTier();
    FullTitleOverrideHeapKeepsFullTier();
    UnknownValuesFallBackToTheKnownOne();
    LeanTierPinsAtMostAQuarterOfA1536MiBHeap();
    PinnedBytesCountsSlabsStagingAndStream();
    HandoffServesTheObjectAndTheStorage();
    HandoffMatchesOnlyCoveredRequests();
    FullHeapFailsTheReservationAndLeaksNothing();
    LeftoversAreFreed();
    if (gFailures != 0) {
        std::fprintf(stderr, "sm3dl_deko3d_memory_policy_tests: %d failure(s)\n", gFailures);
        return 1;
    }
    std::printf("sm3dl_deko3d_memory_policy_tests passed\n");
    return 0;
}
