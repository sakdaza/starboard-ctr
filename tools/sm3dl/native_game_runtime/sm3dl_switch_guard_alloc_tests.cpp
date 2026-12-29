// Allocator with guard pages (sm3dl_switch_guard_alloc.h): reading of
// config/guard_alloc, object position in the page and the FIFO quarantine.
#include "sm3dl_switch_guard_alloc.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace Sm3dlNativeGame::GuardAlloc;

void Require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "sm3dl_switch_guard_alloc_tests: " << message << '\n';
        std::exit(1);
    }
}

void TestParse() {
    Config config;
    Require(ParseConfig("", config) && config.MinSize == 57U && config.MaxSize == 72U &&
                config.QuarantineBlocks == 131072U && config.MaxLive == 32768U &&
                config.GuardMode == Mode::Canary,
            "empty file must be the default 57..72 / 131072 / 32768 canario");
    Require(ParseConfig("57 72 100 2000", config) && config.QuarantineBlocks == 100U &&
                config.MaxLive == 2000U,
            "quarantine and live cap");
    Require(ParseConfig("40 96\r\n", config) && config.MinSize == 40U && config.MaxSize == 96U &&
                config.QuarantineBlocks == 131072U,
            "range only keeps the default quarantine");
    Require(ParseConfig("57 72 32768 32768 pagina", config) && config.GuardMode == Mode::Page &&
                config.QuarantineBlocks == kMaxPageQuarantine,
            "page mode must clamp the quarantine (32768 closed pages broke audio and FS)");
    Require(ParseConfig("57 72 2000 100 pagina", config) && config.QuarantineBlocks == 2000U,
            "page mode below the clamp is kept");
    Require(ParseConfig("57 72 32768 32768 page", config) && config.GuardMode == Mode::Page,
            "the English word page selects page mode");
    Require(ParseConfig("57 72 32768 32768 pagina", config) && ParseConfig("57 72 canary", config) &&
                config.GuardMode == Mode::Canary,
            "the English word canary selects canary mode");
    Require(ParseConfig("57 72 canar", config) == false && ParseConfig("57 72 pages", config) == false,
            "a mode word must match a whole word");
    Require(ParseConfig("57 72 canario", config) && config.GuardMode == Mode::Canary &&
                config.QuarantineBlocks == 131072U,
            "mode right after the range");
    Require(ParseConfig("57 72 1 1 pagin", config) == false, "unknown mode");
    Require(ParseConfig("57 72 1 1 canario 5", config) == false, "number after the mode");
    Require(ParseConfig("1 3969 0 1 pagina", config) == false, "max past the header must be rejected");
    Require(ParseConfig("1 3968 0 1 pagina", config), "max right after the header is fine");
    Require(ParseConfig("72 57", config) == false, "min > max must be rejected");
    Require(ParseConfig("0 72", config) == false, "min 0 must be rejected");
    Require(ParseConfig("57 72 x", config) == false, "garbage must be rejected");
    Require(ParseConfig("57 72 16 9 1", config) == false, "a fifth field must be rejected");
    Require(ParseConfig("99999999999999999999999 72", config) == false, "overflow");
    Require(ParseConfig("8 16 0", config) && config.QuarantineBlocks == 0U, "no quarantine");
}

void TestLayout() {
    const Config config;
    // The corrupted chunk of tours 16-20: 0x50 bytes = requests of 57 to 72.
    Require(!InRange(config, 56U) && InRange(config, 57U) && InRange(config, 72U) &&
                !InRange(config, 73U),
            "default range must be exactly the 0x50 chunk class");
    for (size_t size = 1; size <= kPageSize - sizeof(BlockHeader); ++size) {
        const size_t offset = ObjectOffset(size);
        // devkitA64: malloc(n >= 32) = _memalign_r(32, n).
        Require(offset % kAlignment == 0U, "object must stay 32-byte aligned");
        Require(offset + size <= kPageSize && kPageSize - (offset + size) < kAlignment,
                "object must end less than 32 bytes before the guard page");
        Require(offset >= sizeof(BlockHeader), "object must not overlap the header");
        Require(UsableSize(size) >= size && offset + UsableSize(size) == kPageSize,
                "usable size must reach the guard page");
    }
    Require(!InRange(config, 0U), "size 0 is never guarded");
}

void TestCanary() {
    uint8_t object[72];
    uint8_t snapshot[72];
    for (size_t index = 0; index < sizeof(object); ++index) {
        object[index] = snapshot[index] = static_cast<uint8_t>(index * 7U);
    }
    ChangedRange ranges[2];
    size_t changed = 99;
    Require(FindCanaryChanges(object, snapshot, sizeof(object), ranges, 2U, changed) == 0U &&
                changed == 0U,
            "untouched object");
    // The write of tours 16-20: 0x00ed5391'0000001a at byte 8.
    const uint8_t write[8] = {0x1a, 0, 0, 0, 0x91, 0x53, 0xed, 0};
    for (size_t index = 0; index < 8U; ++index) object[8U + index] = write[index];
    object[70] = static_cast<uint8_t>(snapshot[70] + 1U);
    object[0] = static_cast<uint8_t>(snapshot[0] + 1U);
    const size_t count = FindCanaryChanges(object, snapshot, sizeof(object), ranges, 2U, changed);
    Require(count == 2U && ranges[0].Begin == 0U && ranges[0].End == 1U && ranges[1].Begin == 8U &&
                ranges[1].End == 16U && changed == 10U,
            "ranges are merged and capped; every changed byte is counted");
    Require(sizeof(CanaryHeader) == 384U, "canary header is 384 bytes");
    Config config;
    Require(ParseConfig("57 129 1 1 canario", config) == false,
            "canary range must fit the snapshot");
    Require(ParseConfig("57 129 1 1 pagina", config), "page mode has no snapshot limit");

    uintptr_t storage[2];
    PointerRing ring(storage, 2U);
    uintptr_t evicted = 0;
    Require(!ring.Push(10U, evicted) && !ring.Push(20U, evicted), "fill");
    Require(ring.Push(30U, evicted) && evicted == 10U && ring.Count() == 2U, "fifo");
    Require(ring.Push(40U, evicted) && evicted == 20U, "fifo again");
    uintptr_t popped = 0;
    Require(ring.Pop(popped) && popped == 30U && ring.Count() == 1U, "pointer ring pop oldest");
    Require(ring.Pop(popped) && popped == 40U && ring.Count() == 0U, "pointer ring pop next");
    Require(!ring.Pop(popped) && ring.Count() == 0U, "pointer ring empty pop");
    PointerRing none(nullptr, 0U);
    Require(none.Push(5U, evicted) && evicted == 5U, "zero capacity");
    Require(!none.Pop(popped), "zero capacity pop");
}

void TestQuarantine() {
    std::vector<QuarantineEntry> storage(3);
    QuarantineRing ring(storage.data(), storage.size());
    QuarantineEntry evicted;
    for (uint64_t serial = 1; serial <= 3; ++serial) {
        QuarantineEntry entry;
        entry.Page = 0x10000U * serial;
        entry.Serial = serial;
        Require(!ring.Push(entry, evicted), "no eviction before full");
    }
    Require(ring.Count() == 3U, "count after fill");
    QuarantineEntry fourth;
    fourth.Page = 0x40000U;
    fourth.Serial = 4;
    Require(ring.Push(fourth, evicted) && evicted.Serial == 1U, "oldest leaves first");
    Require(ring.Find(0x10000U) == nullptr, "evicted block is no longer found");
    const QuarantineEntry* hit = ring.Find(0x20000U + kPageSize + 8U);
    Require(hit != nullptr && hit->Serial == 2U, "address in the slack page finds its block");
    Require(ring.Find(0x40000U + kBlockBytes) == nullptr, "end is exclusive");
    Require(ring.Find(0x40000U + kBlockBytes - 1U) != nullptr, "last byte is inside");

    // Drain quarantine on exit: FIFO order and Find() clears completely.
    QuarantineEntry drained;
    Require(ring.Pop(drained) && drained.Serial == 2U && ring.Count() == 2U, "drain 1");
    Require(ring.Pop(drained) && drained.Serial == 3U && ring.Count() == 1U, "drain 2");
    Require(ring.Pop(drained) && drained.Serial == 4U && ring.Count() == 0U, "drain 3");
    Require(!ring.Pop(drained) && ring.Find(0x40000U) == nullptr, "empty after full drain");

    QuarantineRing none(nullptr, 0U);
    Require(none.Push(fourth, evicted) && evicted.Serial == 4U,
            "zero capacity releases the block at once");
    Require(!none.Pop(drained), "zero capacity pop");
}

void TestBenchCrashReporting() {
    char rawPath[kBenchPathCapacity];
    std::memset(rawPath, 0x5A, sizeof(rawPath));
    Require(StripSdmcPrefixForRawFs("sdmc:/switch/sm3dl/config/bench_return_nro",
                                    rawPath, sizeof(rawPath)),
            "strip sdmc prefix");
    Require(std::string(rawPath) == "/switch/sm3dl/config/bench_return_nro",
            "stripped path matches");
    // Tail bytes beyond NUL must be zeroed for libnx raw FS IPC.
    Require(rawPath[kBenchPathCapacity - 1U] == '\0', "tail bytes zeroed");

    Require(StripSdmcPrefixForRawFs("/switch/starboard_bench/status.txt",
                                    rawPath, sizeof(rawPath)) &&
                std::string(rawPath) == "/switch/starboard_bench/status.txt",
            "leading slash preserved");
    Require(!StripSdmcPrefixForRawFs("relative/path", rawPath, sizeof(rawPath)),
            "relative path rejected");
    Require(!StripSdmcPrefixForRawFs("sdmc:/too/long", rawPath, 6U),
            "overflow path rejected");

    char body[256];
    const size_t written = FormatBenchCrashStatus(
        body, sizeof(body), "job-42\nignored", "sm3dl",
        0x0000000012345678ULL, 0x92000047ULL, 0x710004abc0ULL);
    const std::string expected =
        "state=crashed\n"
        "id=job-42 ignored\n"
        "app=sm3dl\n"
        "far=0x12345678\n"
        "esr=0x92000047\n"
        "pc=0x710004abc0\n";
    Require(written == expected.size() && std::string(body) == expected,
            "bench crash status formatting");

    char tiny[20];
    const size_t tinyWritten = FormatBenchCrashStatus(
        tiny, sizeof(tiny), "j", "sm3dl", 0U, 0U, 0U);
    Require(tinyWritten == sizeof(tiny) - 1U && tiny[sizeof(tiny) - 1U] == '\0',
            "bench crash status truncates safely");

    ResetBenchCrashStateForTest();
    Require(!BenchCrashStateForTest().Armed, "bench crash starts disarmed");
    ArmBenchCrashReport("bench-99", "sm3dl",
                        "sdmc:/switch/sm3dl/config/bench_return_nro",
                        "sdmc:/switch/sm3dl/config/bench_job_id");
    const BenchCrashStateSnapshot snap = BenchCrashStateForTest();
    Require(snap.Armed &&
                std::string(snap.JobId) == "bench-99" &&
                std::string(snap.AppSlug) == "sm3dl" &&
                std::string(snap.ReturnNroPath) == "/switch/sm3dl/config/bench_return_nro" &&
                std::string(snap.JobIdPath) == "/switch/sm3dl/config/bench_job_id",
            "bench crash arm caches fixed static buffers");
    ResetBenchCrashStateForTest();
    Require(!BenchCrashStateForTest().Armed, "bench crash reset");
}

} // namespace

int main() {
    TestParse();
    TestLayout();
    TestQuarantine();
    TestCanary();
    TestBenchCrashReporting();
    std::cout << "sm3dl_switch_guard_alloc_tests: ok\n";
    return 0;
}
