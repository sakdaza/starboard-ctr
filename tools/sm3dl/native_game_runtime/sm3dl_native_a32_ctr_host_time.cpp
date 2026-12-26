// CTR host services: the RTC published in the shared page (0x1FF81000).
//
// CTR SDK titles read the wall clock through nn::fnd::DateTime::GetNow:
// svcGetSystemTick, then the DateTime slot selected by bit 0 of
// date_time_counter (0x1FF81000) at 0x1FF81020 + slot * 0x20:
//   +0x00 u64 date_time    ms since 1900-01-01 00:00:00, local time
//   +0x08 u64 update_tick  system tick at which date_time was sampled
//   +0x10 u64 tick_to_second_coefficient  (268111856, the ARM11 clock)
//   +0x18 u64 tick_offset  (0)
// and extrapolate date_time + (tick - update_tick) / coefficient. The
// kernel/PTM write the inactive slot and then bump the counter.
//
// Epoch: the 3DS shared page epoch is exact Gregorian 1900-01-01 00:00:00,
// which is 36524 days (3155673600000 ms) before 2000-01-01 00:00:00 (1900 is
// not a Gregorian leap year) and 25567 days (2208988800 s) before the Unix
// epoch 1970-01-01 00:00:00. At CRT startup (.init_array), the CTR SDK
// initializes nn::fnd::DateTime::MIN to -3155673600000 ms (-36524 days from
// 2000-01-01). DateTime::GetNow wraps (shared_page_ms - 3155673600000) modulo
// 36525 days (the 2000..2099 span, which includes leap year 2000) and then
// adds DateTime::MIN (-3155673600000) back, so every date in 2000..2099 maps
// cleanly to (shared_page_ms - 3155673600000) ms since 2000-01-01.
#include "sm3dl_native_a32_ctr_host_internal.h"

#include <ctime>

#if defined(__SWITCH__)
// Only libnx's umbrella <switch.h> wraps its C headers in extern "C".
extern "C" {
#include <switch/services/time.h>
}
#endif

#include <algorithm>
#include <atomic>
#include <bit>

namespace Sm3dlNativeGame {
namespace {

constexpr uint32_t kSharedPageAddress = 0x1FF81000U;
constexpr uint32_t kSharedPageDateTimeCounter = kSharedPageAddress + 0x00U;
constexpr uint32_t kSharedPageDateTimeSlots = kSharedPageAddress + 0x20U;
constexpr uint32_t kSharedPageDateTimeSlotSize = 0x20U;
// Exact Gregorian seconds from 1900-01-01 00:00:00 to 1970-01-01 00:00:00:
// 36524 days (1900..2000; 1900 is not a leap year) minus 10957 days
// (1970..2000) = 25567 days = 2208988800 seconds.
constexpr int64_t kUnixEpochFromCtrEpochSeconds =
    36524LL * 86400LL - 946684800LL;
static_assert(kUnixEpochFromCtrEpochSeconds == 2208988800LL);

uint64_t TicksToMilliseconds(uint64_t ticks) {
    return (ticks / kCtrArm11TicksPerSecond) * 1000ULL +
           (ticks % kCtrArm11TicksPerSecond) * 1000ULL /
               kCtrArm11TicksPerSecond;
}

// Seconds east of UTC of the host time zone at the given UTC instant.
int64_t HostUtcOffsetSeconds(int64_t utcSeconds) {
#if defined(__SWITCH__)
    // newlib's localtime has no zone on Horizon (TZ is unset); the
    // console's zone rule lives in the time service.
    TimeCalendarTime calendar{};
    TimeCalendarAdditionalInfo info{};
    if (R_SUCCEEDED(timeToCalendarTimeWithMyRule(
            static_cast<u64>(utcSeconds), &calendar, &info))) {
        return info.offset;
    }
    return 0;
#elif defined(_WIN32)
    const std::time_t value = static_cast<std::time_t>(utcSeconds);
    std::tm local{};
    if (localtime_s(&local, &value) != 0) {
        return 0;
    }
    return static_cast<int64_t>(_mkgmtime(&local)) - utcSeconds;
#else
    const std::time_t value = static_cast<std::time_t>(utcSeconds);
    std::tm local{};
    if (localtime_r(&value, &local) == nullptr) {
        return 0;
    }
    return static_cast<int64_t>(local.tm_gmtoff);
#endif
}

// The host's local wall clock in CTR form. On Switch, libnx seeds newlib's
// clock from the user system clock at boot and advances it by the tick.
uint64_t HostLocalDateTimeMilliseconds() {
    const auto now = std::chrono::system_clock::now();
    const int64_t utcMilliseconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch())
            .count();
    const int64_t utcSeconds = utcMilliseconds >= 0
                                   ? utcMilliseconds / 1000
                                   : (utcMilliseconds - 999) / 1000;
    const int64_t localUnixMilliseconds =
        utcMilliseconds + HostUtcOffsetSeconds(utcSeconds) * 1000LL;
    return CtrSharedPageDateTimeFromUnixLocalMilliseconds(localUnixMilliseconds);
}

} // namespace

uint64_t CtrSharedPageDateTimeFromUnixLocalMilliseconds(
    int64_t unixLocalMilliseconds) noexcept {
    const int64_t ctrMs =
        unixLocalMilliseconds + kUnixEpochFromCtrEpochSeconds * 1000LL;
    return ctrMs > 0 ? static_cast<uint64_t>(ctrMs) : 0ULL;
}

uint64_t NativeA32CtrHostServices::CtrDateTimeMilliseconds() const {
    if (mConfig.FixedDateTimeMilliseconds.has_value()) {
        return *mConfig.FixedDateTimeMilliseconds +
               TicksToMilliseconds(mSystemTicks);
    }
    return HostLocalDateTimeMilliseconds();
}

namespace {
// The 3D slider's position (shared page +0x80, a float from 0 to 1; 3dbrew
// "Configuration Memory"): the title draws its right-eye pass with that much
// stereo separation. 0 unless set (Set3dSliderValue).
std::atomic<uint32_t> g3dSliderBits{0U};
constexpr uint32_t kSharedPage3dSlider = kSharedPageAddress + 0x80U;
} // namespace

void SetNativeA32CtrHost3dSlider(float value) noexcept {
    g3dSliderBits.store(std::bit_cast<uint32_t>(std::clamp(value, 0.0F, 1.0F)), std::memory_order_relaxed);
}

bool NativeA32CtrHostServices::RefreshSharedPageDateTime(
    NativeA32Memory& memory, bool force) {
    {
        uint32_t current = 0U;
        const uint32_t wanted = g3dSliderBits.load(std::memory_order_relaxed);
        if (memory.Read32(kSharedPage3dSlider, &current) && current != wanted) {
            (void)memory.WriteHost<uint32_t>(kSharedPage3dSlider, wanted);
        }
    }
    if (!force && mDateTimePublished &&
        mSystemTicks < mNextDateTimeUpdateTick) {
        return true;
    }
    uint32_t counter = 0;
    if (!memory.Read32(kSharedPageDateTimeCounter, &counter)) {
        return false;
    }
    const uint32_t nextCounter = counter + 1U;
    const uint32_t slot = kSharedPageDateTimeSlots +
                          (nextCounter & 1U) * kSharedPageDateTimeSlotSize;
    if (!memory.WriteHost<uint64_t>(slot + 0x00U, CtrDateTimeMilliseconds()) ||
        !memory.WriteHost<uint64_t>(slot + 0x08U, mSystemTicks) ||
        !memory.WriteHost<uint64_t>(slot + 0x10U, kCtrArm11TicksPerSecond) ||
        !memory.WriteHost<uint64_t>(slot + 0x18U, 0U) ||
        !memory.WriteHost<uint32_t>(kSharedPageDateTimeCounter, nextCounter)) {
        return false;
    }
    // Hardware refreshes far less often; once per emulated second keeps the
    // extrapolated date within a second of the host clock even when the
    // virtual clock drifts (frame pacing, suspend) without host calls on
    // every GetSystemTick.
    mNextDateTimeUpdateTick =
        mSystemTicks > std::numeric_limits<uint64_t>::max() -
                           kCtrArm11TicksPerSecond
            ? std::numeric_limits<uint64_t>::max()
            : mSystemTicks + kCtrArm11TicksPerSecond;
    mDateTimePublished = true;
    return true;
}

} // namespace Sm3dlNativeGame
