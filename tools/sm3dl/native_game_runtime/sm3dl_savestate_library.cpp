#include "sm3dl_savestate_library.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "ship/config/ConfigPersistence.h"

#include <algorithm>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#endif

#include <nlohmann/json.hpp>

namespace Sm3dlNativeGame {
namespace {

constexpr const char* kSettingsSuffix = "+settings";

std::string PathToUtf8(const std::filesystem::path& path) {
  const auto text = path.u8string();
  return {text.begin(), text.end()};
}

std::filesystem::path PathFromUtf8(const std::string& text) {
  return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

std::string TimestampName(std::chrono::system_clock::time_point now) {
  const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
  std::tm local{};
#if defined(_WIN32)
  localtime_s(&local, &seconds);
#else
  localtime_r(&seconds, &local);
#endif
  std::ostringstream name;
  name << "state-" << std::put_time(&local, "%Y-%m-%d_%H-%M-%S");
  return name.str();
}

} // namespace

std::filesystem::path DefaultSavestateDirectory(
    bool besideExecutable, const std::filesystem::path& executableDirectory,
    const std::filesystem::path& saveDataDirectory) {
  if (besideExecutable || saveDataDirectory.empty())
    return executableDirectory / "savestates";
  // ".../data/savedata" -> ".../data/savestates"
  auto saveData = saveDataDirectory.lexically_normal();
  if (!saveData.has_filename()) saveData = saveData.parent_path();
  return saveData.parent_path() / "savestates";
}

SavestateLibrary::SavestateLibrary(std::filesystem::path preferencesPath,
                                   std::filesystem::path defaultDirectory,
                                   std::filesystem::path fixedSlot)
    : mPreferencesPath(std::move(preferencesPath)),
      mDefaultDirectory(std::move(defaultDirectory)),
      mFixedSlot(std::move(fixedSlot)) {
  std::scoped_lock lock(mMutex);
  LoadPreferencesLocked();
}

void SavestateLibrary::LoadPreferencesLocked() {
  if (mPreferencesPath.empty()) return;
  std::ifstream input(mPreferencesPath, std::ios::binary);
  if (!input) return;  // First run: defaults.
  const auto document = nlohmann::json::parse(input, nullptr, false);
  if (!document.is_object()) {
    mPreferencesError = "the save-state preferences are unreadable; using defaults";
    return;
  }
  mChosenDirectory = PathFromUtf8(document.value("Directory", std::string{}));
  mLastState = PathFromUtf8(document.value("LastState", std::string{}));
}

void SavestateLibrary::SavePreferencesLocked() {
  if (mPreferencesPath.empty()) return;
  const nlohmann::json document{
      {"Directory", PathToUtf8(mChosenDirectory)},
      {"LastState", PathToUtf8(mLastState)},
  };
  std::error_code error;
  std::filesystem::create_directories(mPreferencesPath.parent_path(), error);
  const auto saved = Ship::WriteConfigFileAtomically(mPreferencesPath, document.dump(4) + "\n");
  mPreferencesError = saved.Success ? std::string{}
                               : "could not write " + PathToUtf8(mPreferencesPath) + ": " + saved.Error;
}

std::filesystem::path SavestateLibrary::DirectoryLocked() const {
  if (!mFixedSlot.empty()) return mFixedSlot.parent_path();
  return mChosenDirectory.empty() ? mDefaultDirectory : mChosenDirectory;
}

std::filesystem::path SavestateLibrary::Directory() const {
  std::scoped_lock lock(mMutex);
  return DirectoryLocked();
}

bool SavestateLibrary::UsingDefaultDirectory() const {
  std::scoped_lock lock(mMutex);
  return mFixedSlot.empty() && mChosenDirectory.empty();
}

bool SavestateLibrary::SetDirectory(const std::filesystem::path& directory,
                                    std::string* error) {
  std::scoped_lock lock(mMutex);
  if (!mFixedSlot.empty()) {
    if (error) *error = "the save-state file is fixed by --quick-state";
    return false;
  }
  std::error_code status;
  if (!directory.empty() && std::filesystem::exists(directory, status) &&
      !std::filesystem::is_directory(directory, status)) {
    if (error) *error = PathToUtf8(directory) + " is not a folder";
    return false;
  }
  mChosenDirectory = directory == mDefaultDirectory ? std::filesystem::path{}
                                                    : directory;
  SavePreferencesLocked();
  if (error) error->clear();
  return true;
}

std::filesystem::path SavestateLibrary::NewStatePath(
    bool withSettings, std::chrono::system_clock::time_point now) const {
  std::scoped_lock lock(mMutex);
  if (!mFixedSlot.empty()) return mFixedSlot;
  const auto directory = DirectoryLocked();
  const std::string base =
      TimestampName(now) + (withSettings ? kSettingsSuffix : "");
  auto candidate = directory / (base + kSavestateExtension);
  std::error_code error;
  for (int index = 2; std::filesystem::exists(candidate, error); ++index) {
    candidate = directory / (base + "-" + std::to_string(index) + kSavestateExtension);
  }
  return candidate;
}

bool SavestateLibrary::NameCarriesSettings(const std::filesystem::path& path) {
  return PathToUtf8(path.stem()).find(kSettingsSuffix) != std::string::npos;
}

std::optional<std::filesystem::path> SavestateLibrary::LastState() const {
  std::scoped_lock lock(mMutex);
  if (!mFixedSlot.empty()) return mFixedSlot;
  if (mLastState.empty()) return std::nullopt;
  return mLastState;
}

void SavestateLibrary::SetLastState(const std::filesystem::path& path) {
  std::scoped_lock lock(mMutex);
  if (!mFixedSlot.empty() || path == mLastState) return;
  mLastState = path;
  SavePreferencesLocked();
}

std::vector<SavestateEntry> SavestateLibrary::List(std::string* error) const {
  const auto directory = Directory();
  std::vector<SavestateEntry> entries;
  std::error_code status;
  if (!std::filesystem::exists(directory, status)) {
    if (error) error->clear();
    return entries;
  }
  for (std::filesystem::directory_iterator it(directory, status), end;
       !status && it != end; it.increment(status)) {
    std::error_code entryStatus;
    if (!it->is_regular_file(entryStatus) ||
        it->path().extension() != kSavestateExtension) {
      continue;
    }
    SavestateEntry entry;
    entry.Path = it->path();
    entry.Bytes = it->file_size(entryStatus);
    entry.Modified = it->last_write_time(entryStatus);
    entry.WithSettings = NameCarriesSettings(entry.Path);
    entries.push_back(std::move(entry));
  }
  if (error) *error = status ? status.message() : std::string{};
  std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
    return a.Modified != b.Modified ? a.Modified > b.Modified : a.Path > b.Path;
  });
  return entries;
}

std::filesystem::path SavestateLibrary::AutoSavePathForRingIndex(
    int ringIndex) const {
  const int clamped =
      std::clamp(ringIndex, 0, kAutoSavestateRingSlotCount - 1);
  return Directory() / kAutoSavestateRingFiles[static_cast<size_t>(clamped)];
}

std::filesystem::path SavestateLibrary::NextAutoSavePath(int* outRingIndex) {
  std::scoped_lock lock(mMutex);
  const auto directory = DirectoryLocked();
  std::array<std::filesystem::path, kAutoSavestateRingSlotCount> paths{};
  std::array<bool, kAutoSavestateRingSlotCount> exists{};
  std::array<std::filesystem::file_time_type, kAutoSavestateRingSlotCount>
      mtimes{};
  for (int i = 0; i < kAutoSavestateRingSlotCount; ++i) {
    paths[static_cast<size_t>(i)] =
        directory / kAutoSavestateRingFiles[static_cast<size_t>(i)];
    std::error_code ec;
    exists[static_cast<size_t>(i)] =
        std::filesystem::is_regular_file(paths[static_cast<size_t>(i)], ec) &&
        !ec;
    if (exists[static_cast<size_t>(i)]) {
      std::error_code timeEc;
      mtimes[static_cast<size_t>(i)] =
          std::filesystem::last_write_time(paths[static_cast<size_t>(i)], timeEc);
    }
  }
  int chosen = -1;
  // 1. Prefer the first unoccupied slot (scanning from next ring slot after the
  // last written index so rapid saves never pick an in-use slot).
  const int startIdx =
      (mLastAutoRingIndex >= 0)
          ? ((mLastAutoRingIndex + 1) % kAutoSavestateRingSlotCount)
          : 0;
  for (int step = 0; step < kAutoSavestateRingSlotCount; ++step) {
    const int idx = (startIdx + step) % kAutoSavestateRingSlotCount;
    if (!exists[static_cast<size_t>(idx)]) {
      chosen = idx;
      break;
    }
  }
  // 2. When all slots are occupied, replace the oldest slot (using write
  // sequence and round-robin order to break identical-second mtime ties).
  if (chosen < 0) {
    chosen = startIdx;
    for (int step = 1; step < kAutoSavestateRingSlotCount; ++step) {
      const int idx = (startIdx + step) % kAutoSavestateRingSlotCount;
      const auto a = static_cast<size_t>(idx);
      const auto b = static_cast<size_t>(chosen);
      const bool older =
          (mAutoRingWriteSequence[a] != 0U || mAutoRingWriteSequence[b] != 0U)
              ? (mAutoRingWriteSequence[a] != mAutoRingWriteSequence[b]
                     ? mAutoRingWriteSequence[a] < mAutoRingWriteSequence[b]
                     : mtimes[a] < mtimes[b])
              : (mtimes[a] < mtimes[b]);
      if (older) {
        chosen = idx;
      }
    }
  }
  mLastAutoRingIndex = chosen;
  if (outRingIndex != nullptr) {
    *outRingIndex = chosen;
  }
  return paths[static_cast<size_t>(chosen)];
}

void SavestateLibrary::NoteAutoSaveWritten(int ringIndex) {
  if (ringIndex < 0 || ringIndex >= kAutoSavestateRingSlotCount) {
    return;
  }
  std::scoped_lock lock(mMutex);
  mLastAutoRingIndex = ringIndex;
  mAutoRingWriteSequence[static_cast<size_t>(ringIndex)] =
      ++mAutoWriteSequenceCounter;
}

std::vector<AutoSavestateRingEntry> SavestateLibrary::ListAutoSavesNewestFirst()
    const {
  std::filesystem::path directory;
  std::array<uint64_t, kAutoSavestateRingSlotCount> seqCopy{};
  {
    std::scoped_lock lock(mMutex);
    directory = DirectoryLocked();
    seqCopy = mAutoRingWriteSequence;
  }
  std::vector<AutoSavestateRingEntry> entries;
  entries.reserve(static_cast<size_t>(kAutoSavestateRingSlotCount));
  for (int i = 0; i < kAutoSavestateRingSlotCount; ++i) {
    AutoSavestateRingEntry entry;
    entry.RingIndex = i;
    entry.Path = directory / kAutoSavestateRingFiles[static_cast<size_t>(i)];
    entry.WriteSequence = seqCopy[static_cast<size_t>(i)];
    std::error_code ec;
    entry.Occupied =
        std::filesystem::is_regular_file(entry.Path, ec) && !ec;
    if (entry.Occupied) {
      std::error_code sizeEc;
      entry.Bytes = std::filesystem::file_size(entry.Path, sizeEc);
      if (sizeEc) entry.Bytes = 0U;
      std::error_code timeEc;
      entry.Modified = std::filesystem::last_write_time(entry.Path, timeEc);
    }
    entries.push_back(std::move(entry));
  }
  std::sort(entries.begin(), entries.end(),
            [](const AutoSavestateRingEntry& a,
               const AutoSavestateRingEntry& b) {
              if (a.Occupied != b.Occupied) {
                return a.Occupied > b.Occupied;
              }
              if (!a.Occupied) {
                return a.RingIndex < b.RingIndex;
              }
              if (a.WriteSequence != b.WriteSequence) {
                return a.WriteSequence > b.WriteSequence;
              }
              if (a.Modified != b.Modified) {
                return a.Modified > b.Modified;
              }
              return a.RingIndex < b.RingIndex;
            });
  return entries;
}

bool SavestateLibrary::CopySavestateFileAtomically(
    const std::filesystem::path& source,
    const std::filesystem::path& destination,
    std::string* error) {
  if (source.empty() || destination.empty()) {
    if (error != nullptr) *error = "savestate copy path is empty";
    return false;
  }
  std::error_code ec;
  if (!std::filesystem::is_regular_file(source, ec) || ec) {
    if (error != nullptr) *error = "source savestate file not found";
    return false;
  }
  if (source.lexically_normal() == destination.lexically_normal()) {
    if (error != nullptr) error->clear();
    return true;
  }
  if (!destination.parent_path().empty()) {
    std::filesystem::create_directories(destination.parent_path(), ec);
    if (ec) {
      if (error != nullptr) {
        *error = "could not create savestate folder: " + ec.message();
      }
      return false;
    }
  }
  auto tmpPath = destination;
  tmpPath += ".copy-tmp";
  std::filesystem::remove(tmpPath, ec);
  ec.clear();
  std::filesystem::copy_file(
      source, tmpPath, std::filesystem::copy_options::overwrite_existing, ec);
  if (ec) {
    std::error_code rmEc;
    std::filesystem::remove(tmpPath, rmEc);
    if (error != nullptr) {
      *error = "could not copy savestate file: " + ec.message();
    }
    return false;
  }
#ifdef _WIN32
  if (!MoveFileExW(tmpPath.c_str(), destination.c_str(),
                   MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    std::error_code rmEc;
    std::filesystem::remove(tmpPath, rmEc);
    if (error != nullptr) {
      *error = "could not atomically install copied savestate file (Win32 " +
               std::to_string(GetLastError()) + ")";
    }
    return false;
  }
#else
  if (!ReplaceCtrSaveFile(tmpPath, destination)) {
    std::error_code rmEc;
    std::filesystem::remove(tmpPath, rmEc);
    if (error != nullptr) {
      *error = "could not atomically install copied savestate file";
    }
    return false;
  }
#endif
  if (error != nullptr) error->clear();
  return true;
}

void SavestateLibrary::Request(SavestateRequest request) {
  std::scoped_lock lock(mMutex);
  mPendingRequest = std::move(request);
}

std::optional<SavestateRequest> SavestateLibrary::TakeRequest() {
  std::scoped_lock lock(mMutex);
  auto request = std::move(mPendingRequest);
  mPendingRequest.reset();
  return request;
}

void SavestateLibrary::Report(bool success, std::string message) {
  std::scoped_lock lock(mMutex);
  mLastOutcome = SavestateOutcome{success, std::move(message),
                                  std::chrono::steady_clock::now()};
}

std::optional<SavestateOutcome> SavestateLibrary::LastOutcome() const {
  std::scoped_lock lock(mMutex);
  return mLastOutcome;
}

std::string SavestateLibrary::PreferencesError() const {
  std::scoped_lock lock(mMutex);
  return mPreferencesError;
}

} // namespace Sm3dlNativeGame
