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

int ParseAutoSaveRingIndex(std::string_view fileName,
                           std::string_view expectedExtension) noexcept {
  constexpr std::string_view kPrefix = "auto";
  if (!fileName.starts_with(kPrefix) || !fileName.ends_with(expectedExtension)) {
    return -1;
  }
  const std::string_view digits = fileName.substr(
      kPrefix.size(), fileName.size() - kPrefix.size() - expectedExtension.size());
  if (digits.empty() || digits.size() > 2U) {
    return -1;
  }
  int number = 0;
  for (const char ch : digits) {
    if (ch < '0' || ch > '9') {
      return -1;
    }
    number = number * 10 + (ch - '0');
  }
  if (number < 1 || number > kAutoSavestateMaxRingSlotCount) {
    return -1;
  }
  return number - 1;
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

SavestateLibraryPaths ResolveSavestateLibraryPaths(
    const std::filesystem::path& configurationPath,
    bool besideExecutable,
    const std::filesystem::path& executableDirectory,
    const std::filesystem::path& saveDataDirectory,
    bool codePatchActive) {
  const std::filesystem::path baseDir = DefaultSavestateDirectory(
      besideExecutable, executableDirectory, saveDataDirectory);
  const std::filesystem::path configDir = configurationPath.parent_path();
  const auto prefsPath = [&](const char* filename) -> std::filesystem::path {
    return configurationPath.empty() ? std::filesystem::path{} : (configDir / filename);
  };
  if (codePatchActive) {
    return {
        prefsPath("savestates_code_patch.json"),
        baseDir / "code_patch",
    };
  }
  return {
      prefsPath("savestates.json"),
      baseDir,
  };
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
  mAutoRingCacheValid = false;
  mAutoRingCacheDirectory.clear();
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
  return Directory() / AutoSaveFileNameForRingIndex(ringIndex);
}

void SavestateLibrary::EnsureAutoRingCacheLocked(
    const std::filesystem::path& directory) {
  if (mAutoRingCacheValid && mAutoRingCacheDirectory == directory) {
    return;
  }
  mAutoRingOccupied.fill(false);
  mAutoRingMtimes.fill(std::filesystem::file_time_type{});
  std::error_code dirEc;
  if (!directory.empty() && std::filesystem::is_directory(directory, dirEc) &&
      !dirEc) {
    for (std::filesystem::directory_iterator it(directory, dirEc), end;
         !dirEc && it != end; it.increment(dirEc)) {
      std::error_code entryEc;
      if (!it->is_regular_file(entryEc) || entryEc) {
        continue;
      }
      const std::string name = PathToUtf8(it->path().filename());
      const int idx = ParseAutoSaveRingIndex(name, kSavestateExtension);
      if (idx < 0 || idx >= kAutoSavestateMaxRingSlotCount) {
        continue;
      }
      mAutoRingOccupied[static_cast<size_t>(idx)] = true;
      std::error_code timeEc;
      mAutoRingMtimes[static_cast<size_t>(idx)] = it->last_write_time(timeEc);
    }
  }
  mAutoRingCacheDirectory = directory;
  mAutoRingCacheValid = true;
  ++mAutoRingDiskScanCount;
}

void SavestateLibrary::WarmAutoSaveRingCache() {
  std::scoped_lock lock(mMutex);
  EnsureAutoRingCacheLocked(DirectoryLocked());
}

uint64_t SavestateLibrary::AutoSaveRingDiskScanCount() const noexcept {
  std::scoped_lock lock(mMutex);
  return mAutoRingDiskScanCount;
}

std::filesystem::path SavestateLibrary::NextAutoSavePath(int maxKeep,
                                                         int* outRingIndex) {
  std::scoped_lock lock(mMutex);
  const int keep = std::clamp(maxKeep, kAutoSavestateMinRingSlotCount,
                              kAutoSavestateMaxRingSlotCount);
  const auto directory = DirectoryLocked();
  EnsureAutoRingCacheLocked(directory);
  int chosen = -1;
  // 1. Prefer the first unoccupied slot (scanning from next ring slot after the
  // last written index so rapid saves never pick an in-use slot).
  const int startIdx =
      (mLastAutoRingIndex >= 0 && mLastAutoRingIndex < keep)
          ? ((mLastAutoRingIndex + 1) % keep)
          : 0;
  for (int step = 0; step < keep; ++step) {
    const int idx = (startIdx + step) % keep;
    if (!mAutoRingOccupied[static_cast<size_t>(idx)]) {
      chosen = idx;
      break;
    }
  }
  // 2. When all slots are occupied, replace the oldest slot (using write
  // sequence and round-robin order to break identical-second mtime ties).
  if (chosen < 0) {
    chosen = startIdx;
    for (int step = 1; step < keep; ++step) {
      const int idx = (startIdx + step) % keep;
      const auto a = static_cast<size_t>(idx);
      const auto b = static_cast<size_t>(chosen);
      const bool older =
          (mAutoRingWriteSequence[a] != 0U || mAutoRingWriteSequence[b] != 0U)
              ? (mAutoRingWriteSequence[a] != mAutoRingWriteSequence[b]
                     ? mAutoRingWriteSequence[a] < mAutoRingWriteSequence[b]
                     : mAutoRingMtimes[a] < mAutoRingMtimes[b])
              : (mAutoRingMtimes[a] < mAutoRingMtimes[b]);
      if (older) {
        chosen = idx;
      }
    }
  }
  mLastAutoRingIndex = chosen;
  if (outRingIndex != nullptr) {
    *outRingIndex = chosen;
  }
  return directory / AutoSaveFileNameForRingIndex(chosen);
}

void SavestateLibrary::NoteAutoSaveWritten(int ringIndex) {
  if (ringIndex < 0 || ringIndex >= kAutoSavestateMaxRingSlotCount) {
    return;
  }
  std::scoped_lock lock(mMutex);
  mLastAutoRingIndex = ringIndex;
  const auto slot = static_cast<size_t>(ringIndex);
  mAutoRingWriteSequence[slot] = ++mAutoWriteSequenceCounter;
  if (mAutoRingCacheValid && mAutoRingCacheDirectory == DirectoryLocked()) {
    mAutoRingOccupied[slot] = true;
    mAutoRingMtimes[slot] = std::filesystem::file_time_type::clock::now();
  }
}

std::vector<AutoSavestateRingEntry> SavestateLibrary::ListAutoSavesNewestFirst(
    int maxKeep) const {
  const int keep = std::clamp(maxKeep, kAutoSavestateMinRingSlotCount,
                              kAutoSavestateMaxRingSlotCount);
  std::filesystem::path directory;
  std::array<uint64_t, kAutoSavestateMaxRingSlotCount> seqCopy{};
  {
    std::scoped_lock lock(mMutex);
    directory = DirectoryLocked();
    seqCopy = mAutoRingWriteSequence;
  }
  std::vector<AutoSavestateRingEntry> entries;
  if (directory.empty()) {
    return entries;
  }
  // Single directory sweep (instead of 20 * 4 individual stat() calls): gather
  // all existing autoN.sm3dlsav files and paired autoN.thumb sidecars in one
  // readdir pass so listing snapshots on microSD stays fast even with 20 slots.
  std::array<bool, kAutoSavestateMaxRingSlotCount> hasState{};
  std::array<bool, kAutoSavestateMaxRingSlotCount> hasThumb{};
  std::array<uint64_t, kAutoSavestateMaxRingSlotCount> sizes{};
  std::array<std::filesystem::file_time_type, kAutoSavestateMaxRingSlotCount>
      mtimes{};
  std::error_code dirEc;
  if (!std::filesystem::is_directory(directory, dirEc) || dirEc) {
    return entries;
  }
  for (std::filesystem::directory_iterator it(directory, dirEc), end;
       !dirEc && it != end; it.increment(dirEc)) {
    std::error_code entryEc;
    if (!it->is_regular_file(entryEc) || entryEc) {
      continue;
    }
    const std::string name = PathToUtf8(it->path().filename());
    const int stateIdx = ParseAutoSaveRingIndex(name, kSavestateExtension);
    if (stateIdx >= 0 && stateIdx < kAutoSavestateMaxRingSlotCount) {
      const auto slot = static_cast<size_t>(stateIdx);
      hasState[slot] = true;
      std::error_code sizeEc;
      const auto sz = it->file_size(sizeEc);
      sizes[slot] = sizeEc ? 0U : static_cast<uint64_t>(sz);
      std::error_code timeEc;
      mtimes[slot] = it->last_write_time(timeEc);
      continue;
    }
    const int thumbIdx =
        ParseAutoSaveRingIndex(name, kSavestateThumbnailExtension);
    if (thumbIdx >= 0 && thumbIdx < kAutoSavestateMaxRingSlotCount) {
      hasThumb[static_cast<size_t>(thumbIdx)] = true;
    }
  }
  entries.reserve(static_cast<size_t>(kAutoSavestateMaxRingSlotCount));
  for (int i = 0; i < kAutoSavestateMaxRingSlotCount; ++i) {
    const auto slot = static_cast<size_t>(i);
    if (!hasState[slot]) {
      continue;
    }
    AutoSavestateRingEntry entry;
    entry.RingIndex = i;
    entry.Path = directory / AutoSaveFileNameForRingIndex(i);
    entry.ThumbnailPath = SavestateThumbnailPath(entry.Path);
    entry.Occupied = true;
    entry.HasThumbnail = hasThumb[slot];
    entry.Bytes = sizes[slot];
    entry.Modified = mtimes[slot];
    entry.WriteSequence = seqCopy[slot];
    entries.push_back(std::move(entry));
  }
  std::sort(entries.begin(), entries.end(),
            [](const AutoSavestateRingEntry& a,
               const AutoSavestateRingEntry& b) {
              if (a.WriteSequence != b.WriteSequence) {
                return a.WriteSequence > b.WriteSequence;
              }
              if (a.Modified != b.Modified) {
                return a.Modified > b.Modified;
              }
              return a.RingIndex < b.RingIndex;
            });
  if (entries.size() > static_cast<size_t>(keep)) {
    entries.resize(static_cast<size_t>(keep));
  }
  return entries;
}

size_t SavestateLibrary::PruneAutoSaves(int maxKeep) {
  const int keep = std::clamp(maxKeep, kAutoSavestateMinRingSlotCount,
                              kAutoSavestateMaxRingSlotCount);
  std::filesystem::path directory;
  std::array<uint64_t, kAutoSavestateMaxRingSlotCount> seqCopy{};
  {
    std::scoped_lock lock(mMutex);
    directory = DirectoryLocked();
    seqCopy = mAutoRingWriteSequence;
  }
  // Single directory pass (instead of 100+ individual stat() calls): find all
  // existing autoN.sm3dlsav and autoN.thumb files in one readdir sweep.
  std::array<bool, kAutoSavestateMaxRingSlotCount> hasState{};
  std::array<bool, kAutoSavestateMaxRingSlotCount> hasThumb{};
  std::array<std::filesystem::file_time_type, kAutoSavestateMaxRingSlotCount>
      mtimes{};
  size_t occupiedCount = 0U;
  std::error_code dirEc;
  if (!directory.empty() && std::filesystem::is_directory(directory, dirEc) &&
      !dirEc) {
    for (std::filesystem::directory_iterator it(directory, dirEc), end;
         !dirEc && it != end; it.increment(dirEc)) {
      std::error_code entryEc;
      if (!it->is_regular_file(entryEc) || entryEc) {
        continue;
      }
      const std::string name = PathToUtf8(it->path().filename());
      const int stateIdx = ParseAutoSaveRingIndex(name, kSavestateExtension);
      if (stateIdx >= 0 && stateIdx < kAutoSavestateMaxRingSlotCount) {
        if (!hasState[static_cast<size_t>(stateIdx)]) {
          hasState[static_cast<size_t>(stateIdx)] = true;
          ++occupiedCount;
        }
        std::error_code timeEc;
        mtimes[static_cast<size_t>(stateIdx)] = it->last_write_time(timeEc);
        continue;
      }
      const int thumbIdx =
          ParseAutoSaveRingIndex(name, kSavestateThumbnailExtension);
      if (thumbIdx >= 0 && thumbIdx < kAutoSavestateMaxRingSlotCount) {
        hasThumb[static_cast<size_t>(thumbIdx)] = true;
      }
    }
  }

  size_t pruned = 0U;
  if (occupiedCount > static_cast<size_t>(keep)) {
    std::vector<int> occupiedIndices;
    occupiedIndices.reserve(occupiedCount);
    for (int i = 0; i < kAutoSavestateMaxRingSlotCount; ++i) {
      if (hasState[static_cast<size_t>(i)]) {
        occupiedIndices.push_back(i);
      }
    }
    std::sort(occupiedIndices.begin(), occupiedIndices.end(),
              [&](int aIdx, int bIdx) {
                const auto a = static_cast<size_t>(aIdx);
                const auto b = static_cast<size_t>(bIdx);
                if (seqCopy[a] != seqCopy[b]) {
                  return seqCopy[a] > seqCopy[b];
                }
                if (mtimes[a] != mtimes[b]) {
                  return mtimes[a] > mtimes[b];
                }
                return aIdx < bIdx;
              });
    for (size_t i = static_cast<size_t>(keep); i < occupiedIndices.size(); ++i) {
      const int idx = occupiedIndices[i];
      const auto statePath = directory / AutoSaveFileNameForRingIndex(idx);
      const auto thumbPath = SavestateThumbnailPath(statePath);
      std::error_code ec;
      const bool removedState = std::filesystem::remove(statePath, ec) && !ec;
      if (hasThumb[static_cast<size_t>(idx)]) {
        std::error_code thumbEc;
        (void)std::filesystem::remove(thumbPath, thumbEc);
        hasThumb[static_cast<size_t>(idx)] = false;
      }
      if (removedState) {
        ++pruned;
        hasState[static_cast<size_t>(idx)] = false;
        std::scoped_lock lock(mMutex);
        mAutoRingWriteSequence[static_cast<size_t>(idx)] = 0U;
        if (mAutoRingCacheValid && mAutoRingCacheDirectory == directory) {
          mAutoRingOccupied[static_cast<size_t>(idx)] = false;
          mAutoRingMtimes[static_cast<size_t>(idx)] =
              std::filesystem::file_time_type{};
        }
      }
    }
  }

  // Clean up any orphaned autoN.thumb files whose paired autoN.sm3dlsav is gone.
  for (int i = 0; i < kAutoSavestateMaxRingSlotCount; ++i) {
    if (!hasState[static_cast<size_t>(i)] && hasThumb[static_cast<size_t>(i)]) {
      const auto thumbPath =
          SavestateThumbnailPath(directory / AutoSaveFileNameForRingIndex(i));
      std::error_code thumbEc;
      (void)std::filesystem::remove(thumbPath, thumbEc);
    }
  }
  return pruned;
}

bool SavestateLibrary::DeleteAutoSave(const std::filesystem::path& path,
                                      std::string* error) {
  if (path.empty()) {
    if (error != nullptr) *error = "auto-save path is empty";
    return false;
  }
  std::error_code ec;
  const bool removed = std::filesystem::remove(path, ec);
  std::error_code thumbEc;
  const auto thumbPath = SavestateThumbnailPath(path);
  if (!thumbPath.empty()) {
    (void)std::filesystem::remove(thumbPath, thumbEc);
  }
  if (!removed || ec) {
    if (error != nullptr) {
      *error = ec ? ec.message() : "auto-save file not found";
    }
    return false;
  }
  const auto norm = path.lexically_normal();
  {
    std::scoped_lock lock(mMutex);
    const auto dir = DirectoryLocked();
    for (int i = 0; i < kAutoSavestateMaxRingSlotCount; ++i) {
      if ((dir / AutoSaveFileNameForRingIndex(i)).lexically_normal() == norm) {
        mAutoRingWriteSequence[static_cast<size_t>(i)] = 0U;
        if (mAutoRingCacheValid && mAutoRingCacheDirectory == dir) {
          mAutoRingOccupied[static_cast<size_t>(i)] = false;
          mAutoRingMtimes[static_cast<size_t>(i)] =
              std::filesystem::file_time_type{};
        }
        break;
      }
    }
  }
  if (error != nullptr) error->clear();
  return true;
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
