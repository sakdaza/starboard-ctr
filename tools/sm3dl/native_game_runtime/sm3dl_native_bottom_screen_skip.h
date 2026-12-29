#pragma once

// config/skip_bottom_screen (UI profile TopScreen only): the 3DS's lower
// screen (a 240x320 PICA framebuffer) is never shown on the Switch in that
// profile (ShouldPresentNativeBottomFrontend is false; the TopScreen HUD and
// menus are drawn from guest UI primitives, not from that target), yet its
// draws cost ~2.7 ms of GPU and ~0.5 ms of render thread per step frame
// (tour2, glperf pica_bottom). This policy picks, per visual sample, the
// draws, fills and display transfers that only produce the lower screen.
//
// Conservative, all or nothing per sample: nothing is skipped when anything
// else in the sample may consume the lower target, i.e. when
// - a draw outside it samples a texture overlapping its color or depth;
// - a draw outside it renders into memory overlapping it;
// - a transfer out of it lands on memory a drawn target or texture uses, or
//   on the top screen's transfer.
// The sample's top transfer counts as one of its transfers even when it is
// not among them (the scheduler submits it apart): reading the lower target
// keeps everything.
//
// Across samples, BottomSkipTracker remembers which lower targets hold no
// GPU image because their draws were skipped. A later transfer out of one
// (the GL backend threw "PICA display transfer source is missing" ~5 s
// after boot, console tour3) is left out instead of submitted, and the
// target is never skipped again; a texture sampled frames later is still
// not seen: that is the risk the config key exists for.
//
// Pure (no GL, no plan types): the scheduler adapts its sample to these
// records (sm3dl_native_pica_presentation_scheduler.cpp); host tests in
// sm3dl_native_bottom_screen_skip_tests.cpp.

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace Sm3dlNativeGame {

struct BottomSkipRange {
  uint32_t Begin = 0U;
  uint32_t End = 0U; // exclusive; Begin == End is empty

  [[nodiscard]] bool Empty() const noexcept { return End <= Begin; }
  [[nodiscard]] bool Overlaps(const BottomSkipRange &other) const noexcept {
    return !Empty() && !other.Empty() && Begin < other.End &&
           other.Begin < End;
  }
  [[nodiscard]] bool Contains(const BottomSkipRange &other) const noexcept {
    return !Empty() && !other.Empty() && Begin <= other.Begin &&
           other.End <= End;
  }
};

struct BottomSkipDraw {
  uint16_t FramebufferWidth = 0U;
  uint16_t FramebufferHeight = 0U;
  BottomSkipRange Color;
  BottomSkipRange Depth;
  std::array<BottomSkipRange, 3> Textures{};
  uint64_t SubmissionId = 0U;
};

struct BottomSkipFill {
  BottomSkipRange Range;
  uint64_t BeforeDrawSubmissionId = 0U;
  uint64_t OrderCompletionId = 0U;
};

struct BottomSkipTransfer {
  BottomSkipRange Input;
  BottomSkipRange Output;
  bool Top = false; // the sample's top-screen transfer
  uint64_t AfterDrawSubmissionId = 0U;
  uint64_t CompletionId = 0U;
};

// Why a sample with lower-screen draws kept them (perf.txt bottom_skip:).
enum class BottomSkipReason : uint8_t {
  Skipped,      // lower screen left out
  NoBottom,     // no lower-screen draw in the sample
  Unsafe,       // a target read earlier without its image (tracker)
  ColorShared,  // another draw writes into the lower color target
  DepthShared,  // another draw writes colour into the lower depth
  TextureRead,  // another draw samples the lower color or depth
  TransferInto, // a transfer only runs into the lower target
  TransferTop,  // the top-screen transfer reads it
  TransferUsed, // a transfer out of it lands where something reads
  KeptEmpty,    // only lower-screen draws: skipping would leave nothing
  KeptMenu,     // shortly after such a sample (menu/save/pause): drawn
  Count,
};

[[nodiscard]] inline const char *BottomSkipReasonName(
    BottomSkipReason reason) noexcept {
  switch (reason) {
  case BottomSkipReason::Skipped: return "skipped";
  case BottomSkipReason::NoBottom: return "no_bottom";
  case BottomSkipReason::Unsafe: return "unsafe";
  case BottomSkipReason::ColorShared: return "color_shared";
  case BottomSkipReason::DepthShared: return "depth_shared";
  case BottomSkipReason::TextureRead: return "texture_read";
  case BottomSkipReason::TransferInto: return "transfer_into";
  case BottomSkipReason::TransferTop: return "transfer_top";
  case BottomSkipReason::TransferUsed: return "transfer_used";
  case BottomSkipReason::KeptEmpty: return "kept_empty";
  case BottomSkipReason::KeptMenu: return "kept_menu";
  case BottomSkipReason::Count: break;
  }
  return "?";
}

struct BottomSkipPlan {
  bool Active = false; // something is skipped
  // True when lower draws were skipped as a strict trailing pass on a shared
  // color/depth target written earlier by the upper screen.
  bool SharedTargetTrailing = false;
  BottomSkipReason Reason = BottomSkipReason::NoBottom;
  std::vector<uint8_t> SkipDraw;
  std::vector<uint8_t> SkipFill;
  std::vector<uint8_t> SkipTransfer;
  size_t SkippedDraws = 0U;
};

// PICA framebuffer of the lower screen (kNativeBottomScreen physical size,
// as gl_frame_profiler.cpp classifies pica_bottom).
[[nodiscard]] inline bool IsBottomScreenFramebuffer(uint16_t width,
                                                    uint16_t height) noexcept {
  return width == 240U && height == 320U;
}

[[nodiscard]] inline uint32_t BottomSkipEnd(uint32_t address,
                                            uint64_t bytes) noexcept {
  const uint64_t end = static_cast<uint64_t>(address) + bytes;
  return end > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(end);
}

// Fills `plan` (its vectors keep their capacity across calls).
// Handles both disjoint lower targets and strict trailing lower passes on a
// shared color/depth target (when every lower draw occurs strictly after all
// non-bottom draws and every kept transfer reading the shared target runs
// strictly before the trailing lower pass starts).
inline void PlanBottomScreenSkip(const std::vector<BottomSkipDraw> &draws,
                                 const std::vector<BottomSkipFill> &fills,
                                 const std::vector<BottomSkipTransfer> &transfers,
                                 std::vector<BottomSkipRange> &bottomScratch,
                                 BottomSkipPlan &plan) {
  plan.Active = false;
  plan.SharedTargetTrailing = false;
  plan.Reason = BottomSkipReason::NoBottom;
  plan.SkippedDraws = 0U;
  plan.SkipDraw.assign(draws.size(), 0U);
  plan.SkipFill.assign(fills.size(), 0U);
  plan.SkipTransfer.assign(transfers.size(), 0U);
  const auto isBottom = [](const BottomSkipDraw &draw) noexcept {
    return IsBottomScreenFramebuffer(draw.FramebufferWidth,
                                     draw.FramebufferHeight);
  };
  // Color ranges first, then depth ranges (colorCount splits them).
  bool anyBottom = false;
  bool anyOther = false;
  bottomScratch.clear();
  for (const auto &draw : draws) {
    if (isBottom(draw)) {
      anyBottom = true;
      if (!draw.Color.Empty())
        bottomScratch.push_back(draw.Color);
    } else {
      anyOther = true;
    }
  }
  const size_t colorCount = bottomScratch.size();
  for (const auto &draw : draws) {
    if (isBottom(draw) && !draw.Depth.Empty())
      bottomScratch.push_back(draw.Depth);
  }
  if (!anyBottom || bottomScratch.empty())
    return;
  if (!anyOther) {
    plan.Reason = BottomSkipReason::KeptEmpty;
    return;
  }
  const auto touchesBottom = [&](const BottomSkipRange &range) {
    for (const auto &bottom : bottomScratch) {
      if (bottom.Overlaps(range))
        return true;
    }
    return false;
  };
  const auto insideBottom = [&](const BottomSkipRange &range) {
    for (const auto &bottom : bottomScratch) {
      if (bottom.Contains(range))
        return true;
    }
    return false;
  };
  // Anything another draw reads or writes.
  const auto usedOutside = [&](const BottomSkipRange &range) {
    for (const auto &draw : draws) {
      if (isBottom(draw))
        continue;
      if (draw.Color.Overlaps(range) || draw.Depth.Overlaps(range))
        return true;
      for (const auto &texture : draw.Textures) {
        if (texture.Overlaps(range))
          return true;
      }
    }
    return false;
  };
  const auto writtenOutside = [&](const BottomSkipRange &range) {
    for (const auto &draw : draws) {
      if (isBottom(draw))
        continue;
      if (draw.Color.Overlaps(range) || draw.Depth.Overlaps(range))
        return true;
    }
    return false;
  };
  const auto refuse = [&](BottomSkipReason reason) {
    plan.Reason = reason;
    plan.SkipTransfer.assign(transfers.size(), 0U);
  };
  bool colorShared = false;
  bool depthShared = false;
  for (size_t index = 0U; index < bottomScratch.size(); ++index) {
    const auto &bottom = bottomScratch[index];
    const bool color = index < colorCount;
    for (const auto &draw : draws) {
      if (isBottom(draw))
        continue;
      for (const auto &texture : draw.Textures) {
        if (texture.Overlaps(bottom))
          return refuse(BottomSkipReason::TextureRead);
      }
      // A depth buffer shared by both screens (one PICA depth target for
      // the upper and the lower framebuffer) is fine: the lower screen's
      // depth values are only ever tested by lower-screen draws, and a
      // clear that also covers the upper use is kept (fills below).
      if (color && (draw.Color.Overlaps(bottom) || draw.Depth.Overlaps(bottom)))
        colorShared = true;
      if (!color && draw.Color.Overlaps(bottom))
        depthShared = true;
    }
  }
  bool sharedTrailing = false;
  size_t firstBottomDraw = draws.size();
  uint64_t firstBottomSubId = 0U;
  uint64_t lastBottomSubId = 0U;
  if (colorShared || depthShared) {
    const BottomSkipReason sharedReason =
        colorShared ? BottomSkipReason::ColorShared
                    : BottomSkipReason::DepthShared;
    for (size_t i = 0U; i < draws.size(); ++i) {
      if (isBottom(draws[i])) {
        firstBottomDraw = i;
        break;
      }
    }
    if (firstBottomDraw == 0U || firstBottomDraw >= draws.size())
      return refuse(sharedReason);
    // Strict trailing-pass invariant: at least one non-bottom draw precedes
    // firstBottomDraw, every draw from firstBottomDraw onward is a bottom
    // draw, and SubmissionIds are non-zero and strictly ordered across the
    // non-bottom -> bottom boundary.
    const uint64_t lastTopSubId = draws[firstBottomDraw - 1U].SubmissionId;
    firstBottomSubId = draws[firstBottomDraw].SubmissionId;
    if (lastTopSubId == 0U || firstBottomSubId <= lastTopSubId)
      return refuse(sharedReason);
    for (size_t i = 0U; i < firstBottomDraw; ++i) {
      if (draws[i].SubmissionId == 0U || draws[i].SubmissionId > lastTopSubId)
        return refuse(sharedReason);
    }
    lastBottomSubId = firstBottomSubId;
    for (size_t i = firstBottomDraw; i < draws.size(); ++i) {
      if (!isBottom(draws[i]) || draws[i].SubmissionId < firstBottomSubId)
        return refuse(sharedReason);
      if (draws[i].SubmissionId > lastBottomSubId)
        lastBottomSubId = draws[i].SubmissionId;
    }
    sharedTrailing = true;
  }
  for (size_t index = 0U; index < transfers.size(); ++index) {
    const auto &transfer = transfers[index];
    if (!touchesBottom(transfer.Input))
      continue;
    if (sharedTrailing && transfer.AfterDrawSubmissionId != 0U &&
        transfer.AfterDrawSubmissionId < firstBottomSubId) {
      // Transfer executes strictly before the trailing bottom pass begins.
      // Keep it as long as every overlapping bottom range is written by the
      // preceding non-bottom pass (never an unrelated disjoint lower target).
      bool touchesUnwrittenBottom = false;
      for (const auto &bottom : bottomScratch) {
        if (bottom.Overlaps(transfer.Input) && !writtenOutside(bottom)) {
          touchesUnwrittenBottom = true;
          break;
        }
      }
      if (touchesUnwrittenBottom)
        return refuse(transfer.Top ? BottomSkipReason::TransferTop
                                   : BottomSkipReason::TransferInto);
      continue;
    }
    // Out of the lower target: starts inside it (the extent is an upper
    // bound). One that only runs into it reads it from elsewhere.
    const BottomSkipRange start{transfer.Input.Begin,
                                BottomSkipEnd(transfer.Input.Begin, 1U)};
    if (!insideBottom(start))
      return refuse(BottomSkipReason::TransferInto);
    if (transfer.Top)
      return refuse(BottomSkipReason::TransferTop);
    if (touchesBottom(transfer.Output) || usedOutside(transfer.Output))
      return refuse(BottomSkipReason::TransferUsed);
    plan.SkipTransfer[index] = 1U;
  }
  for (size_t index = 0U; index < transfers.size(); ++index) {
    if (plan.SkipTransfer[index] == 0U)
      continue;
    const auto &skipped = transfers[index];
    for (size_t otherIdx = 0U; otherIdx < transfers.size(); ++otherIdx) {
      if (otherIdx == index || plan.SkipTransfer[otherIdx] != 0U)
        continue;
      if (transfers[otherIdx].Input.Overlaps(skipped.Output))
        return refuse(BottomSkipReason::TransferUsed);
    }
  }
  for (size_t index = 0U; index < draws.size(); ++index) {
    if (isBottom(draws[index])) {
      plan.SkipDraw[index] = 1U;
      ++plan.SkippedDraws;
    }
  }
  const auto fillRunsBeforeKeptTransfer = [&](const BottomSkipFill &fill) {
    for (size_t ti = 0U; ti < transfers.size(); ++ti) {
      if (plan.SkipTransfer[ti] != 0U)
        continue;
      const auto &t = transfers[ti];
      if (t.AfterDrawSubmissionId == 0U)
        return true;
      if (fill.BeforeDrawSubmissionId <= t.AfterDrawSubmissionId)
        return true;
      if (fill.BeforeDrawSubmissionId == t.AfterDrawSubmissionId + 1U &&
          fill.OrderCompletionId != 0U && t.CompletionId != 0U &&
          fill.OrderCompletionId <= t.CompletionId)
        return true;
    }
    return false;
  };
  const auto insideBottomOrSharedTarget = [&](const BottomSkipRange &range) {
    if (insideBottom(range))
      return true;
    for (const auto &bottom : bottomScratch) {
      if (range.Begin != bottom.Begin || !bottom.Overlaps(range))
        continue;
      for (size_t i = 0U; i < firstBottomDraw; ++i) {
        if ((draws[i].Color.Overlaps(bottom) && draws[i].Color.Contains(range)) ||
            (draws[i].Depth.Overlaps(bottom) && draws[i].Depth.Contains(range)))
          return true;
      }
    }
    return false;
  };
  // Only fills nothing else touches, or trailing clears strictly after all
  // non-bottom draws and kept transfers that only clear the skipped lower pass.
  for (size_t index = 0U; index < fills.size(); ++index) {
    const auto &fill = fills[index];
    if (insideBottom(fill.Range) && !usedOutside(fill.Range)) {
      plan.SkipFill[index] = 1U;
    } else if (sharedTrailing &&
               fill.BeforeDrawSubmissionId >= firstBottomSubId &&
               fill.BeforeDrawSubmissionId <= lastBottomSubId &&
               insideBottomOrSharedTarget(fill.Range) &&
               !fillRunsBeforeKeptTransfer(fill)) {
      plan.SkipFill[index] = 1U;
    }
  }
  plan.Active = true;
  plan.SharedTargetTrailing = sharedTrailing;
  plan.Reason = BottomSkipReason::Skipped;
}

inline void PlanBottomScreenSkip(const std::vector<BottomSkipDraw> &draws,
                                 const std::vector<BottomSkipRange> &fills,
                                 const std::vector<BottomSkipTransfer> &transfers,
                                 std::vector<BottomSkipRange> &bottomScratch,
                                 BottomSkipPlan &plan) {
  std::vector<BottomSkipFill> orderedFills;
  orderedFills.reserve(fills.size());
  for (const auto &range : fills)
    orderedFills.push_back({range, 0U, 0U});
  PlanBottomScreenSkip(draws, orderedFills, transfers, bottomScratch, plan);
}

// Menus (save, pause, file select, items/map) come from the lower screen:
// their samples hold only lower-screen draws. Skipping those would leave the
// composition empty ("native PICA composition sequence has no draws", console
// PGO5), so such a sample is never skipped, and neither are the next
// kHoldSamples presentation samples (hysteresis: a menu fade or a frame with
// a few top draws still needs the lower screen). FPS is locked there anyway.
class BottomSkipMenuGate final {
public:
  static constexpr uint32_t kHoldSamples = 60U;

  // One call per presentation sample. `onlyBottom`: every draw of the sample
  // is a lower-screen one (and there is at least one).
  [[nodiscard]] BottomSkipReason Observe(bool onlyBottom) noexcept {
    if (onlyBottom) {
      mHold = kHoldSamples;
      return BottomSkipReason::KeptEmpty;
    }
    if (mHold != 0U) {
      --mHold;
      return BottomSkipReason::KeptMenu;
    }
    return BottomSkipReason::Skipped;
  }
  void Reset() noexcept { mHold = 0U; }

private:
  uint32_t mHold = 0U;
};

// Lower targets whose latest content was skipped, per render-target
// namespace (render thread only; a handful of entries).
class BottomSkipTracker final {
public:
  enum class TransferAction : uint8_t {
    Submit,
    // Its source was never drawn: leave the transfer (and, for the top
    // one, the presentation) out.
    Skip,
  };

  // Skipping a target someone once read without its image: never again.
  [[nodiscard]] bool Unsafe(uint64_t targetNamespace,
                            uint32_t colorAddress) const noexcept {
    return Has(mUnsafe, {targetNamespace, colorAddress});
  }
  void Skipped(uint64_t targetNamespace, uint32_t colorAddress) {
    const Key key{targetNamespace, colorAddress};
    if (!Has(mSkipped, key))
      mSkipped.push_back(key);
  }
  void Drawn(uint64_t targetNamespace, uint32_t colorAddress) {
    Erase(mSkipped, {targetNamespace, colorAddress});
  }
  // `outputRead`: the transfer's output feeds something visible (the top
  // screen, or memory a draw of the sample samples or renders into). A
  // transfer whose output nobody reads (the lower screen's own copy to its
  // LCD framebuffer, never presented in the TopScreen profile) is left out
  // without marking the target unsafe, so it keeps being skipped.
  [[nodiscard]] TransferAction ForTransfer(uint64_t targetNamespace,
                                           uint32_t inputAddress,
                                           bool outputRead = true) {
    const Key key{targetNamespace, inputAddress};
    if (!Has(mSkipped, key))
      return TransferAction::Submit;
    if (outputRead && !Has(mUnsafe, key))
      mUnsafe.push_back(key);
    ++mSkippedTransfers;
    return TransferAction::Skip;
  }
  [[nodiscard]] bool HasSkipped() const noexcept { return !mSkipped.empty(); }
  [[nodiscard]] uint64_t SkippedTransfers() const noexcept {
    return mSkippedTransfers;
  }
  void Reset() {
    mSkipped.clear();
    mUnsafe.clear();
    mSkippedTransfers = 0U;
  }

private:
  using Key = std::pair<uint64_t, uint32_t>;
  static bool Has(const std::vector<Key> &keys, const Key &key) noexcept {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
  }
  static void Erase(std::vector<Key> &keys, const Key &key) {
    keys.erase(std::remove(keys.begin(), keys.end(), key), keys.end());
  }
  std::vector<Key> mSkipped;
  std::vector<Key> mUnsafe;
  uint64_t mSkippedTransfers = 0U;
};

} // namespace Sm3dlNativeGame
