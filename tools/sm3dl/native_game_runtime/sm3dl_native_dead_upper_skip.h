#pragma once

// Dead secondary upper-screen target pruning for stereoscopic titles that
// render two upper-screen eye targets (e.g. left and right eye) into distinct
// VRAM colour buffers before emitting either LCD transfer. When the host only
// presents the primary upper eye (sample.TopTransfer) and optionally the lower
// screen, draws, memory fills, raw copies, and chained copy-display transfers
// that exclusively feed an unpresented secondary upper LCD transfer have no
// visible effect.
//
// Conservative per-sample backward reachability:
// - Activates only when the sample contains an unpresented upper LCD transfer
//   sourcing a distinct upper-screen colour target (Input != TopTransfer.Input)
//   that does not overlap the primary upper target or any lower target.
// - Traces live producers backward from sample.TopTransfer, live lower LCD
//   transfers (when bottomNeeded), guest-materialized transfers, and any draw
//   targeting a non-candidate buffer.
// - Uses exact CopyReference CompletionIds for chained raw copies so a scratch
//   address reused sequentially by both eyes (e.g. a shared bloom mip buffer)
//   never falsely taints the dead eye's earlier chain as live.
// - Falls back conservatively (marks the target live) if any live draw samples
//   overlapping memory without CopyReferences, or writes into the candidate.
//
// Pure (no backend or plan types); host unit tests verify every case.

#include "sm3dl_native_bottom_screen_skip.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace Sm3dlNativeGame {

struct DeadUpperDraw {
  uint64_t SubmissionId = 0U;
  uint16_t FramebufferWidth = 0U;
  uint16_t FramebufferHeight = 0U;
  BottomSkipRange Color;
  BottomSkipRange Depth;
  std::array<BottomSkipRange, 3> Textures{};
  // CompletionIds referenced by raw-copy texture views on this draw.
  std::array<uint64_t, 8> CopyRefIds{};
  uint8_t CopyRefCount = 0U;
  // True when a texture unit samples an address without CopyReferences.
  uint8_t PlainTextureMask = 0U;
};

struct DeadUpperFill {
  uint64_t BeforeDrawSubmissionId = 0U;
  BottomSkipRange Range;
};

struct DeadUpperTransfer {
  uint64_t CompletionId = 0U;
  uint64_t AfterDrawSubmissionId = 0U;
  BottomSkipRange Input;
  BottomSkipRange Output;
  std::array<uint64_t, 8> InputCopyRefIds{};
  uint8_t InputCopyRefCount = 0U;
  bool IsTop = false;
  bool IsUpperLcd = false;
  bool IsLowerLcd = false;
  bool IsRawCopy = false;
  bool MaterializeGuest = false;
};

struct DeadUpperSkipPlan {
  bool Active = false;
  std::vector<uint8_t> SkipDraw;
  std::vector<uint8_t> SkipFill;
  std::vector<uint8_t> SkipTransfer;
  size_t SkippedDraws = 0U;
  size_t SkippedTransfers = 0U;
  size_t SkippedFills = 0U;
};

[[nodiscard]] inline bool IsUpperScreenFramebufferDims(
    uint16_t width, uint16_t height) noexcept {
  const bool validW = width == 240U || width == 256U ||
                      width == 480U || width == 512U;
  return validW && (height == 400U || height == 416U);
}

inline void PlanDeadUpperTargetSkip(
    const std::vector<DeadUpperDraw> &draws,
    const std::vector<DeadUpperFill> &fills,
    const std::vector<DeadUpperTransfer> &transfers,
    uint32_t topTransferInputAddr,
    bool bottomNeeded,
    DeadUpperSkipPlan &plan) {
  plan.Active = false;
  plan.SkippedDraws = 0U;
  plan.SkippedTransfers = 0U;
  plan.SkippedFills = 0U;
  plan.SkipDraw.assign(draws.size(), 0U);
  plan.SkipFill.assign(fills.size(), 0U);
  plan.SkipTransfer.assign(transfers.size(), 0U);

  if (draws.empty() || transfers.empty() || topTransferInputAddr == 0U) {
    return;
  }

  // Step 1: Collect candidate secondary upper-screen colour targets that have
  // at least one unpresented upper LCD transfer sourcing a distinct address.
  struct CandidateTarget {
    BottomSkipRange Color;
    BottomSkipRange Depth;
    bool Live = false;
  };
  std::array<CandidateTarget, 4> candidates{};
  size_t candidateCount = 0U;

  for (const auto &xfer : transfers) {
    if (!xfer.IsUpperLcd || xfer.IsTop || xfer.MaterializeGuest ||
        xfer.Input.Empty() || xfer.Input.Begin == topTransferInputAddr) {
      continue;
    }
    const uint32_t addr = xfer.Input.Begin;
    bool already = false;
    for (size_t i = 0U; i < candidateCount; ++i) {
      if (candidates[i].Color.Begin == addr) {
        already = true;
        break;
      }
    }
    if (already || candidateCount >= candidates.size()) {
      continue;
    }
    BottomSkipRange colorRange{};
    BottomSkipRange depthRange{};
    bool validUpperTarget = false;
    for (const auto &draw : draws) {
      if (draw.Color.Begin != addr) {
        continue;
      }
      if (!IsUpperScreenFramebufferDims(draw.FramebufferWidth,
                                        draw.FramebufferHeight)) {
        validUpperTarget = false;
        break;
      }
      validUpperTarget = true;
      if (colorRange.Empty() || draw.Color.End > colorRange.End) {
        colorRange = draw.Color;
      }
      if (!draw.Depth.Empty()) {
        if (depthRange.Empty()) {
          depthRange = draw.Depth;
        } else if (depthRange.Begin == draw.Depth.Begin &&
                   draw.Depth.End > depthRange.End) {
          depthRange.End = draw.Depth.End;
        }
      }
    }
    if (validUpperTarget && !colorRange.Empty()) {
      candidates[candidateCount++] = {colorRange, depthRange, false};
    }
  }

  if (candidateCount == 0U) {
    return;
  }

  const auto candidateIndexOfColor = [&](const BottomSkipRange &r) noexcept -> int {
    if (r.Empty()) return -1;
    for (size_t i = 0U; i < candidateCount; ++i) {
      if (candidates[i].Color.Begin == r.Begin &&
          candidates[i].Color.Overlaps(r)) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };

  // Any candidate whose colour range overlaps the primary upper transfer input
  // or a live lower transfer input is immediately marked live.
  for (size_t i = 0U; i < candidateCount; ++i) {
    if (candidates[i].Color.Begin <= topTransferInputAddr &&
        topTransferInputAddr < candidates[i].Color.End) {
      candidates[i].Live = true;
    }
  }

  // Step 2: Classify every draw as belonging to a candidate target (by colour
  // target address) or non-candidate (primary upper, lower, or offscreen RTT).
  // Non-candidate draws start live unless they are solely reached from a dead
  // candidate; for simplicity and strict soundness, every non-candidate draw
  // starts live.
  std::vector<uint8_t> drawLive(draws.size(), 0U);
  std::vector<int8_t> drawCand(draws.size(), -1);
  for (size_t di = 0U; di < draws.size(); ++di) {
    const auto &d = draws[di];
    const int ci = candidateIndexOfColor(d.Color);
    if (ci >= 0 &&
        IsUpperScreenFramebufferDims(d.FramebufferWidth, d.FramebufferHeight)) {
      drawCand[di] = static_cast<int8_t>(ci);
    } else {
      drawLive[di] = 1U;
      // If a non-candidate draw writes overlapping colour/depth into a
      // candidate colour target, keep that candidate live.
      for (size_t i = 0U; i < candidateCount; ++i) {
        if (candidates[i].Color.Overlaps(d.Color) ||
            candidates[i].Color.Overlaps(d.Depth)) {
          candidates[i].Live = true;
        }
      }
    }
  }

  // Step 3: Classify transfers. Root-live transfers are TopTransfer, live
  // lower LCD transfers, MaterializeGuest transfers, and any non-upper-LCD
  // non-raw/copy transfer. Raw copies and copy-display transfers become live
  // only if consumed by a live draw or live transfer.
  std::vector<uint8_t> xferLive(transfers.size(), 0U);
  for (size_t ti = 0U; ti < transfers.size(); ++ti) {
    const auto &t = transfers[ti];
    const bool isChainableCopy = t.IsRawCopy || t.InputCopyRefCount > 0U;
    if (t.IsTop || t.MaterializeGuest ||
        (t.IsLowerLcd && bottomNeeded) ||
        (!t.IsUpperLcd && !t.IsLowerLcd && !isChainableCopy)) {
      xferLive[ti] = 1U;
    }
  }

  const auto markCompletionLive = [&](uint64_t cid) -> bool {
    if (cid == 0U) return false;
    bool changed = false;
    for (size_t ti = 0U; ti < transfers.size(); ++ti) {
      if (transfers[ti].CompletionId == cid && xferLive[ti] == 0U) {
        xferLive[ti] = 1U;
        changed = true;
      }
    }
    return changed;
  };

  // Step 4: Fixed-point backward reachability.
  bool progress = true;
  while (progress) {
    progress = false;

    // 4a: Live candidates mark all their own draws live.
    for (size_t di = 0U; di < draws.size(); ++di) {
      if (drawLive[di] == 0U && drawCand[di] >= 0 &&
          candidates[static_cast<size_t>(drawCand[di])].Live) {
        drawLive[di] = 1U;
        progress = true;
      }
    }

    // 4b: Live transfers pull in their source CompletionIds or source targets.
    for (size_t ti = 0U; ti < transfers.size(); ++ti) {
      if (xferLive[ti] == 0U) continue;
      const auto &t = transfers[ti];
      if (t.InputCopyRefCount > 0U) {
        for (uint8_t r = 0U; r < t.InputCopyRefCount; ++r) {
          if (markCompletionLive(t.InputCopyRefIds[r])) {
            progress = true;
          }
        }
      } else if (!t.Input.Empty()) {
        for (size_t ci = 0U; ci < candidateCount; ++ci) {
          if (!candidates[ci].Live && candidates[ci].Color.Overlaps(t.Input)) {
            candidates[ci].Live = true;
            progress = true;
          }
        }
      }
    }

    // 4c: Live draws pull in their sampled CopyReference CompletionIds, and
    // conservatively pull in any candidate target or prior transfer whose
    // output overlaps a plain (non-CopyReference) sampled texture.
    for (size_t di = 0U; di < draws.size(); ++di) {
      if (drawLive[di] == 0U) continue;
      const auto &d = draws[di];
      for (uint8_t r = 0U; r < d.CopyRefCount; ++r) {
        if (markCompletionLive(d.CopyRefIds[r])) {
          progress = true;
        }
      }
      if (d.PlainTextureMask != 0U) {
        for (size_t u = 0U; u < d.Textures.size(); ++u) {
          if ((d.PlainTextureMask & (1U << u)) == 0U || d.Textures[u].Empty()) {
            continue;
          }
          const auto &tex = d.Textures[u];
          for (size_t ci = 0U; ci < candidateCount; ++ci) {
            if (!candidates[ci].Live &&
                (candidates[ci].Color.Overlaps(tex) ||
                 candidates[ci].Depth.Overlaps(tex))) {
              candidates[ci].Live = true;
              progress = true;
            }
          }
          for (size_t ti = 0U; ti < transfers.size(); ++ti) {
            if (xferLive[ti] == 0U &&
                transfers[ti].AfterDrawSubmissionId < d.SubmissionId &&
                transfers[ti].Output.Overlaps(tex)) {
              xferLive[ti] = 1U;
              progress = true;
            }
          }
        }
      }
    }
  }

  // Step 5: Any remaining dead candidates can be safely skipped along with
  // their draws, unreachable copy chains, and unpresented upper LCD transfers.
  bool anyDeadCandidate = false;
  for (size_t ci = 0U; ci < candidateCount; ++ci) {
    if (!candidates[ci].Live) {
      anyDeadCandidate = true;
      break;
    }
  }
  if (!anyDeadCandidate) {
    return;
  }

  for (size_t di = 0U; di < draws.size(); ++di) {
    if (drawLive[di] == 0U) {
      plan.SkipDraw[di] = 1U;
      ++plan.SkippedDraws;
    }
  }
  for (size_t ti = 0U; ti < transfers.size(); ++ti) {
    if (xferLive[ti] == 0U) {
      plan.SkipTransfer[ti] = 1U;
      ++plan.SkippedTransfers;
    }
  }

  // Only skip fills that lie strictly inside a dead candidate's colour or
  // depth buffer and do not overlap any live draw's colour/depth/texture or
  // any live transfer's input/output.
  const auto insideDeadCandidate = [&](const BottomSkipRange &r) noexcept -> bool {
    if (r.Empty()) return false;
    for (size_t ci = 0U; ci < candidateCount; ++ci) {
      if (candidates[ci].Live) continue;
      if (candidates[ci].Color.Contains(r) || candidates[ci].Depth.Contains(r)) {
        return true;
      }
    }
    return false;
  };
  const auto overlapsLiveWork = [&](const BottomSkipRange &r) noexcept -> bool {
    for (size_t di = 0U; di < draws.size(); ++di) {
      if (drawLive[di] == 0U) continue;
      const auto &d = draws[di];
      if (d.Color.Overlaps(r) || d.Depth.Overlaps(r)) return true;
      for (const auto &tex : d.Textures) {
        if (tex.Overlaps(r)) return true;
      }
    }
    for (size_t ti = 0U; ti < transfers.size(); ++ti) {
      if (xferLive[ti] == 0U) continue;
      if (transfers[ti].Input.Overlaps(r) || transfers[ti].Output.Overlaps(r)) {
        return true;
      }
    }
    return false;
  };

  for (size_t fi = 0U; fi < fills.size(); ++fi) {
    if (insideDeadCandidate(fills[fi].Range) &&
        !overlapsLiveWork(fills[fi].Range)) {
      plan.SkipFill[fi] = 1U;
      ++plan.SkippedFills;
    }
  }

  plan.Active = plan.SkippedDraws > 0U || plan.SkippedTransfers > 0U ||
                plan.SkippedFills > 0U;
}

} // namespace Sm3dlNativeGame
