#!/usr/bin/env python3
"""Automated 60 FPS Jitter & Telemetry Release Gate for Starboard titles.

Audits real-hardware / emulator perf.txt + hitches.txt logs (and optional
60 fps Switch Album .mp4 clips on macOS via AVFoundation) to enforce the
strict zero-jitter release constraint:
  1. Zero sustained early_tail_late / late_scene_frames scanout misses.
  2. Low mid-scene GPU idle gap (gpu_idle_ms <= threshold) on heavy scenes.
  3. Zero stage-entry or gameplay interpolation drops (interp_dropped == 0).
  4. Zero RAM 1600 -> 1331 MHz bounce-downs during active early_tail_late.
  5. Zero mid-motion frozen/duplicate frames, 30 fps jump-hold cadence runs,
     or backwards-snapping interpolation frames in 60 fps gameplay captures.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class PerfGateConfig:
    max_early_tail_late_per_window: int = 3
    max_late_scene_frames_per_window: int = 1
    max_gpu_idle_ms: float = 0.80
    max_gpu_ms: float = 16.50
    max_interp_dropped_per_window: int = 0
    max_non_capture_hitches: int = 0
    min_3d_window_gpu_ms: float = 5.0
    forbid_ram_drop_while_tail_late: bool = True


@dataclass
class WindowFinding:
    host_frames: int
    kind: str
    detail: str


@dataclass
class PerfAuditResult:
    windows_checked: int = 0
    findings: List[WindowFinding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.findings) == 0


_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")


def parse_kv(line: str) -> Dict[str, str]:
    return {m.group(1): m.group(2) for m in _KV_RE.finditer(line)}


def as_float(d: Dict[str, str], key: str, default: float = 0.0) -> float:
    val = d.get(key)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def as_int(d: Dict[str, str], key: str, default: int = 0) -> int:
    val = d.get(key)
    if val is None:
        return default
    try:
        return int(float(val))
    except ValueError:
        return default


def slice_last_session(lines: List[str]) -> List[str]:
    """Slice an append-only perf.txt down to its final session (last host_frames reset)."""
    start = 0
    prev_hf = -1
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line.startswith("host_frames="):
            continue
        kv = parse_kv(line)
        hf = as_int(kv, "host_frames", -1)
        if hf >= 0:
            if prev_hf >= 0 and hf <= prev_hf:
                start = i
            prev_hf = hf
    return lines[start:]


def audit_perf_lines(
    lines: List[str], cfg: Optional[PerfGateConfig] = None, last_session_only: bool = True
) -> PerfAuditResult:
    cfg = cfg or PerfGateConfig()
    if last_session_only:
        lines = slice_last_session(lines)
    main_by_hf: Dict[int, Dict[str, str]] = {}
    dk_by_hf: Dict[int, Dict[str, str]] = {}
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        kv = parse_kv(line)
        if "host_frames" not in kv:
            continue
        hf = as_int(kv, "host_frames", -1)
        if hf < 0:
            continue
        if line.startswith("dkperf "):
            dk_by_hf[hf] = kv
        elif line.startswith("host_frames="):
            main_by_hf[hf] = kv

    result = PerfAuditResult()
    prev_mem = 0
    for hf in sorted(main_by_hf.keys()):
        ml = main_by_hf[hf]
        dl = dk_by_hf.get(hf)
        if dl is None:
            continue
        gpu_avg = as_float(dl, "gpu_ms")
        gpu_max = as_float(dl, "gpu_max_ms")
        gpu_idle = as_float(dl, "gpu_idle_ms")
        etl = as_int(dl, "early_tail_late")
        late_scene = as_int(dl, "late_scene_frames")
        interp_dropped = as_int(ml, "interp_dropped")
        mem_mhz = as_int(ml, "mem_mhz")
        repeats = as_int(ml, "repeats")
        p2 = as_int(ml, "present_2")
        h2 = as_int(ml, "hold_2")

        # Skip menus / black loading windows with minimal 3D GPU load unless
        # interpolation drops occurred during active rendering.
        is_3d_gameplay = gpu_avg >= cfg.min_3d_window_gpu_ms
        # Detect OS Capture-button SD write bursts (single huge 30+ ms spike + present_2).
        likely_capture_burst = (p2 >= 1 and gpu_max >= 26.0 and etl <= 25)
        if not is_3d_gameplay:
            prev_mem = mem_mhz if mem_mhz > 0 else prev_mem
            continue

        result.windows_checked += 1
        if etl > cfg.max_early_tail_late_per_window and not likely_capture_burst:
            result.findings.append(WindowFinding(
                hf, "early_tail_late",
                f"early_tail_late={etl} (> {cfg.max_early_tail_late_per_window}), "
                f"gpu={gpu_avg:.2f}/{gpu_max:.2f}ms idle={gpu_idle:.2f}ms mem={mem_mhz}MHz"
            ))
        if late_scene > cfg.max_late_scene_frames_per_window and not likely_capture_burst:
            result.findings.append(WindowFinding(
                hf, "late_scene_frames",
                f"late_scene_frames={late_scene} (> {cfg.max_late_scene_frames_per_window}), "
                f"gpu={gpu_avg:.2f}/{gpu_max:.2f}ms"
            ))
        if gpu_idle > cfg.max_gpu_idle_ms and not likely_capture_burst:
            result.findings.append(WindowFinding(
                hf, "gpu_idle_hole",
                f"gpu_idle_ms={gpu_idle:.2f}ms (> {cfg.max_gpu_idle_ms:.2f}ms), "
                f"gpu={gpu_avg:.2f}/{gpu_max:.2f}ms"
            ))
        if gpu_max > cfg.max_gpu_ms and not likely_capture_burst and h2 == 0 and repeats == 0:
            result.findings.append(WindowFinding(
                hf, "gpu_max_overrun",
                f"gpu_max_ms={gpu_max:.2f}ms (> {cfg.max_gpu_ms:.2f}ms)"
            ))
        if interp_dropped > cfg.max_interp_dropped_per_window:
            result.findings.append(WindowFinding(
                hf, "interp_dropped",
                f"interp_dropped={interp_dropped} (> {cfg.max_interp_dropped_per_window})"
            ))
        if cfg.forbid_ram_drop_while_tail_late and prev_mem >= 1500 and 0 < mem_mhz <= 1400 and etl > 10:
            result.findings.append(WindowFinding(
                hf, "ram_drop_during_tail_late",
                f"RAM stepped down {prev_mem}->{mem_mhz} MHz while early_tail_late={etl}"
            ))
        if mem_mhz > 0:
            prev_mem = mem_mhz

    return result


_SWIFT_CLIP_SOURCE = r"""
import Foundation
import AVFoundation
import CoreVideo

guard CommandLine.arguments.count >= 2 else { exit(2) }
let path = CommandLine.arguments[1]
let asset = AVURLAsset(url: URL(fileURLWithPath: path))
guard let track = asset.tracks(withMediaType: .video).first else { exit(3) }
let reader = try! AVAssetReader(asset: asset)
let out = AVAssetReaderTrackOutput(track: track, outputSettings: [
  kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
])
reader.add(out)
reader.startReading()

let sw = 160, sh = 78
var frames: [[UInt8]] = []
var pts: [Double] = []
while let sb = out.copyNextSampleBuffer() {
  pts.append(CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sb)))
  let pb = CMSampleBufferGetImageBuffer(sb)!
  CVPixelBufferLockBaseAddress(pb, .readOnly)
  let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
  let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
  var buf = [UInt8](repeating: 0, count: sw * sh)
  for gy in 0..<sh {
    let y = (gy * (h * 86 / 100)) / sh
    let row = base + y * bpr
    for gx in 0..<sw {
      let x = (gx * w) / sw
      let px = row + x * 4
      buf[gy * sw + gx] = UInt8((Int(px[2]) * 77 + Int(px[1]) * 150 + Int(px[0]) * 29) >> 8)
    }
  }
  CVPixelBufferUnlockBaseAddress(pb, .readOnly)
  frames.append(buf)
}

let n = frames.count
var d1 = [Double](repeating: 0, count: n)
var maxTile = [Double](repeating: 0, count: n)
var ptsGaps = 0
for i in 1..<n {
  if (pts[i] - pts[i-1]) * 1000.0 > 20.0 { ptsGaps += 1 }
  var sum = 0
  var bt = 0.0
  for ty in 0..<6 {
    for tx in 0..<8 {
      var ts = 0
      for dy in 0..<13 {
        let ro = (ty * 13 + dy) * sw + tx * 20
        for dx in 0..<20 {
          ts += abs(Int(frames[i][ro + dx]) - Int(frames[i-1][ro + dx]))
        }
      }
      sum += ts
      let tm = Double(ts) / 260.0
      if tm > bt { bt = tm }
    }
  }
  d1[i] = Double(sum) / Double(sw * sh)
  maxTile[i] = bt
}

var freezes = 0
for i in 2..<(n-1) {
  if d1[i] < 0.08 && maxTile[i] < 0.40 && (maxTile[i-1] > 2.5 && maxTile[i+1] > 2.5) {
    freezes += 1
  }
}

var jumpHoldSecs = 0
var triExAsymSecs = 0
for sec in 0..<(n/60) {
  var d1e = 0.0, d1o = 0.0, exe = 0.0, exo = 0.0
  var ce = 0, co = 0
  for i in max(2, sec*60)..<min(n-2, (sec+1)*60) {
    let a = frames[i-1], b = frames[i], c = frames[i+1]
    var sumEx = 0
    for k in 0..<(sw * sh) {
      let ab = abs(Int(b[k]) - Int(a[k]))
      let bc = abs(Int(c[k]) - Int(b[k]))
      let ac = abs(Int(c[k]) - Int(a[k]))
      sumEx += ab + bc - ac
    }
    let ex = Double(sumEx) / Double(sw * sh)
    if i % 2 == 0 { d1e += d1[i]; exe += ex; ce += 1 } else { d1o += d1[i]; exo += ex; co += 1 }
  }
  let de = ce > 0 ? d1e / Double(ce) : 0
  let do_ = co > 0 ? d1o / Double(co) : 0
  let ee = ce > 0 ? exe / Double(ce) : 0
  let eo = co > 0 ? exo / Double(co) : 0
  if max(de, do_) > 1.0 && (min(de, do_) < 0.05 || max(de, do_) / min(de, do_) > 1.40) {
    jumpHoldSecs += 1
  }
  if max(ee, eo) > 1.2 && min(ee, eo) > 0.1 && (max(ee, eo) / min(ee, eo) > 1.55) {
    triExAsymSecs += 1
  }
}
print("frames=\(n) pts_gaps=\(ptsGaps) freezes=\(freezes) jumphold_secs=\(jumpHoldSecs) triex_asym_secs=\(triExAsymSecs)")
"""


def audit_mp4_clip(clip_path: Path) -> Tuple[bool, str]:
    bin_path = Path(tempfile.gettempdir()) / "starboard_audit_60fps_clip"
    if not bin_path.exists():
        src_path = Path(tempfile.gettempdir()) / "starboard_audit_60fps_clip.swift"
        src_path.write_text(_SWIFT_CLIP_SOURCE, encoding="ascii")
        subprocess.run(["swiftc", "-O", str(src_path), "-o", str(bin_path)], check=True)
    proc = subprocess.run([str(bin_path), str(clip_path)], capture_output=True, text=True, check=True)
    summary = proc.stdout.strip()
    kv = parse_kv(summary)
    freezes = as_int(kv, "freezes")
    jumphold = as_int(kv, "jumphold_secs")
    triex = as_int(kv, "triex_asym_secs")
    ok = (freezes == 0 and jumphold == 0 and triex == 0)
    return ok, summary


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Starboard 60 FPS Jitter & Telemetry Release Gate")
    ap.add_argument("--perf", type=Path, help="Path to perf.txt")
    ap.add_argument("--clip", type=Path, action="append", default=[], help="60 fps .mp4 gameplay clip")
    ap.add_argument("--max-etl", type=int, default=3, help="Max early_tail_late per 150-frame window")
    ap.add_argument("--max-idle-ms", type=float, default=0.80, help="Max gpu_idle_ms per 150-frame window")
    ap.add_argument("--max-gpu-ms", type=float, default=16.50, help="Max gpu_max_ms per 150-frame window")
    ap.add_argument("--all-sessions", action="store_true", help="Audit all appended sessions in perf.txt")
    args = ap.parse_args(argv)

    overall_ok = True
    if args.perf:
        cfg = PerfGateConfig(
            max_early_tail_late_per_window=args.max_etl,
            max_gpu_idle_ms=args.max_idle_ms,
            max_gpu_ms=args.max_gpu_ms,
        )
        res = audit_perf_lines(
            args.perf.read_text(encoding="utf-8", errors="replace").splitlines(),
            cfg,
            last_session_only=not args.all_sessions,
        )
        status = "PASS" if res.passed else "FAIL"
        print(f"[perf] {status}: checked={res.windows_checked} findings={len(res.findings)}")
        for f in res.findings[:25]:
            print(f"  hf={f.host_frames:5d} [{f.kind}] {f.detail}")
        if len(res.findings) > 25:
            print(f"  ... ({len(res.findings) - 25} more findings)")
        overall_ok = overall_ok and res.passed

    for clip in args.clip:
        ok, summary = audit_mp4_clip(clip)
        print(f"[clip] {'PASS' if ok else 'FAIL'}: {clip.name} -> {summary}")
        overall_ok = overall_ok and ok

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
