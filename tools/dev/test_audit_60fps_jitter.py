#!/usr/bin/env python3
"""Unit tests for audit_60fps_jitter.py release gate."""

import unittest

from audit_60fps_jitter import PerfGateConfig, audit_perf_lines


class Audit60FpsJitterTests(unittest.TestCase):
    def test_clean_60fps_session_passes(self) -> None:
        lines = [
            "host_frames=300 mem_mhz=1329 gpu_mhz=461 interp_dropped=0 repeats=0 present_2=0 hold_2=0",
            "dkperf host_frames=300 frames=150 gpu_ms=12.40 gpu_max_ms=13.50 busy_ms=12.38 gpu_idle_ms=0.02 early_tail_late=0 late_scene_frames=0",
            "host_frames=450 mem_mhz=1329 gpu_mhz=461 interp_dropped=0 repeats=0 present_2=0 hold_2=0",
            "dkperf host_frames=450 frames=150 gpu_ms=12.80 gpu_max_ms=14.10 busy_ms=12.77 gpu_idle_ms=0.03 early_tail_late=1 late_scene_frames=0",
        ]
        res = audit_perf_lines(lines)
        self.assertTrue(res.passed, res.findings)
        self.assertEqual(res.windows_checked, 2)

    def test_rc20_w1_1_idle_hole_and_late_tails_fail(self) -> None:
        lines = [
            "host_frames=28500 mem_mhz=1329 gpu_mhz=461 interp_dropped=0 repeats=0 present_2=0 hold_2=0",
            "dkperf host_frames=28500 frames=280 gpu_ms=15.50 gpu_max_ms=17.48 busy_ms=12.86 gpu_idle_ms=2.63 early_tail_late=257 late_scene_frames=0",
        ]
        res = audit_perf_lines(lines)
        self.assertFalse(res.passed)
        kinds = {f.kind for f in res.findings}
        self.assertIn("early_tail_late", kinds)
        self.assertIn("gpu_idle_hole", kinds)
        self.assertIn("gpu_max_overrun", kinds)

    def test_ram_step_down_during_tail_late_fails(self) -> None:
        lines = [
            "host_frames=36750 mem_mhz=1598 gpu_mhz=461 interp_dropped=0 repeats=0 present_2=0 hold_2=0",
            "dkperf host_frames=36750 frames=300 gpu_ms=16.48 gpu_max_ms=18.09 busy_ms=13.58 gpu_idle_ms=2.89 early_tail_late=300 late_scene_frames=0",
            "host_frames=36900 mem_mhz=1329 gpu_mhz=461 interp_dropped=0 repeats=0 present_2=0 hold_2=0",
            "dkperf host_frames=36900 frames=300 gpu_ms=16.19 gpu_max_ms=17.40 busy_ms=12.78 gpu_idle_ms=3.40 early_tail_late=300 late_scene_frames=0",
        ]
        res = audit_perf_lines(lines)
        self.assertFalse(res.passed)
        kinds = {f.kind for f in res.findings}
        self.assertIn("ram_drop_during_tail_late", kinds)

    def test_stage_entry_interp_dropped_fails(self) -> None:
        lines = [
            "host_frames=15000 mem_mhz=1598 gpu_mhz=461 interp_dropped=11 repeats=11 present_2=1 hold_2=12",
            "dkperf host_frames=15000 frames=190 gpu_ms=11.16 gpu_max_ms=32.23 busy_ms=10.83 gpu_idle_ms=0.24 early_tail_late=15 late_scene_frames=0",
        ]
        res = audit_perf_lines(lines)
        self.assertFalse(res.passed)
        kinds = {f.kind for f in res.findings}
        self.assertIn("interp_dropped", kinds)

    def test_append_only_perf_audits_last_session_by_default(self) -> None:
        lines = [
            "host_frames=300 mem_mhz=1329 gpu_mhz=461 interp_dropped=0 repeats=0 present_2=0 hold_2=0",
            "dkperf host_frames=300 frames=150 gpu_ms=16.10 gpu_max_ms=18.20 busy_ms=13.00 gpu_idle_ms=3.10 early_tail_late=150 late_scene_frames=50",
            "host_frames=150 mem_mhz=1598 gpu_mhz=461 interp_dropped=0 repeats=0 present_2=0 hold_2=0",
            "dkperf host_frames=150 frames=150 gpu_ms=12.10 gpu_max_ms=13.20 busy_ms=12.08 gpu_idle_ms=0.02 early_tail_late=0 late_scene_frames=0",
        ]
        res_last = audit_perf_lines(lines)
        self.assertTrue(res_last.passed, res_last.findings)
        self.assertEqual(res_last.windows_checked, 1)
        res_all = audit_perf_lines(lines, last_session_only=False)
        self.assertFalse(res_all.passed)


if __name__ == "__main__":
    unittest.main()
