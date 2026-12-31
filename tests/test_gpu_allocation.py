# SPDX-License-Identifier: BSD-2-Clause-Patent
import tempfile
import unittest
from pathlib import Path

from tools.EldenMetalNPU.runtime.allocation_report import compare, counters, summarize
from tools.EldenMetalNPU.runtime.driver import stage


class GPUAllocation(unittest.TestCase):
    monitor = """lost 0 recoveries 1 jobs_replayed 0
wired 36 MiB of 8192, surfaces 8, faults 0
lost 0 recoveries 2 jobs_replayed 0
wired 92 MiB of 8192, surfaces 8, faults 3
"""
    log = """INPUT 1 70017, 5.5,
GPUALLOC_CONFIG residency=1 original=1 gpu_only=1
GPUPROFILE apple7=1 rate=0
ISOLATED
UNET1_OK
GPUALLOC seq=1 kind=remap bytes=123 bo_bytes=4096 available=unknown ok=1 stage=done rc=0 same_va=0
UNET2_OK
SAVED 300.12s
real 301.25
PNG_OK
RESULT=0
"""

    def test_abba_failures_are_not_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("a1", "b1", "b2", "a2", "end"):
                (root / (name + ".id")).write_text("a" * 64)
                log = self.log
                if name.startswith("a"):
                    log = log.split("UNET2_OK")[0].replace("residency=1", "residency=0")
                    log = log.replace("remap", "nocopy").replace("ok=1 stage=done rc=0", "ok=0 stage=wire_prepare rc=3758097085")
                    log += "RESULT=134\n"
                (root / (name + ".log")).write_text(log)
                (root / (name + ".mon")).write_text(self.monitor)
            result = compare(root)
            self.assertEqual(result["completion"], {"off": "0/2", "on": "2/2"})
            self.assertEqual(result["repeated_on"], "unknown")
            self.assertEqual(result["against_off"], "unknown")
            self.assertFalse(result["remapped_in_both"])
            a, b = result["runs"]["a1"], result["runs"]["b2"]
            self.assertEqual(a["failures"][0]["phase"], "unet2")
            self.assertEqual(a["failures"][0]["available"], "unknown")
            self.assertEqual((b["remaps"], b["changed_va"], b["wired_peak_mib"]), (1, 1, 92))
            self.assertEqual((b["faults"], b["recoveries"], b["saved_s"]), (3, 1, 300.12))
            (root / "end.id").unlink()
            (root / "a2.log").unlink()
            with self.assertRaises(FileNotFoundError):
                compare(root)
            part = compare(root, partial=True)
            self.assertFalse(part["full_series"])
            self.assertEqual(part["missing"], ["a2"])
            self.assertEqual(part["completion"], {"off": "0/1", "on": "2/2"})
            (root / "b1.id").write_text("b" * 64)
            with self.assertRaises(ValueError):
                compare(root, partial=True)

    def test_heap_pair_is_separate_from_abba(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            event = "GPUTABLES path=sparse bytes=3221225472 prepare_rc=0 same_va=1 rc=0"
            log = self.log.replace("SAVED", event + "\nSAVED")
            for name in ("b1", "b2", "end"):
                (root / (name + ".id")).write_text("d" * 64)
            for name in ("b1", "b2"):
                (root / (name + ".log")).write_text(log)
                (root / (name + ".mon")).write_text(self.monitor)
            result = compare(root, heap_pair=True)
            self.assertEqual(result["completion"], {"off": "unknown", "on": "2/2"})
            self.assertEqual(result["runs"]["b2"]["tables"][0]["same_va"], "1")
            self.assertEqual(result["repeated_on"], "unknown")
            kernel = "GPUTABLES path=kernel bytes=3221225472 missing_pages=1539 rc=0"
            for bad in ("", kernel, event + " addr=123", event.replace("rc=0", "rc=1")):
                (root / "b2.log").write_text(log.replace(event, bad))
                with self.assertRaises(ValueError):
                    compare(root, heap_pair=True)
            (root / "b1.log").write_text(log.replace(event, kernel))
            (root / "b2.log").write_text(log.replace(event, kernel))
            self.assertEqual(compare(root, heap_pair=True)["runs"]["b1"]["tables"][0]["missing_pages"], "1539")
            (root / "a1.log").write_text(log)
            with self.assertRaises(ValueError):
                compare(root, heap_pair=True)

    def test_invalid_or_incomplete(self):
        for old, new in (("apple7=1", "apple7=0"), ("original=1", "original=0"), ("70017", "1"),
                         ("gpu_only=1", "gpu_only=0"), ("RESULT=0", ""), ("seq=1", "seq=2")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                summarize(self.log.replace(old, new), self.monitor, 1)
        self.assertFalse(summarize(self.log.replace("PNG_OK", ""), self.monitor, 1)["complete"])
        self.assertEqual(counters("")["wired_peak_mib"], "unknown")
        self.assertEqual(counters(self.monitor * 2)["faults"], "unknown")

    def test_output_and_retirement(self):
        monitor = self.monitor + "lost 0 recoveries 2 jobs_replayed 0\nwired 35 MiB of 8192, surfaces 8, faults 3\n"
        values = counters(monitor)
        self.assertEqual((values["wired_delta_mib"], values["peak_to_end_mib"]), (-1, 57))
        self.assertEqual(values["jobs_failed"], "unknown")
        self.assertEqual(values["jobs_replayed"], 0)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("a1", "b1", "b2", "a2", "end"):
                (root / (name + ".id")).write_text("a" * 64)
                log = self.log.replace("PNG_OK", "PNG_OK\nPNG_SHA256=" + "1"*64 + "\nLATENT_SHA256=" + "2"*64)
                if name.startswith("a"):
                    log = log.replace("residency=1", "residency=0").replace("remap", "nocopy")
                else:
                    log = log.replace("UNET1_OK", "UNET1_OK\nGPURESIDENT admission=candidate bytes=1048576\n"
                                      "GPUALLOC seq=2 kind=unmap bytes=123 ok=1")
                (root / (name + ".log")).write_text(log)
                (root / (name + ".mon")).write_text(monitor)
            report = compare(root)
            self.assertTrue(report["remapped_in_both"])
            self.assertEqual(report["runs"]["b1"]["unmap_logical_bytes"], 123)
            self.assertEqual(report["runs"]["b2"]["remap_logical_bytes"], 123)
            self.assertEqual(report["runs"]["b1"]["admissions"], {"candidate": 1})
            self.assertEqual(report["against_off"], "match")
            self.assertEqual(report["repeated_on"], "match")
            b2 = root / "b2.log"
            b2.write_text(b2.read_text().replace("2"*64, "3"*64))
            self.assertEqual(compare(root)["repeated_on"], "different")
            self.assertEqual(compare(root)["against_off"], "different")

    def test_failed_decode_preserves_only_latent_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("a1", "b1", "b2"):
                (root / (name + ".id")).write_text("a" * 64)
                log = self.log.split("SAVED")[0]
                if name.startswith("a"):
                    log = log.replace("residency=1", "residency=0").replace("remap", "nocopy")
                    log = log.replace("UNET2_OK", "")
                else:
                    log += "LATENT_SHA256=" + "1" * 64 + "\n"
                (root / (name + ".log")).write_text(log + "RESULT=134\n")
                (root / (name + ".mon")).write_text(self.monitor)
            report = compare(root, partial=True)
            self.assertEqual(report["completion"]["on"], "0/2")
            self.assertEqual(report["repeated_on"], "unknown")
            self.assertEqual(report["repeated_on_latent"], "match")
            self.assertFalse(report["runs"]["a1"]["unet2_ok"])
            b2 = root / "b2.log"
            b2.write_text(b2.read_text().replace("1" * 64, "2" * 64))
            self.assertEqual(compare(root, partial=True)["repeated_on_latent"], "different")
            b2.write_text(b2.read_text().replace("UNET2_OK", ""))
            self.assertEqual(compare(root, partial=True)["repeated_on_latent"], "unknown")

    def test_residency_events_are_not_releases(self):
        data = self.log.replace("UNET1_OK", "UNET1_OK\nGPURESIDENT admission=file bytes=1048576\n"
                                "GPURESIDENT event=member\nGPURESIDENT event=file_hold\n"
                                "GPURESIDENT event=member").replace("kind=remap", "kind=nocopy")
        result = summarize(data, self.monitor, 1)
        self.assertEqual(result["admission_bytes"], {"file": 1048576})
        self.assertEqual(result["events"], {"member": 2, "file_hold": 1})
        self.assertEqual((result["unmap_requests"], result["remaps"]), (0, 0))
        with self.assertRaises(ValueError):
            summarize(data.replace("residency=1", "residency=0"), self.monitor, 0)

    def test_invalid_residency(self):
        with self.assertRaisesRegex(ValueError, "residency disabled"):
            summarize(self.log.replace("residency=1", "residency=0").replace("remap", "unmap"), self.monitor, 0)
        trace = self.log.replace("same_va=0", "same_va=unknown\nGPURESIDENT state=stopped")
        result = summarize(trace, self.monitor, 1)
        self.assertTrue(result["stopped"])
        self.assertEqual(result["changed_va"], "unknown")

    def test_isolation_before_patch(self):
        with self.assertRaisesRegex(ValueError, "isolated GPU profile"):
            stage(Path(), Path(), isolated=False, trial=True, profile_gpu=True)
