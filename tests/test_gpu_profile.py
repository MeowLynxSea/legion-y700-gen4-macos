# SPDX-License-Identifier: BSD-2-Clause-Patent
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.EldenMetalNPU.runtime.gpu_profile import summarize


class TestGPUProfile(unittest.TestCase):
    log = """GPUPROFILE apple7=0 rate=1
IR3 12 ok=1 wave=64 waves=8 regs=21 half=1 inst=950 nop=11 ldp=0 stp=0
IR3 13 ok=0
GPUKERNEL 12 entry=first logical=32 static_tg=0
GPUKERNEL 13 entry=second logical=32 static_tg=128
GPUJOB 9 12 groups=1,2,1 threads=64,1,1 tg=4096 mnk=0,0,0 ns=200
GPUJOB 7 13 groups=3,2,1 threads=32,1,1 tg=128 mnk=192,128,512 ns=800
GPUCB 7 seen=2 sampled=1 skipped=1 redirected=2 ok=1
GPUJOB 9 12 groups=1,2,1 threads=64,1,1 tg=4096 mnk=0,0,0 ns=400
GPUCB 9 seen=2 sampled=2 skipped=0 redirected=0 ok=1"""

    def test_interleaved_completion_and_missing_executable(self):
        summary, rows = summarize(self.log.splitlines())
        self.assertEqual((summary["sampled"], summary["skipped"], summary["redirected"]), (3, 1, 2))
        self.assertEqual([r["entry"] for r in rows], ["second", "first"])
        self.assertNotIn("regs", rows[0])
        self.assertEqual((rows[1]["regs"], rows[1]["median_us"]), (21, 0.3))

    def test_corrupt_or_mixed(self):
        for old, new in (("ns=200", "ns=0"), ("IR3 12", "IR3 13"), ("ok=1 wave", "ok=1 xwave"),
                         ("seen=2", "seen=3"), ("GPUCB 9", "GPUCB 8"), ("rate=1", "rate=0"),
                         ("GPUJOB 7", "RING 7"), ("skipped=1", "skipped=2"), ("GPUKERNEL 12", "other 12")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                summarize(self.log.replace(old, new).splitlines())

    def test_uninstrumented_control(self):
        self.assertEqual(summarize(["GPUPROFILE apple7=1 rate=0"])[1], [])
