# SPDX-License-Identifier: BSD-2-Clause-Patent
import unittest

from tools.EldenMetalNPU.runtime.gpu_coverage import compare


class TestCoverage(unittest.TestCase):
    def trace(self, routes, times):
        lines = ["GPUPROFILE apple7=1 rate=1"]
        for i in (1, 2):
            lines += [f"IR3 {i} ok=0",
                      f"GPUKERNEL {i} entry=NDArrayMatrixMultiply logical=32 static_tg=0 "
                      f"op={i-1} air=1 inst={i} blocks=2 buffers=7 writes=4"]
        for i, (route, ns) in enumerate(zip(routes, times)):
            lines.append(f"GPUJOB 1 {2 if i else 1} groups=1,1,1 threads=32,1,1 tg=0 "
                         f"mnk=0,0,0 route={route} ns={ns}")
        lines.append(f"GPUCB 1 seen=3 sampled=3 skipped=0 redirected={sum(bool(r) for r in routes)} ok=1")
        return lines

    def test_weight_original_time_only(self):
        a = self.trace([0, 0, 0], [900, 90, 10])
        b = self.trace([0, 1, 2], [800, 300, 4])
        row, = compare(a, b)
        self.assertEqual((row["recognized_pct"], row["used_pct"]), (10, 1))
        self.assertEqual((row["hits"], row["probes"], row["candidate_ms"]), (1, 1, 1104 / 1e6))

    def test_unmatched_or_missing_coverage(self):
        a = self.trace([0, 0, 0], [900, 90, 10])
        for old, new in [("rate=1", "rate=4"), ("air=1", "air=0"), ("tg=0", "tg=4"),
                         ("op=1", "op=0"), ("redirected=2", "redirected=3")]:
            b = [s.replace(old, new) for s in self.trace([0, 1, 2], [800, 300, 4])]
            with self.subTest(old=old), self.assertRaises(ValueError):
                list(compare(a, b))

    def test_unproven_layout_and_failed_application(self):
        a = self.trace([0, 0, 0], [900, 90, 10])
        a = [s.replace("op=1", "op=0 mma=2") for s in a]
        b = [s.replace("op=1", "op=0 mma=2").replace("route=1", "route=1 qual=7")
             .replace("route=2", "route=2 qual=7") for s in self.trace([0, 1, 2], [900, 300, 9])]
        with self.assertRaises(ValueError):
            list(compare(a, b))
        b.append("NATIVE op=2 selected=1 ticks=100,40 valid=1 qual=7")
        row, = compare(a, b)
        self.assertEqual((row["compiler_pct"], row["probe_pct"]), (0, 9))
        self.assertEqual((row["recognized_pct"], row["used_pct"]), (10, 1))
        with self.assertRaises(ValueError):
            list(compare(a, b + ["RESULT=134"]))
        with self.assertRaises(ValueError):
            list(compare(b, b))

    def test_details_preserve_unclassified_time(self):
        a = [s.replace("entry=NDArrayMatrixMultiply", "entry=unclassified") if s.startswith("GPUKERNEL 1 ")
             else s.replace("inst=2", "gates=10 inst=2") for s in self.trace([0, 0, 0], [900, 90, 10])]
        details = []
        row, = compare(a, a, details)
        self.assertEqual(row["calls"], 2)
        self.assertEqual(details[0]["group"], "other")
        self.assertEqual(details[1]["prefilters"], "program_size_or_inputs|other_builtins")
        with self.assertRaises(ValueError):
            list(compare(a, [s.replace("gates=10", "gates=14") for s in a]))

    def test_trial_confirmation_does_not_imply_use(self):
        def trace(routes):
            lines = self.trace(routes, [200, 700, 100])
            return [s.replace("op=1", "op=0 mma=2") for s in lines]

        a = trace([0, 0, 0])
        b = [s.replace("GPUJOB 1 2 ", "GPUJOB 1 2 qual=9 ") for s in trace([0, 1, 0])]
        for valid in (0, 1):
            check = f"NATIVE op=2 selected=0 ticks=100,105 valid={valid} qual=9"
            row, = compare(a, b + [check])
            self.assertEqual((row["recognized_pct"], row["used_pct"]), (80 * valid, 0))
            self.assertEqual((row["probes"], row["hits"]), (1, 0))
            with self.assertRaises(ValueError):
                list(compare(a, b + [check, check]))
