# SPDX-License-Identifier: BSD-2-Clause-Patent
import itertools
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.EldenMetalNPU.runtime import native_ops
from tools.EldenMetalNPU.runtime.mil_stages import attr, parse


def node(kind, types, dest="out", **refs):
    return kind, {dest: types[dest]}, {k: [v] for k, v in refs.items()}, ""


class AdrenoSemantics(unittest.TestCase):
    def test_convolution_rejects_non_equivalent_semantics(self):
        types = {
            "x": ("fp32", (3, 13, 25, 47)),
            "w": ("fp32", (21, 13, 3, 3)),
            "b": ("fp32", (21,)),
            "out": ("fp32", (3, 21, 25, 47)),
            "mode": ("string", ()),
            "padding": ("int32", (4,)),
            "s": ("int32", (2,)),
            "g": ("int32", ()),
        }
        op = node(
            "conv",
            types,
            x="x",
            weight="w",
            bias="b",
            groups="g",
            strides="s",
            dilations="s",
            pad_type="mode",
            pad="padding",
        )
        literals = {"mode": "custom", "padding": [1] * 4, "s": [1, 1], "g": 1}
        self.assertEqual(native_ops.recognize(op, types, {}, literals)["weight"], "w")
        for bad in (
            {"s": [1, 2]},
            {"g": 13},
            {"padding": [2, 0, 1, 1]},
            {"mode": "valid"},
            {"mode": "same"},
            {"s": None},
        ):
            self.assertIsNone(native_ops.recognize(op, types, {}, literals | bad))
        for bad in (
            {"w": ("fp32", (21, 3, 3, 13))},
            {"b": ("fp16", (21,))},
            {"x": ("fp32", (3, 25, 47, 13))},
        ):
            self.assertIsNone(native_ops.recognize(op, types | bad, {}, literals))
        extra = (*op[:3], 'mode = tensor<string, []>("unknown")')
        self.assertIsNone(native_ops.recognize(extra, types, {}, literals))
        op[2]["activation"] = ["unknown"]
        self.assertIsNone(native_ops.recognize(op, types, {}, literals))

    def test_gemm_batch_transpose_and_alias(self):
        for prefix in ((), (3,), (2, 5)):
            types = {
                "x": ("fp16", prefix + (17, 13)),
                "w": ("fp16", prefix + (7, 13)),
                "out": ("fp16", prefix + (17, 7)),
                "t": ("bool", ()),
            }
            op = node("matmul", types, x="x", y="w", transpose_y="t")
            self.assertTrue(
                native_ops.recognize(op, types, {}, {"t": True})["transpose"]
            )
            for literal in ({}, {"t": False}, {"t": 1}):
                self.assertIsNone(native_ops.recognize(op, types, {}, literal))
            if prefix:
                bad = types | {"w": ("fp16", (7, 13))}
                self.assertIsNone(native_ops.recognize(op, bad, {}, {"t": True}))
            self.assertIsNone(native_ops.recognize(op, types, {"w": None}, {"t": True}))
        alias = node("matmul", types, dest="x", x="x", y="w")
        self.assertIsNone(native_ops.recognize(alias, types, {}, {}))

    def test_precise_reduction_axes(self):
        types = dict.fromkeys(["x", "out"], ("fp32", (2, 7, 23, 11)))
        types.update(
            axis=("int32", ()), axes=("int32", (1,)), g=("fp32", (7,)), e=("fp32", ())
        )
        norm = node("layer_norm", types, x="x", gamma="g", axes="axes", epsilon="e")
        literals = {"axes": [-3], "e": 0.0001}
        self.assertEqual(native_ops.recognize(norm, types, {}, literals)["axis"], 1)
        for bad in ({"axes": [2]}, {"axes": [1, 2]}, {"e": 0.0}, {"e": float("nan")}):
            self.assertIsNone(native_ops.recognize(norm, types, {}, literals | bad))
        soft = node("softmax", types, x="x", axis="axis")
        self.assertEqual(native_ops.recognize(soft, types, {}, {"axis": -1})["axis"], 3)
        for axis in (-5, 4, None, True):
            self.assertIsNone(native_ops.recognize(soft, types, {}, {"axis": axis}))

    def test_cut_preserves_branches_and_fallback_programs(self):
        types = dict.fromkeys("abcdef", ("fp16", (2, 17, 19)))
        axis = parse("tensor<int32, []> ax = const()[val = tensor<int32, []>(-1)];")
        types.update(axis[1])
        graph = [
            axis,
            node("softmax", types, "b", x="a", axis="ax"),
            node("softmax", types, "c", x="a", axis="ax"),
            node("softmax", types, "d", x="c", axis="ax"),
            node("add", types, "e", x="b", y="d"),
            node("mul", types, "f", x="e", y="a"),
        ]
        inputs, outputs = {"a": types["a"]}, {"f": types["f"]}
        parts = native_ops.partition(
            graph, inputs, outputs, types, attr, {"softmax"}, False
        )
        self.assertEqual([len(p[3]) for p in parts], [2, 1, 0])
        self.assertEqual(parts[0][0], graph[:3])
        self.assertEqual(parts[1][0], [axis, graph[3]])
        self.assertEqual(list(parts[0][2]), ["b", "c"])
        self.assertEqual(list(parts[1][1]), ["c"])
        self.assertEqual(list(parts[2][1]), ["b", "d", "a"])
        self.assertEqual(parts[2][2], outputs)
        unchanged = native_ops.partition(graph, inputs, outputs, types, attr, (), False)
        self.assertEqual(unchanged, [(graph, inputs, outputs, [])])

    def test_boundary_budget_is_per_source_stage(self):
        names = [f"v{i}" for i in range(101)]
        types = dict.fromkeys(names, ("fp16", (3, 17)))
        graph = [node("softmax", types, b, x=a) for a, b in itertools.pairwise(names)]
        parts = native_ops.partition(
            graph,
            {"v0": types["v0"]},
            {"v100": types["v100"]},
            types,
            attr,
            {"softmax"},
            False,
        )
        self.assertLessEqual(len(parts), 9)
        self.assertEqual(sum(len(p[3]) for p in parts), 4)
        self.assertEqual([o for p in parts for o in p[0]], graph)


if __name__ == "__main__":
    unittest.main()
