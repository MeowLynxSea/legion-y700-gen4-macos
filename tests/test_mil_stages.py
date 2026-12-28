# SPDX-License-Identifier: BSD-2-Clause-Patent
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.EldenMetalNPU.runtime.mil_stages import boundaries, parse, plan, scan


class StagePlanner(unittest.TestCase):
    def test_multiple_outputs_and_fan_in(self):
        op, outs, args, _ = parse(
            "tensor<fp16, [9]> a, tensor<fp16, [9]> b = split(x = x, sizes = s)"
            '[name = tensor<string, []>("split")];'
        )
        self.assertEqual((op, sorted(outs), args["x"]), ("split", ["a", "b"], ["x"]))
        _, _, refs, _ = parse(
            "tensor<fp32, [1, 18]> y = concat(values = (a, b), axis = h)"
            '[name = tensor<string, []>("concat")];'
        )
        self.assertEqual(refs, {"values": ["a", "b"], "axis": ["h"]})

    def test_no_partial_parse(self):
        for signature in (
            "tensor<fp32, [1, ?]> x",
            "tensor<bool, [0]> a",
            "tensor<fp16, [1]> a, tensor<fp16, [2]> a",
        ):
            with self.assertRaises(ValueError):
                scan(signature)
        with self.assertRaises(ValueError):
            parse("tensor<fp16, []> x = add(x = a, x = b)[];")
        with self.assertRaises(ValueError):
            plan([], 64)

    def test_branch_lifetimes_and_repeated_weight(self):
        weights = {"v": ("fp16", (40,)), "w": ("fp16", (40,))}
        types = dict(
            weights,
            wide=("fp32", (1024,)),
            narrow=("fp16", (1,)),
            right=("fp16", (1,)),
            result=("fp16", (1,)),
        )
        last = {"wide": 1, "narrow": 3, "right": 3, "result": 4}

        def node(name, *inputs):
            return "op", {name: types[name]}, {"x": list(inputs)}, ""

        ops = [
            node("wide", "v"),
            node("narrow", "v", "wide"),
            node("right", "w"),
            node("result", "narrow", "right"),
        ]
        self.assertEqual(boundaries(ops, weights, types, last, 100), [0, 2, 4])
        self.assertEqual(boundaries(ops, weights, types, last, 240), [0, 4])


class PointwiseLowering(unittest.TestCase):
    def setUp(self):
        self.types = {
            "x": ("fp16", (2, 320, 16, 20)),
            "w": ("fp16", (384, 320, 1, 1)),
            "b": ("fp16", (384,)),
            "y": ("fp16", (2, 384, 16, 20)),
        }
        self.refs = {"x": ["x"], "weight": ["w"], "bias": ["b"]}

    def node(self, name="y"):
        return ("conv", {name: self.types[name]}, self.refs, "")

    def lower(self, *ops):
        from tools.EldenMetalNPU.runtime.mil_stages import attr
        from tools.EldenMetalNPU.runtime.pointwise import lower

        return lower(ops, self.types, attr)

    def test_single_product_bias_activation_and_output_names(self):
        self.types["projection_0"] = self.types["y"]
        relu = ("relu", {"z": self.types["y"]}, {"x": ["y"]}, "")
        ops = self.lower(self.node(), relu)
        outputs = [
            t for op, out, _, _ in ops if op == "matmul" for _, t in out.values()
        ]
        self.assertEqual(outputs, [(640, 384)])
        nonconst = [item for item in ops if item[0] != "const"]
        self.assertEqual(
            [op[0] for op in nonconst[-5:]],
            ["matmul", "add", "reshape", "transpose", "relu"],
        )
        self.assertEqual(nonconst[-2][1], {"y": self.types["y"]})
        self.assertEqual(nonconst[-1], relu)
        names = [name for _, out, _, _ in ops for name in out]
        self.assertEqual(len(names), len(set(names)))
        self.assertNotIn("projection_0", names)

    def test_reuse_sibling_input_and_fold_nhwc(self):
        self.types.update(
            y2=self.types["y"], source=("fp16", (2, 16, 20, 320)), perm=("int32", (4,))
        )
        const = (
            "const",
            {"perm": self.types["perm"]},
            {},
            "val = tensor<int32, [4]>([0, 3, 1, 2])",
        )
        trans = (
            "transpose",
            {"x": self.types["x"]},
            {"perm": ["perm"], "x": ["source"]},
            "",
        )
        ops = self.lower(const, trans, self.node(), self.node("y2"))
        self.assertEqual(sum(op[0] == "split" for op in ops), 0)
        self.assertEqual(sum(op[0] == "transpose" for op in ops), 3)
        first = next(op for op in ops if op[0] == "reshape")
        self.assertEqual(first[2]["x"], ["source"])
        self.assertEqual(sum(op[0] == "matmul" for op in ops), 2)

    def test_unsupported_partial_row_group_stays_conv(self):
        self.types.update(
            x=("fp16", (2, 320, 17, 19)),
            y=("fp16", (2, 384, 17, 19)),
        )
        self.assertEqual(self.lower(self.node()), [self.node()])

    def test_too_many_packets_and_oversized_spatial_maps(self):
        self.types.update(
            x=("fp16", (1, 1280, 16, 16)),
            w=("fp16", (4400, 1280, 1, 1)),
            y=("fp16", (1, 4400, 16, 16)),
        )
        del self.refs["bias"]
        self.assertEqual(self.lower(self.node()), [self.node()])
        self.types.update(
            x=("fp16", (1, 320, 100, 100)),
            w=("fp16", (640, 320, 1, 1)),
            y=("fp16", (1, 640, 100, 100)),
        )
        self.assertEqual(self.lower(self.node()), [self.node()])

    def test_unsupported_stays_conv(self):
        from tools.EldenMetalNPU.runtime.pointwise import projection

        for name, ty in [
            ("x", ("fp32", (2, 320, 16, 20))),
            ("w", ("fp16", (384, 160, 1, 1))),
            ("w", ("fp16", (384, 320, 3, 3))),
            ("b", ("fp16", (383,))),
            ("y", ("fp16", (2, 384, 17, 18))),
        ]:
            with self.subTest(name=name, ty=ty):
                modified = {**self.types, name: ty}
                self.assertIsNone(projection(self.refs, modified["y"], modified, {}))
        for key, value in [
            ("groups", 2),
            ("groups", 320),
            ("strides", [1, 2]),
            ("pad_type", "custom"),
            ("pad", [0, 1, 0, 0]),
            ("dilations", [2, 2]),
            ("unknown", 1),
            ("pad_type", "invalid"),
            ("groups", None),
        ]:
            with self.subTest(key=key, value=value):
                types = {**self.types, "p": ("int32", ())}
                refs = {**self.refs, key: ["p"]}
                self.assertIsNone(projection(refs, types["y"], types, {"p": value}))

    def test_palette_descriptor_requires_exclusive_use(self):
        fields = 'name = tensor<string, []>("w"), shape = tensor<uint32, [4]>([384, 320, 1, 1])'
        lut = ("constexpr_lut_to_dense", {"w": self.types["w"]}, {}, fields)
        conv = self.node()
        lowered = self.lower(lut, conv)
        self.assertEqual(lowered[0][1]["w"], ("fp16", (384, 320)))
        self.assertTrue(lowered[0][3].endswith("tensor<uint32, [2]>([384, 320])"))
        self.assertEqual(next(op[2]["y"] for op in lowered if op[0] == "matmul"), ["w"])
        reader = ("identity", {"borrowed": self.types["w"]}, {"x": ["w"]}, "")
        shared = self.lower(lut, conv, reader)
        self.assertEqual(shared[0], lut)
        self.assertEqual(shared[-1], reader)
        self.assertNotEqual(
            next(op[2]["y"] for op in shared if op[0] == "matmul"), ["w"]
        )

    def test_stage_workspace_and_low_intensity_guard(self):
        from tools.EldenMetalNPU.runtime.mil_stages import attr
        from tools.EldenMetalNPU.runtime.pointwise import lower

        self.types["y2"] = self.types["y"]
        a, b = self.node(), self.node("y2")
        budget = 2 * 640 * (320 + 384)
        ops = lower([a, b], self.types, attr, workspace=budget)
        self.assertEqual(ops[-1], b)
        self.assertEqual(sum(op[0] == "matmul" for op in ops), 1)
        ops = lower([a, b], self.types, attr, workspace=budget + 2 * 640 * 384)
        self.assertEqual(sum(op[0] == "matmul" for op in ops), 2)
        self.types.update(x=("fp16", (1, 320, 10, 30)), y=("fp16", (1, 384, 10, 30)))
        self.assertEqual(self.lower(self.node()), [self.node()])
