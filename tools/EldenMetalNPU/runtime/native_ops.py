# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Prove small, closed sets of independent MIL operators for Metal execution.

The ordinary MLProgram stays in the package. No inference from a pipeline
name, dispatch geometry or the size of a Metal allocation.
"""

import itertools
import json
import math
import re

KINDS = ("softmax", "layer_norm", "instance_norm", "matmul", "conv")


def recognize(op, types, constants, values):
    kind, outputs, refs, attrs = op
    if (
        kind not in KINDS
        or (
            attrs and not re.fullmatch(r'name = tensor<string, \[\]>\("[^"]*"\)', attrs)
        )
        or len(outputs) != 1
        or any(len(r) != 1 for r in refs.values())
    ):
        return
    args = {k: v[0] for k, v in refs.items()}
    out = next(iter(outputs))
    x = args.get("x")
    if (
        x not in types
        or x in constants
        or out in args.values()
        or types.get(out) != outputs[out]
        or any(name not in types for name in args.values())
        or any(
            not all(d > 0 for d in types[name][1])
            or math.prod(types[name][1]) > 1 << 28
            for name in (*args.values(), out)
        )
    ):
        return
    t, shape = types[x]
    if t not in ("fp16", "fp32") or not 1 <= len(shape) <= 5:
        return

    def literal(key, ty, default=None):
        if key not in args:
            return default
        name = args[key]
        if types.get(name) == ty:
            return values.get(name)

    def operand(key, dims):
        name = args.get(key)
        return types.get(name) == (t, dims) and (
            name not in constants or name in values and values[name] == "blob"
        )

    job = {"op": kind, "x": x, "out": out}
    if kind == "conv":
        if (
            len(shape) != 4
            or set(args)
            - {
                "x",
                "weight",
                "bias",
                "strides",
                "dilations",
                "groups",
                "pad",
                "pad_type",
            }
            or literal("groups", ("int32", ()), 1) != 1
            or literal("strides", ("int32", (2,)), [1, 1]) != [1, 1]
            or literal("dilations", ("int32", (2,)), [1, 1]) != [1, 1]
        ):
            return
        pad = literal("pad_type", ("string", ()), "valid")
        pads = literal("pad", ("int32", (4,)))
        if not (
            (pad == "custom" and pads == [1] * 4)
            or (pad in ("same", "same_lower") and "pad" not in args)
        ):
            return
        b, c, h, w = shape
        result = types[out][1]
        if len(result) != 4:
            return
        m = result[1]
        if (
            types[out] != (t, (b, m, h, w))
            or not operand("weight", (m, c, 3, 3))
            or not operand("bias", (m,))
            or m * c * 64 > 128 << 20
        ):
            return
        return dict(job, weight=args["weight"], bias=args["bias"])

    if kind == "matmul":
        if len(shape) < 2 or set(args) - {"x", "y", "transpose_x", "transpose_y"}:
            return
        trans = literal("transpose_y", ("bool", ()), False)
        if (
            type(trans) is not bool
            or literal("transpose_x", ("bool", ()), False) is not False
        ):
            return
        batch, k = shape[:-2], shape[-1]
        result = types[out][1]
        if (
            math.prod(batch) > 65535
            or len(result) != len(shape)
            or result[:-1] != shape[:-1]
            or types[out][0] != t
        ):
            return
        n = result[-1]
        if not operand("y", batch + ((n, k) if trans else (k, n))):
            return
        return dict(job, y=args["y"], transpose=trans)

    if types[out] != types[x]:
        return
    if kind == "softmax":
        if set(args) - {"x", "axis"}:
            return
        axis = literal("axis", ("int32", ()), -1)
    else:
        eps = literal("epsilon", (t, ()))
        if not isinstance(eps, float) or not 0 < eps < math.inf:
            return
        job["epsilon"] = eps
        if kind == "instance_norm":
            # No affine terms. Spatial axes form one contiguous suffix.
            if set(args) != {"x", "epsilon"} or len(shape) != 4:
                return
            return job
        axes = literal("axes", ("int32", (1,)))
        if (
            set(args) - {"x", "gamma", "beta", "epsilon", "axes"}
            or not isinstance(axes, list)
            or len(axes) != 1
        ):
            return
        axis = axes[0]
    if type(axis) is not int or not -len(shape) <= axis < len(shape):
        return
    job["axis"] = axis % len(shape)
    for key in ("gamma", "beta"):
        if key in args:
            if not operand(key, (shape[axis],)):
                return
            job[key] = args[key]
    return job


def literal_values(constants, types, attr, dense):
    for name, (tag, _, _, attrs) in constants.items():
        if tag == "constexpr_lut_to_dense" and dense:
            yield name, "blob"
        if tag != "const":
            continue
        fields = [m for m in attr.finditer(attrs) if m[1] == "val"]
        if len(fields) != 1:
            continue
        _, t, dims, raw = fields[0].groups()
        if types[name] != (t, tuple(map(int, dims.split(", "))) if dims else ()):
            continue
        if t in ("fp16", "fp32"):
            if raw.startswith("BLOBFILE("):
                yield name, "blob"
            elif not dims and raw.startswith("0x"):
                yield name, float.fromhex(raw)
        elif t in ("bool", "int32", "string"):
            yield name, json.loads(raw)


def select(runs, types, budget=4):
    """Limit extra MLProgram boundaries. This ranks candidates, not GPU time."""
    choices = []
    for i, (_, jobs) in enumerate(runs):
        if not jobs:
            continue
        work = 0
        tensors = set()
        for job in jobs:
            output = job["out"]
            shape = types[job["x"]][1]
            scale = 1
            if job["op"] == "conv":
                scale = 9 * shape[1]
            elif job["op"] == "matmul":
                scale = shape[-1]
            work += math.prod(types[output][1]) * scale
            tensors.update(
                job[k]
                for k in ("x", "out", "weight", "y", "bias", "gamma", "beta")
                if k in job
            )
        traffic = sum(
            math.prod(types[n][1]) * (2 if types[n][0] == "fp16" else 4)
            for n in tensors
        )
        if traffic <= 1280 << 20:
            choices.append((work / (1 + traffic / (64 << 20)), i))
    # Retain a representative from each requested class before assigning
    # remaining slots. Matrix MAC counts and reduction sizes are unlike.
    order = [i for _, i in sorted(choices, reverse=True)]
    first = {}
    for i in order:
        first.setdefault(runs[i][1][0]["op"], i)
    chosen = set(list(dict.fromkeys([*first.values(), *order]))[:budget])
    result = []
    for i, (lo, jobs) in enumerate(runs):
        if i in chosen:
            result.append((lo, jobs))
        elif not result or result[-1][1]:
            result.append((lo, []))
    return result


def partition(graph, inputs, outputs, types, attr, kinds, dense):
    """Cut after graph transforms. Keep independent siblings in one dispatch batch."""
    constants = {next(iter(o[1])): o for o in graph if not o[2]}
    ops = [o for o in graph if o[2]]
    values = dict(literal_values(constants, types, attr, dense))
    last = {n: i for i, op in enumerate(ops) for v in op[2].values() for n in v}
    last.update(dict.fromkeys(outputs, len(ops)))
    runs = []
    produced = set()
    for i, op in enumerate(ops):
        job = recognize(op, types, constants, values) if op[0] in kinds else None
        if job and job["out"] not in last:
            job = None
        refs = set(itertools.chain.from_iterable(op[2].values()))
        if (
            not runs
            or bool(job) != bool(runs[-1][1])
            or (
                job
                and (
                    refs & produced
                    or len(runs[-1][1]) >= 32
                    or job["op"] == "conv"
                    or job["op"] != runs[-1][1][0]["op"]
                )
            )
        ):
            runs.append((i, []))
            produced.clear()
        if job:
            runs[-1][1].append(job)
            produced.add(job["out"])

    runs = select(runs, types)
    if not any(jobs for _, jobs in runs):
        return [(graph, inputs, outputs, [])]
    stages = []
    for idx, (lo, jobs) in enumerate(runs):
        hi = runs[idx + 1][0] if idx + 1 < len(runs) else len(ops)
        body, external, exported, seen = [], {}, {}, set()
        for op in ops[lo:hi]:
            for n in itertools.chain.from_iterable(op[2].values()):
                if n not in seen:
                    if n in constants:
                        body.append(constants[n])
                    else:
                        external[n] = types[n]
                    seen.add(n)
            body.append(op)
            seen.update(op[1])
            exported.update((n, types[n]) for n in op[1] if last.get(n, -1) >= hi)
        if not exported or any(
            t not in ("fp16", "fp32", "int32") or not 1 <= len(shape) <= 5
            for t, shape in itertools.chain(external.values(), exported.values())
        ):
            return [(graph, inputs, outputs, [])]
        stages.append((body, external, exported, jobs))
    return stages


def contract(stage, jobs):
    """Resolve offsets only after palette materialization and weight relocation."""
    from coremltools.proto import MIL_pb2 as mil

    block = stage.mlProgram.functions["main"].block_specializations["CoreML7"]
    blobs = {}
    for op in block.operations:
        if op.type != "const" or not op.attributes["val"].HasField("blobFileValue"):
            continue
        value = op.attributes["val"]
        t = value.type.tensorType
        if value.blobFileValue.fileName != "@model_path/weights/weight.bin":
            raise ValueError("Unexpected weight file")
        blobs[op.outputs[0].name] = [
            {mil.FLOAT16: 1, mil.FLOAT32: 2}[t.dataType],
            [d.constant.size for d in t.dimensions],
            value.blobFileValue.offset,
        ]
    return json.dumps({"jobs": json.loads(jobs), "blobs": blobs}, sort_keys=True)
