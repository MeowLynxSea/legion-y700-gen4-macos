#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build opt-in, bounded-lifetime Core ML pipelines from static MIL programs.

Use the compiler shipped with Xcode and coremltools' protobuf definitions.
Only linear, statically typed, single-function MIL with one weight file is
accepted. The source is read-only. A failed conversion leaves no output.
The budget controls stage placement, not a guarantee of total wired memory.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

var = re.compile(r"tensor<(\w+), \[([0-9, ]*)\]> (\w+)")
attr = re.compile(
    r'(\w+) = tensor<(\w+), \[([0-9, ]*)\]>\((BLOBFILE\(.*?\)\)|\[.*?\]|"[^"]*"|[^)]+)\)(?:, |$)'
)
argument = re.compile(r"(\w+) = (\([\w, ]+\)|\w+)(?:, |$)")


def dims(d):
    shape = tuple(int(t) for t in d.split(", ")) if d else ()
    if any(t <= 0 for t in shape):
        raise ValueError("A positive static shape is required")
    return shape


def scan(text):
    bindings = var.findall(text)
    if (
        not bindings
        or ", ".join(f"tensor<{t}, [{d}]> {name}" for t, d, name in bindings) != text
    ):
        raise ValueError("Unsupported tensor declarations")
    result = {name: (t, dims(d)) for t, d, name in bindings}
    if len(result) != len(bindings):
        raise ValueError("Duplicate tensor")
    return result


def typevar(tensor, t, shape):
    from coremltools.proto import MIL_pb2 as mil

    tensor.dataType = mil.DataType.Value(
        {"fp32": "FLOAT32", "fp16": "FLOAT16"}.get(t, t.upper())
    )
    tensor.rank = len(shape)
    for d in shape:
        tensor.dimensions.add().constant.size = d


def varout(v, name, ty):
    v.name = name
    typevar(v.type.tensorType, *ty)


def feature(group, name, ty):
    t, shape = ty
    f = group.add()
    f.name = name
    f.type.multiArrayType.shape.extend(shape)
    f.type.multiArrayType.dataType = {"fp16": 65552, "fp32": 65568, "int32": 131104}[t]


def decode(a, t, shape, value):
    typevar(a.type.tensorType, t, shape)
    if value.startswith("BLOBFILE("):
        m = re.fullmatch(
            r'BLOBFILE\(path = tensor<string, \[\]>\("(@model_path/weights/weight.bin)"\), offset = tensor<uint64, \[\]>\(([0-9]+)\)\)',
            value,
        )
        if not m:
            raise ValueError("Only a relative weights/weight.bin is supported")
        a.blobFileValue.fileName = m[1]
        a.blobFileValue.offset = int(m[2])
        return
    out = a.immediateValue.tensor
    if t in ("fp16", "fp32"):
        nums = [float.fromhex(v) for v in value.strip("[]").split(", ")]
        if t == "fp16":
            out.bytes.values = struct.pack(f"<{len(nums)}e", *nums)
        else:
            out.floats.values.extend(nums)
    else:
        vals = json.loads(value)
        if not isinstance(vals, list):
            vals = [vals]
        if t == "uint32":
            out.bytes.values = struct.pack(f"<{len(vals)}I", *vals)
        else:
            getattr(
                out, {"string": "strings", "int32": "ints", "bool": "bools"}[t]
            ).values.extend(vals)


def parse(line):
    if not line.rstrip().endswith("];"):
        raise ValueError("Unsupported MIL operation")
    left, right = line.strip().split(" = ", 1)
    outputs = scan(left)
    head, attrs = right[:-2].split(")[", 1)
    op, args = head.split("(", 1)
    refs = {}
    for m in argument.finditer(args):
        if m[1] in refs:
            raise ValueError("Duplicate operation input")
        refs[m[1]] = m[2].strip("()").split(", ")
    if argument.sub("", args) or attr.sub("", attrs) or not outputs:
        raise ValueError(line[:180])
    return (op, outputs, refs, attrs)


def size(ty):
    return math.prod(ty[1]) * ({"fp16": 2, "fp32": 4}.get(ty[0], 4))


def plan(lines, limit, *, pointwise=False):

    if (
        len(lines) < 7
        or limit <= 0
        or lines[0].strip() != "program(1.0)"
        or not lines[3].strip().startswith("func main<ios17>(")
        or lines[-1].strip() != "}"
    ):
        raise ValueError("Expected one static ios17 MLProgram")
    if not lines[-2].strip().startswith("} -> ("):
        raise ValueError("Missing program outputs")

    head = lines[3].strip()
    if not head.endswith(") {"):
        raise ValueError("Missing function header")
    initial = scan(head.removeprefix("func main<ios17>(").removesuffix(") {"))
    final = lines[-2].split("-> (")[1].split(");")[0].split(", ")
    types = initial.copy()
    constants = {}
    ops = []
    last = {}
    for line in lines[4:-2]:
        data = parse(line)
        op, outputs, refs, _ = data
        for name in outputs:
            if name in types:
                raise ValueError(name)
        types.update(outputs)
        if not refs:
            if op not in ("const", "constexpr_lut_to_dense") or len(outputs) != 1:
                raise ValueError(op)
            constants[next(iter(outputs))] = data
            continue
        for name in itertools.chain.from_iterable(refs.values()):
            if name not in types:
                raise ValueError(name)
            last[name] = len(ops)
        ops.append(data)
    if not ops or not final or len(set(final)) != len(final):
        raise ValueError("Invalid program outputs")
    for name in final:
        if name not in types or name in constants or name in initial:
            raise ValueError("Expected a computed tensor output")
        last[name] = len(ops)
    # The live set determines the size of the hand-off between stages.
    # Prefer cuts late in a budget window when the live set is small.
    cuts = boundaries(ops, constants, types, last, limit)
    return encode(
        initial, final, ops, constants, types, last, cuts, pointwise=pointwise
    )


def boundaries(ops, constants, types, last, limit):
    cuts = [0]
    live = set()
    scores = {}
    weight = 0
    seen = set()
    for i, (op, out, refs, attrs) in enumerate(ops):
        for name in itertools.chain.from_iterable(refs.values()):
            if name in constants and name not in seen:
                weight += size(types[name])
                seen.add(name)
        live.update(out)
        live = {name for name in live if last.get(name, -1) > i}
        peak = sum(size(types[name]) for name in live)
        # Leave room for indivisible parameters. If an earlier cut is
        # available, do not exceed the soft target by more than 1/16.
        if (
            weight > limit * 0.5
            and all(types[n][0] in ("fp16", "fp32") for n in live)
            and (weight <= limit + limit // 16 or not scores)
        ):
            scores[i + 1] = peak + max(0, limit - weight) // 6
        if weight > limit and scores and i + 1 < len(ops):
            cut = min(scores, key=scores.get)
            cuts.append(cut)
            scores = {}
            seen = set()
            weight = 0
            for o in ops[cut : i + 1]:
                for name in itertools.chain.from_iterable(o[2].values()):
                    if name in constants and name not in seen:
                        weight += size(types[name])
                        seen.add(name)
    cuts.append(len(ops))
    return cuts


def encode(initial, final, ops, constants, types, last, cuts, *, pointwise=False):
    from coremltools.proto import Model_pb2 as model

    result = model.Model(specificationVersion=8)
    for name in initial:
        feature(result.description.input, name, types[name])
    for name in final:
        feature(result.description.output, name, types[name])
    for lo, hi in itertools.pairwise(cuts):
        stage = result.pipeline.models.add(specificationVersion=8)
        stage.mlProgram.version = 1
        f = stage.mlProgram.functions["main"]
        f.opset = "CoreML7"
        b = f.block_specializations[f.opset]
        created = set()
        used = set()
        graph = []
        external = {}
        outs = {}
        # Copy constants only into stages where they are read. Only export
        # values with a downstream reader or a caller-visible output.
        for op in ops[lo:hi]:
            for name in itertools.chain.from_iterable(op[2].values()):
                if name in constants:
                    if name not in used:
                        graph.append(constants[name])
                        used.add(name)
                elif name not in created:
                    external[name] = types[name]
            created.update(op[1])
            for name in op[1]:
                if last.get(name, -1) >= hi:
                    outs[name] = types[name]
            graph.append(op)
        for name in external:
            feature(stage.description.input, name, types[name])
            varout(f.inputs.add(), name, types[name])
        for name in outs:
            feature(stage.description.output, name, types[name])
            b.outputs.append(name)
        stage.description.metadata.userDefined["weightBytes"] = str(
            sum(size(types[t]) for t in used)
        )
        if pointwise:
            if __package__:
                from .pointwise import lower
            else:
                from pointwise import lower
            before = sum(item[0] == "conv" for item in graph)
            graph = lower(graph, types, attr)
            print(
                "pointwise projections",
                before - sum(item[0] == "conv" for item in graph),
            )
        for tag, outputs, refs, attrs in graph:
            o = b.operations.add()
            o.type = tag
            for name, ty in outputs.items():
                varout(o.outputs.add(), name, ty)
            for key, args in refs.items():
                for name in args:
                    o.inputs[key].arguments.add().name = name
            for m in attr.finditer(attrs):
                decode(o.attributes[m[1]], m[2], dims(m[3]), m[4])
        print(
            "stage",
            lo,
            hi,
            "MiB params/in/out",
            *(sum(size(types[t]) for t in seq) >> 20 for seq in [used, external, outs]),
        )
    return result


def compile_model(spec, folder, stem):
    path = folder / (stem + ".mlmodel")
    path.write_bytes(spec.SerializeToString(deterministic=True))
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(path), str(folder)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    path.unlink()
    return path.with_suffix(".mlmodelc")


def prepare(source, dest, limit, *, pointwise=False):
    from coremltools.proto import Model_pb2 as model

    if source.suffix != ".mlmodelc" or not source.is_dir():
        raise ValueError("Expected .mlmodelc")
    data = (source / "model.mil").read_text().splitlines()
    graph = plan(data, limit, pointwise=pointwise)
    if len(graph.pipeline.models) < 2:
        raise ValueError("Graph fits a single stage. Use the original model")
    weights = source / "weights" / "weight.bin"
    if not weights.is_file():
        raise ValueError("Missing weight file")
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").digest()
    stages = dest / "stages"
    stages.mkdir(exist_ok=True)
    # One copy per backing file. Stages share this file independent of their
    # relative positions in the graph. Avoid a link to the source directory.
    saved = stages / (digest.hex() + ".bin")
    if not saved.exists():
        shutil.copyfile(weights, saved)
    outer = model.Model(specificationVersion=8)
    outer.description.CopyFrom(graph.description)
    with tempfile.TemporaryDirectory(dir=dest) as path:
        work = Path(path)
        (work / "weights").mkdir()
        os.link(saved, work / "weights" / "weight.bin")
        compiled = compile_model(graph, work, "program")
        for i, stage in enumerate(graph.pipeline.models):
            key = hashlib.sha256(
                digest + stage.SerializeToString(deterministic=True)
            ).hexdigest()
            f = outer.pipeline.models.add(specificationVersion=8)
            f.description.CopyFrom(stage.description)
            f.customModel.className = "EldenProgramStage"
            f.customModel.parameters["stage"].stringValue = key
            cost = int(stage.description.metadata.userDefined["weightBytes"])
            f.customModel.parameters["weightBytes"].longValue = cost
            if i:
                previous = outer.pipeline.models[i - 1].customModel.parameters
                previous["next"].stringValue = key
                previous["nextBytes"].longValue = cost
            target = stages / (key + ".mlmodelc")
            if target.exists():
                continue
            original = compiled / ("model" + str(i))
            blob = original / "weights" / "weight.bin"
            if blob.exists():
                if blob.stat().st_size != saved.stat().st_size:
                    raise ValueError("Compiler changed weight file")
                with blob.open("rb") as b:
                    if hashlib.file_digest(b, "sha256").digest() != digest:
                        raise ValueError("Compiler changed weight content")
                blob.unlink()
                blob.symlink_to(Path("../..") / saved.name)
            original.rename(target)
    compile_model(outer, dest, source.stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("programs", nargs="+", type=Path)
    parser.add_argument("--budget-mib", type=int, required=True)
    parser.add_argument(
        "--pointwise",
        action="store_true",
        help="lower compatible FP16 1x1 convolutions",
    )
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists() or len({p.name for p in args.programs}) != len(args.programs):
        parser.error("Supply a new output and distinct model basenames")
    if any(dest.is_relative_to(p.resolve()) for p in args.programs):
        parser.error("Output must be outside source packages")
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        work = Path(folder) / "build"
        work.mkdir()
        for p in args.programs:
            prepare(p, work, args.budget_mib << 20, pointwise=args.pointwise)
        work.rename(dest)


if __name__ == "__main__":
    main()
