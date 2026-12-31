#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Compare full-rate Apple7 GPU traces. Names only group results offline.

Use the original GPU time of each matched dispatch, even if the faster
path changes the order or cost of command-buffer completion. Repeated
identical dispatches are paired in order within their signature. Only AIR
contracts and dispatches with a numerically validated runtime decision
count as recognized. A layout hypothesis cannot establish semantic
coverage on its own. Report compile-time proof separately.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

if __package__:
    from .gpu_profile import fields, summarize
else:
    from gpu_profile import fields, summarize


def category(entry):
    if entry.startswith("reduce_stitched"):
        return "fused_reduction"
    if entry.startswith("NDArrayMatrixMultiply"):
        return "matmul"
    if entry.startswith("ndArrayConvWinograd"):
        return "winograd"
    if entry.startswith("ndArrayConvolution2D"):
        return "direct_conv"
    return None


SIGNATURE = ("entry", "logical", "static_tg", "inst", "blocks", "buffers", "writes",
             "inputs", "mma", "collective", "vector", "barrier", "textures", "tgb", "gates")
GRID = ("groups", "threads", "tg", "mnk")


def blockers(gates):
    # Independent prefilters, not a claim that fixing one would prove semantics.
    return "|".join(label for bit, label in (
        (1, "linked_commands_or_coded"), (2, "program_size_or_inputs"),
        (4, "grid_position_or_buffers"), (8, "other_builtins")) if gates & bit)


def buckets(lines, control):
    lines = list(lines)
    summary, _ = summarize(lines)
    if summary["apple7"] != 1 or summary["rate"] != 1 or summary["skipped"]:
        raise ValueError("need a full Apple7 trace without skipped jobs")
    kernels = {}
    checks = {}
    proposals = {}
    probes = defaultdict(int)
    jobs = []
    redirected = defaultdict(int)
    for line in lines:
        t = line.split()
        if not t:
            continue
        if t[0].startswith("RESULT=") and t[0] != "RESULT=0":
            raise ValueError("application failed")
        if t[0] == "NATIVE":
            check = fields([v for v in t[1:] if not v.startswith("ticks=")])
            ticket = check.get("qual", 0)
            if ticket:
                if (ticket in checks or check["valid"] not in (0, 1) or
                        check["selected"] not in (0, 1) or check["selected"] > check["valid"]):
                    raise ValueError("invalid qualification")
                checks[ticket] = check
        elif t[0] == "GPUKERNEL":
            kernels[int(t[1])] = fields(t[2:])
        elif t[0] == "GPUJOB":
            job = fields(t[3:])
            jobs.append((int(t[2]), job))
            redirected[int(t[1])] += job["route"] != 0
        elif t[0] == "GPUCB":
            redirected[int(t[1])] -= fields(t[2:])["redirected"]
    if any(redirected.values()):
        raise ValueError("unaccounted redirection")
    result = defaultdict(list)
    for idx, job in jobs:
        k = kernels[idx]
        route = job["route"]
        trial = job.get("qual", 0)
        if trial:
            shape = (idx, job["groups"], job["mnk"], job["threads"], job["tg"])
            if control or not k.get("mma") or k["op"] or proposals.setdefault(trial, shape) != shape:
                raise ValueError("invalid matrix trial")
            if route == 1:
                probes[trial] += 1
            if route == 2 and not checks.get(trial, {}).get("selected"):
                raise ValueError("unqualified matrix use")
        if (k["air"] != 1 or route not in (0, 1, 2) or
                (route and (control or not (k["op"] or trial)))):
            raise ValueError("missing AIR metadata or unexpected route")
        group = category(k["entry"]) or "other"
        key = (group, *(k.get(name, 0) for name in SIGNATURE), *(job[name] for name in GRID))
        confirmed = checks.get(trial, {}).get("valid", 0)
        result[key].append((job["ns"], k["op"], route, confirmed))
    if probes.keys() != checks.keys() or any(n != 1 for n in probes.values()):
        raise ValueError("missing or unmatched qualification")
    return result


def compare(control, candidate, details=None):
    a, b = buckets(control, True), buckets(candidate, False)
    if not a or a.keys() != b.keys():
        raise ValueError("different shader or dispatch signatures")
    totals = defaultdict(Counter)
    for key, original in a.items():
        if len(original) != len(b[key]):
            raise ValueError(f"different call counts for {key}")
        t = Counter()
        for (ns, _, _, _), (elapsed, op, route, confirmed) in zip(original, b[key]):
            t["baseline"] += ns
            t["candidate"] += elapsed
            t["calls"] += 1
            if op or confirmed:
                t["recognized"] += ns
            if op:
                t["compiler"] += ns
            if route == 1:
                t["probes"] += 1
                t["probing"] += ns
            elif route == 2:
                t["hits"] += 1
                t["used"] += ns
        if details is not None:
            row = dict(zip(SIGNATURE + GRID, key[1:]))
            details.append({**metrics(key[0], t), **row, "prefilters": blockers(row["gates"])})
        if key[0] != "other":
            totals[key[0]].update(t)
    if not totals:
        raise ValueError("no classified dispatches")
    for group, points in sorted(totals.items()):
        yield metrics(group, points)


def metrics(group, t):
    def percent(name):
        return 100 * t[name] / t["baseline"]

    return dict(group=group, original_ms=t["baseline"] / 1e6, recognized_pct=percent("recognized"),
                used_pct=percent("used"), candidate_ms=t["candidate"] / 1e6, calls=t["calls"],
                probes=t["probes"], hits=t["hits"], compiler_pct=percent("compiler"),
                probe_pct=percent("probing"))


def write_rows(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--details", type=Path, help="write every signature in descending baseline time")
    args = parser.parse_args()
    details = []
    try:
        with args.control.open() as a, args.candidate.open() as b:
            rows = list(compare(a, b, details))
    except (ValueError, KeyError, IndexError) as error:
        parser.error(f"unusable trace pair ({error})")
    if args.details:
        with args.details.open("x", newline="") as stream:
            write_rows(stream, sorted(details, key=lambda r: -r["original_ms"]))
    write_rows(sys.stdout, rows)


if __name__ == "__main__":
    main()
