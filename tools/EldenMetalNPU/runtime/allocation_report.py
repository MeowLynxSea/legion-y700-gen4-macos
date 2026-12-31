# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Summarize one isolated allocation_run.sh series, including aborted attempts."""
from collections import Counter
import argparse
import json
import re
from pathlib import Path

ORDER = ("a1", "b1", "b2", "a2")
UNKNOWN = "unknown"


def delta(values):
    if len(values) < 2 or any(a > b for a, b in zip(values, values[1:])):
        return UNKNOWN
    return values[-1] - values[0]


def counters(monitor):
    samples = re.findall(r"^wired (\d+) MiB of (\d+), .*faults (\d+)", monitor, re.M)
    wired = [int(w) for w, _, _ in samples]
    peak = max(wired, default=UNKNOWN)
    result = dict(samples=len(samples), wired_peak_mib=peak,
                  wired_start_mib=wired[0] if wired else UNKNOWN,
                  wired_end_mib=wired[-1] if wired else UNKNOWN,
                  wired_delta_mib=wired[-1] - wired[0] if len(wired) >= 2 else UNKNOWN,
                  peak_to_end_mib=peak - wired[-1] if len(wired) >= 2 else UNKNOWN,
                  limits_mib=sorted({int(b) for _, b, _ in samples}),
                  faults=delta([int(f) for _, _, f in samples]))
    rows = [line for line in monitor.splitlines() if line.startswith("lost ")]
    for key in ("lost", "recoveries", "jobs_replayed", "jobs_failed", "failures", "watchdog"):
        values = [re.search(rf"(?:^| ){key} (\d+)(?: |$)", row) for row in rows]
        name = "gpu_failures" if key == "failures" else key
        result[name] = (delta([int(v[1]) for v in values])
                        if len(rows) == len(samples) and all(values) else UNKNOWN)
    return result


def output_status(runs):
    if len(runs) < 2:
        return UNKNOWN
    pairs = {(run["png_sha256"], run["latent_sha256"]) for run in runs}
    if any(UNKNOWN in pair for pair in pairs):
        return UNKNOWN
    return "match" if len(pairs) == 1 else "different"


def summarize(log, monitor, mode):
    lines = log.splitlines()
    config = f"GPUALLOC_CONFIG residency={mode} original=1 gpu_only=1"
    for prefix, expected in (("GPUALLOC_CONFIG", config), ("GPUPROFILE", "GPUPROFILE apple7=1 rate=0"),
                             ("INPUT", "INPUT 1 70017, 5.5,"), ("ISOLATED", "ISOLATED")):
        if [s for s in lines if s.startswith(prefix)] != [expected]:
            raise ValueError(f"missing or mixed {prefix}")
    if not lines or not re.fullmatch(r"RESULT=\d+", lines[-1]):
        raise ValueError("missing process exit")
    status = int(lines[-1].split("=")[1])
    result = counters(monitor)
    phase = "before_unet1_end"
    seen = set()
    failures = []
    tables = []
    unmaps = 0
    logical_bytes = Counter()
    admissions = Counter()
    events = Counter()
    admitted_bytes = Counter()
    remaps = failed = moved = unobserved = 0
    for line in lines:
        if line == "UNET1_OK":
            if phase != "before_unet1_end":
                raise ValueError("duplicate UNet marker")
            phase = "unet2"
        elif line == "UNET2_OK":
            if phase != "unet2":
                raise ValueError("missing or duplicate UNet marker")
            phase = "after_unet2"
        elif line.startswith("GPUTABLES"):
            if not re.fullmatch(r"GPUTABLES path=(sparse bytes=\d+ prepare_rc=\d+ same_va=(0|1|unknown)"
                                r"|kernel bytes=\d+ missing_pages=(\d+|unknown)) rc=\d+", line):
                raise ValueError("invalid heap table event")
            row = dict(item.split("=", 1) for item in line.split()[1:])
            tables.append(dict(phase=phase, **row))
        elif line.startswith("GPURESIDENT event="):
            if not mode:
                raise ValueError("unexpected residency event")
            events[line.split("=", 1)[1]] += 1
        elif line.startswith("GPURESIDENT admission="):
            if not mode:
                raise ValueError("unexpected residency event")
            fields = dict(item.split("=", 1) for item in line.split()[1:])
            admissions[fields["admission"]] += 1
            admitted_bytes[fields["admission"]] += int(fields["bytes"])
        elif line.startswith("GPUALLOC "):
            row = dict(item.split("=", 1) for item in line.split()[1:])
            seq = int(row["seq"])
            if seq <= 0 or seq in seen or row["ok"] not in ("0", "1"):
                raise ValueError("invalid allocation event")
            seen.add(seq)
            if row["ok"] == "0":
                failures.append(dict(phase=phase, **{key: row[key] for key in
                                ("seq", "kind", "bytes", "bo_bytes", "available", "stage", "rc")}))
            if row["kind"] in ("remap", "unmap") and not mode:
                raise ValueError("residency disabled")
            if row["kind"] in ("unmap", "remap") and row["ok"] == "1":
                # Logical bytes count repeated uses too. Kernel unpin may lag.
                logical_bytes[row["kind"]] += int(row["bytes"])
            if row["kind"] == "unmap":
                unmaps += row["ok"] == "1"
            if row["kind"] == "remap":
                remaps += row["ok"] == "1"
                failed += row["ok"] == "0"
                moved += row["ok"] == "1" and row["same_va"] == "0"
                unobserved += row["ok"] == "1" and row["same_va"] == UNKNOWN
    if not seen or max(seen) != len(seen):
        raise ValueError("allocation trace missing or incomplete")
    saved = re.findall(r"^SAVED ([0-9.]+)s$", log, re.M)
    wall = re.findall(r"^real +([0-9.]+)$", log, re.M)
    complete = status == 0 and phase == "after_unet2" and "PNG_OK" in lines and len(saved) == 1
    for key in ("PNG", "LATENT"):
        hashes = re.findall(rf"^{key}_SHA256=([0-9a-f]{{64}})$", log, re.M)
        result[key.lower() + "_sha256"] = hashes[0] if len(hashes) == 1 else UNKNOWN
    result.update(tables=tables, events=dict(events), admissions=dict(admissions), admission_bytes=dict(admitted_bytes),
                  unmap_requests=unmaps, unmap_logical_bytes=logical_bytes["unmap"],
                  remap_logical_bytes=logical_bytes["remap"],
                  stopped="GPURESIDENT state=stopped" in lines,
                  residency=mode, exit=status, unet2_ok=phase == "after_unet2", complete=complete, failures=failures,
                  remaps=remaps, remap_failed=failed, changed_va=moved if not unobserved else UNKNOWN,
                  wall_s=float(wall[0]) if len(wall) == 1 else UNKNOWN,
                  saved_s=float(saved[0]) if complete else UNKNOWN)
    return result


def compare(root, partial=False, heap_pair=False):
    order = ("b1", "b2") if heap_pair else ORDER
    if heap_pair and any((root / (a + ".log")).exists() for a in ("a1", "a2")):
        raise ValueError("unexpected controls in heap pair")
    identity = (root / (f"{order[0]}.id" if partial else "end.id")).read_text().strip()
    if not re.fullmatch("[0-9a-f]{64}", identity):
        raise ValueError("missing identity")
    runs = {}
    for name in order:
        if partial and not (root / f"{name}.log").exists():
            if any((root / f"{later}.log").exists() for later in order[order.index(name) + 1:]):
                raise ValueError("gap in run series")
            break
        if (root / f"{name}.id").read_text().strip() != identity:
            raise ValueError("driver, boot, application or input changed")
        runs[name] = summarize((root / f"{name}.log").read_text(),
                               (root / f"{name}.mon").read_text(), int(name.startswith("b")))
        run = runs[name]
        if not heap_pair and run["tables"]:
            raise ValueError("heap table event in residency control series")
        if heap_pair and run["complete"] and not any(
                t["phase"] == "after_unet2" and t["bytes"] == str(3 << 30) and t["rc"] == "0"
                for t in run["tables"]):
            raise ValueError("missing successful decoder heap event")
    if len({t["path"] for row in runs.values() for t in row["tables"]}) > 1:
        raise ValueError("heap table path changed")
    if not runs:
        raise ValueError("no attempts recorded")
    if (root / "end.id").exists() and (root / "end.id").read_text().strip() != identity:
        raise ValueError("changed final identity")
    if len({n for run in runs.values() for n in run["limits_mib"]}) > 1:
        raise ValueError("GPU budget changed")
    completion = {}
    for mode in (0, 1):
        samples = [row for row in runs.values() if row["residency"] == mode]
        completion["on" if mode else "off"] = (
            f'{sum(row["complete"] for row in samples)}/{len(samples)}' if samples else UNKNOWN)
    successful = [row for row in runs.values() if row["complete"]]
    on = [row for row in successful if row["residency"]]
    off = [row for row in successful if not row["residency"]]
    exercised = all(k in runs and runs[k]["unmap_requests"] > 0 and runs[k]["remaps"] > 0
                    for k in ("b1", "b2"))
    # A decoder allocation can fail after a complete UNet pass. Never
    # count its intermediate digest as a successful image comparison.
    latents = [row["latent_sha256"] for row in runs.values() if row["residency"] and row["unet2_ok"]]
    latent_status = UNKNOWN
    if len(latents) == 2 and UNKNOWN not in latents:
        latent_status = "match" if latents[0] == latents[1] else "different"
    return dict(identity=identity, series="heap_pair" if heap_pair else "abba", full_series=not partial,
                missing=[k for k in order if k not in runs],
                completion=completion,
                repeated_on=output_status(on), repeated_on_latent=latent_status,
                against_off=output_status(successful) if on and off else UNKNOWN,
                remapped_in_both=exercised, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--heap-pair", action="store_true", help="two residency-on decoder heap trials")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true", help="report interrupted attempts without accepting the series")
    mode.add_argument("--run", choices=ORDER, help="inspect one finished run without accepting a mixed/incomplete series")
    args = parser.parse_args()
    if args.run:
        report = summarize((args.directory / f"{args.run}.log").read_text(),
                           (args.directory / f"{args.run}.mon").read_text(), int(args.run.startswith("b")))
    else:
        report = compare(args.directory, args.partial, args.heap_pair)
    print(json.dumps(report, indent=2))
