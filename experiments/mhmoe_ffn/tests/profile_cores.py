"""Collect MAGI operator counters and a separate msprof task DB, or reparse offline."""
import argparse
from contextlib import closing
import csv
import json
import math
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import sys

KERNEL = "mhmoe_ffn_cv_kernel"
WARMUPS = 5  # RunCaseOnNpu in bench_mhmoe_ffn_npu.cpp
PIPES = ("cube", "vec", "mte1", "mte2", "mte3", "fixpipe", "scalar")
TIMELINES = {"pipe": "PipeTimeline", "instr": "InstrTimeline"}


def number(raw):
    try:
        value = float(str(raw).strip().rstrip("%"))
        return value if math.isfinite(value) else None
    except ValueError:
        return None


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            yield {k.strip().lower().replace(" ", "_"): (v or "").strip()
                   for k, v in row.items() if k}


def read_pipes(path):
    """Mixed kernels report logical cube0/vector0/vector1 lanes within each block."""
    cores = {}
    for row in records(path):
        block = row.get("block_id", "")
        lane = row.get("sub_block_id", "").lower()
        if not block.isdecimal() or not re.fullmatch(r"(cube|vector)\d+", lane):
            continue
        key = (int(block), lane)
        if key in cores:
            raise ValueError(f"Duplicate block/lane {key} in {path}")
        prefix = "aic" if lane.startswith("cube") else "aiv"
        pct, times = {}, {}
        for pipe in PIPES:
            raw = row.get(f"{prefix}_{pipe}_ratio", "")
            ratio = number(raw)
            if ratio is not None:
                pct[pipe] = round(ratio * (1 if "%" in raw else 100), 6)
            duration = number(row.get(f"{prefix}_{pipe}_time(us)"))
            if duration is not None:
                times[pipe] = duration
        cores[key] = {
            "type": prefix.upper(), "block_id": key[0], "sub_block_id": lane,
            "time_us": number(row.get(f"{prefix}_time(us)")),
            "total_cycles": number(row.get(f"{prefix}_total_cycles")),
            "pipe_pct": pct, "pipe_time_us": times,
        }
    return [cores[key] for key in sorted(cores)]


def read_db(path):
    """Read task metadata only. The DB capture is independent of the operator replay."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {name.upper() for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "TASK" not in tables:
            raise ValueError(f"No TASK table in {path}")
        result = {"task_count": db.execute("SELECT count(*) FROM TASK").fetchone()[0]}
        if {"COMPUTE_TASK_INFO", "STRING_IDS"} <= tables:
            db.row_factory = sqlite3.Row
            result["matching_tasks"] = [dict(row) for row in db.execute("""
                SELECT t.deviceId AS device_id, t.globalTaskId AS global_task_id,
                       s.value AS name, t.startNs AS start_ns, (t.endNs - t.startNs)/1000.0 AS duration_us
                FROM TASK t JOIN COMPUTE_TASK_INFO c ON c.globalTaskId = t.globalTaskId
                JOIN STRING_IDS s ON s.id = c.name
                WHERE instr(lower(s.value), ?) > 0 ORDER BY t.startNs
            """, (KERNEL,))]
        return result


def read_timelines(folder, case):
    for stage, metric in TIMELINES.items():
        root = folder / stage
        if not root.is_dir():
            continue  # Older captures or explicitly disabled.
        log = folder / (stage + ".log")
        if log.exists():
            for line in log.read_text(errors="replace").splitlines():
                if re.search(r"data loss|incomplete|failed to parse pc", line, re.I):
                    case["warnings"].append(f"{metric}: {line.strip()}")
        paths = list(root.rglob("trace.json"))
        if len(paths) != 1:
            case["errors"].append(f"Expected one {metric} trace.json, found {len(paths)}. Check {stage}.log.")
            continue
        path = paths[0]
        try:
            basic = list(path.parent.glob("OpBasicInfo*.csv"))
            ops = list(records(basic[0])) if len(basic) == 1 else []
            if len(ops) != 1 or KERNEL not in ops[0].get("op_name", "").lower():
                raise ValueError("Cannot verify FFN in OpBasicInfo")
            with path.open(encoding="utf-8-sig") as stream:
                data = json.load(stream)
            events = data.get("traceEvents") if isinstance(data, dict) else None
            if not isinstance(events, list) or not any(
                    isinstance(e, dict) and e.get("ph") == "X" and (number(e.get("dur")) or 0) > 0
                    for e in events):
                raise ValueError("No timed events")
            case["timelines"][metric] = {"file": str(path.relative_to(folder)), "events": len(events)}
            del data, events
        except (OSError, ValueError) as exc:
            case["errors"].append(f"Invalid {metric} trace.json: {exc}")


def parse_case(folder, row):
    case = {
        "device": int(row["device"]), "tokens": int(row["tokens"]), "heads": 3,
        "shared_tokens": int(row["shared_tokens"]), "routing": row["routing"],
        "launch_aic": int(row["aic"]), "folder": folder.name,
        "baseline_ms": {key: float(row[field]) for key, field in
                        (("avg", "mean_ms"), ("p50", "median_ms"), ("p90", "p90_ms"))},
        "cores": [], "databases": [], "timelines": {}, "warnings": [], "errors": [],
    }
    read_timelines(folder, case)
    errors = case["errors"]
    warnings = case["warnings"]
    for path in sorted((folder / "db").rglob("msprof*.db")):
        info = {"file": str(path.relative_to(folder))}
        case["databases"].append(info)
        try:
            info.update(read_db(path))
            if not info["task_count"]:
                errors.append(f"Empty TASK table in {path.name}")
            elif not info.get("matching_tasks"):
                warnings.append(f"No FFN name match in {path.name}. Check task names in Insight.")
        except (sqlite3.Error, ValueError) as exc:
            errors.append(f"Cannot read {path.name}: {exc}")
    if not case["databases"]:
        errors.append("No official msprof*.db under db/. Check db.log.")
    files = list((folder / "op").rglob("PipeUtilization*.csv"))
    if len(files) != 1:
        errors.append(f"Expected one PipeUtilization CSV, found {len(files)}. Check op.log.")
        return case
    path = files[0]
    case["pipe_source"] = str(path.relative_to(folder))
    basic = list(path.parent.glob("OpBasicInfo*.csv"))
    if len(basic) == 1:
        metadata = list(records(basic[0]))
        if len(metadata) != 1:
            errors.append("Expected exactly one operator in OpBasicInfo.")
            return case
        op = metadata[0]
        case["op_info"] = op
        name = op.get("op_name", "")
        if name and KERNEL not in name.lower():
            errors.append(f"Unexpected operator {name}. Refusing to attribute its metrics to MAGI.")
            return case
    else:
        warnings.append("Missing or ambiguous OpBasicInfo. Check the operator name in op.log.")
    try:
        case["cores"] = read_pipes(path)
    except ValueError as exc:
        errors.append(str(exc))
        return case
    expected = {(block, lane) for block in range(case["launch_aic"])
                for lane in ("cube0", "vector0", "vector1")}
    actual = {(c["block_id"], c["sub_block_id"]) for c in case["cores"] if c["pipe_pct"]}
    if not actual:
        errors.append("No per-block pipeline ratios. Check the PipeUtilization CSV headers.")
    elif expected != actual:
        warnings.append(f"Block coverage differs: {len(expected - actual)} missing, {len(actual - expected)} extra.")
    return case


def capture(folder, bench, row, split, timeline="off"):
    folder.mkdir(mode=0o700)
    app = [str(bench.resolve()), row["device"], "--magi-sp4-hp4" if split else "--magi-shared-full",
           "--magi-tokens", row["tokens"]]
    if row["routing"] == "random":
        app.append("--random-routing")

    def run(stage, command):
        print(f"Running {' '.join(command[:2])} ... {folder}/{stage}.log", flush=True)
        with (folder / (stage + ".log")).open("a") as log:
            print(shlex.join(command), file=log, flush=True)
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

    # The dedicated benchmark launches only the FFN kernel. No application-wide sampling.
    db = folder / "db"
    db.mkdir(mode=0o700)
    errors = []

    def run_op(stage, metric):
        out = folder / stage
        out.mkdir(mode=0o700)
        try:
            run(stage, ["msprof", "op", f"--aic-metrics={metric}",
                        f"--launch-skip-before-match={WARMUPS}", "--launch-count=1",
                        f"--output={out}", *app])
        except subprocess.CalledProcessError as exc:
            errors.append(f"msprof op {metric} returned {exc.returncode}. See {stage}.log.")

    run_op("op", "PipeUtilization")
    try:
        run("db", ["msprof", f"--output={db}", "--task-time=l1", "--ai-core=on",
                   "--aic-mode=task-based", "--aic-metrics=PipeUtilization",
                   "--application=" + shlex.join(app)])
        if not list(db.rglob("msprof*.db")):
            for prof in db.glob("PROF_*"):
                if prof.is_dir():
                    run("db", ["msprof", "--export=on", "--type=db", f"--output={prof}"])
    except subprocess.CalledProcessError as exc:
        errors.append(f"msprof DB capture/export returned {exc.returncode}. See db.log.")
    for stage, metric in TIMELINES.items():
        if timeline in (stage, "both"):
            run_op(stage, metric)
    return errors


def show(case):
    print(f"\n{case['folder']} | {case['tokens']} tokens | logical blocks")
    for db in case["databases"]:
        print(f"DB: {case['folder']}/{db['file']}")
    print(" Block   Lane      Time(us)    Cube%    Vec%   MTE1%   MTE2%   MTE3%    FIX% Scalar%")
    for c in case["cores"]:
        values = [c["time_us"]] + [c["pipe_pct"].get(k) for k in PIPES]
        print(f"{c['block_id']:6d}   {c['sub_block_id']:<10}" +
              "".join(f"{v:8.2f}" if v is not None else "       -" for v in values))
    for level in ("warnings", "errors"):
        for message in case[level]:
            print(f"{level}: {message}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--bench", type=Path, help="Run new captures. Omit to reparse.")
    parser.add_argument("--timeline", choices=["off", "both", *TIMELINES], default="pipe")
    args = parser.parse_args()
    with (args.results / "summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("No timing rows in summary.csv")
    output = args.results / "profile.json"
    report = {
        "schema_version": 2,
        "scope": "Independent baseline, msprof op counters, optional timelines and msprof task DB runs.",
        "core_identity": "Logical block_id + sub_block_id, not a physical core ID.",
        "pipe_pct": "Pipeline cycles / lane total cycles in percent. Pipelines overlap.",
        "cases": [],
    }
    for row in rows:
        split = row["shared_tokens"] != row["tokens"]
        if row["routing"] not in ("balanced", "random"):
            parser.error("Unknown routing in summary.csv")
        name = ("split" if split else "full") + "-" + row["routing"]
        folder = args.results / ("profile-" + name)
        if not args.bench and not (folder / "op").is_dir():
            parser.error(f"Missing {folder}/op. Expected a new msprof op capture.")
        print(f"Processing {folder}", flush=True)
        errors = capture(folder, args.bench, row, split, args.timeline) if args.bench else []
        case = parse_case(folder, row)
        case["errors"].extend(errors)
        report["cases"].append(case)
        show(case)
        temp = output.with_suffix(".json.tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(output)
    print(f"Saved {output}")
    for case in report["cases"]:
        for metric, info in case["timelines"].items():
            path = args.results / case["folder"] / info["file"]
            print(f"MindStudio Insight | {case['folder']} | {metric} | {info['events']} events | {path}")
    if any(c["errors"] for c in report["cases"]):
        sys.exit("Incomplete profile. See errors in profile.json and the per-case logs.")


if __name__ == "__main__":
    main()
