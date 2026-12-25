"""Capture one msprof session per MAGI case or reparse a saved results directory."""
import argparse
import csv
import json
import math
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path


def number(value):
    try:
        value = float(str(value).strip().rstrip("%"))
        return value if math.isfinite(value) else None
    except ValueError:
        return None


def core_id(label):
    match = re.fullmatch(r"(?:(?:ai[cv]|core)[ _-]*)?(\d+)", str(label).strip(), re.I)
    return int(match[1]) if match else None


def read_pipes(path):
    """Keep hardware IDs, never substitute msprof's Average row."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            fields = {k.strip().lower().replace(" ", "_"): v for k, v in row.items() if k}
            idx = core_id(fields.get("core_id", fields.get("coreid")))
            if idx is None:
                continue
            ratios = {}
            for name, raw in fields.items():
                name = re.sub(r"^ai[cv]_", "", name)
                if name.endswith("_ratio"):
                    value = number(raw)
                    if value is not None:
                        ratios[name[:-6]] = round(value * (1 if "%" in str(raw) else 100), 5)
            if ratios:
                yield idx, ratios


def read_busy(path):
    """AIC counter events are percentages, unlike the CSV pipeline ratios."""
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    events = data.get("traceEvents", []) if isinstance(data, dict) else data
    tracks = {e.get("pid") for e in events if isinstance(e, dict) and e.get("name") == "process_name"
              and (e.get("args") or {}).get("name") == "AI Core Utilization"}
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "C":
            continue
        if tracks and event.get("pid") not in tracks:
            continue
        if not re.fullmatch(r"Core\s*\d+", str(event.get("name")), re.I):
            continue
        idx = core_id(event.get("name"))
        for key, raw in (event.get("args") or {}).items():
            if key.lower().replace(" ", "") == "utilization(%)":
                value = number(raw)
                if value is not None:
                    yield idx, {"ts_us": event.get("ts"), "busy_pct": value}


def parse_case(folder, row):
    cores = {}
    warnings = []

    def core(kind, idx):
        return cores.setdefault((kind, idx), {"type": kind, "id": idx, "pipe_pct": {},
                                              "busy_pct": None, "samples": []})

    sources = []
    for kind, pattern in (("AIC", "ai_core_utilization*.csv"), ("AIV", "ai_vector_core_utilization*.csv")):
        for path in sorted(folder.rglob(pattern)):
            sources.append(str(path.relative_to(folder)))
            for idx, pipes in read_pipes(path):
                item = core(kind, idx)
                if item["pipe_pct"]:
                    raise ValueError(f"Duplicate {kind} {idx} in {path}. Use one capture per case.")
                item["pipe_pct"] = pipes
    for path in sorted(folder.rglob("msprof*.json")):
        try:
            for idx, sample in read_busy(path):
                core("AIC", idx)["samples"].append(sample)
        except (ValueError, TypeError) as exc:
            warnings.append(f"Cannot read {path.name}: {exc}")
            continue
        sources.append(str(path.relative_to(folder)))
    for item in cores.values():
        if item["samples"]:
            item["busy_pct"] = round(statistics.mean(s["busy_pct"] for s in item["samples"]), 4)
    if not any(c["samples"] for c in cores.values()):
        warnings.append("No AIC busy timeline. Pipeline percentages are not busy time.")
    for kind, expected in (("AIC", int(row["aic"])), ("AIV", 2 * int(row["aic"]))):
        count = sum(1 for c in cores.values() if c["type"] == kind and c["pipe_pct"])
        if count != expected:
            warnings.append(f"Found {count} {kind} pipe rows for {expected} launched blocks. Check coverage.")
    return {
        "device": int(row["device"]), "tokens": int(row["tokens"]), "heads": 3,
        "shared_tokens": int(row["shared_tokens"]), "routing": row["routing"],
        "launch_aic": int(row["aic"]),
        "baseline_ms": {label: float(row[key]) for label, key in
                        (("avg", "mean_ms"), ("p50", "median_ms"), ("p90", "p90_ms"))},
        "folder": folder.name, "sources": sources, "warnings": warnings,
        "cores": [cores[k] for k in sorted(cores)],
    }


def capture(folder, bench, row, split):
    folder.mkdir(parents=True)
    app = [str(bench.resolve()), row["device"], "--magi-sp4-hp4" if split else "--magi-shared-full",
           "--magi-tokens", row["tokens"]]
    if row["routing"] == "random":
        app.append("--random-routing")
    command = ["msprof", f"--output={folder}", "--task-time=l1", "--ai-core=on",
               "--aic-mode=sample-based", "--aic-freq=100", "--aic-metrics=PipeUtilization",
               "--application=" + shlex.join(app)]
    with (folder / "msprof.log").open("w") as log:
        def run(args):
            print(shlex.join(args), file=log, flush=True)
            subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
        run(command)
        if not list(folder.rglob("ai_core_utilization*.csv")):
            for prof in folder.glob("PROF_*"):
                if prof.is_dir():
                    run(["msprof", "--export=on", "--type=text", f"--output={prof}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--bench", type=Path, help="Run a fresh capture. Omit to reparse.")
    args = parser.parse_args()
    with (args.results / "summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("No timing rows in summary.csv")
    output = args.results / "profile.json"
    report = {"schema_version": 1, "sampling_hz": 100,
              "scope": "Separate whole-process samples including setup and warmup. Baseline latency excludes profiling.",
              "busy_pct": "Mean of AIC timeline samples. Null when unavailable.",
              "pipe_pct": "Instruction cycles / total cycles in percent. Pipelines may overlap.",
              "cases": []}
    failed = False
    for row in rows:
        split = row["shared_tokens"] != row["tokens"]
        name = ("split" if split else "full") + "-" + row["routing"]
        folder = args.results / ("profile-" + name)
        if args.bench:
            print(f"Profiling {name} ... {folder}/msprof.log", flush=True)
            try:
                capture(folder, args.bench, row, split)
            except subprocess.CalledProcessError as exc:
                sys.exit(f"msprof failed ({exc.returncode}). See {folder}/msprof.log")
        case = parse_case(folder, row)
        report["cases"].append(case)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"\n{name} | {row['tokens']} tokens | sampled percentages")
        print(" Core      Busy     MAC     Vec    MTE1    MTE2    MTE3     FIX  Scalar")
        for c in case["cores"]:
            values = [c["busy_pct"]] + [c["pipe_pct"].get(k) for k in
                                         ("mac", "vec", "mte1", "mte2", "mte3", "fixpipe", "scalar")]
            print(f"{c['type']}{c['id']:3d} " + "".join(f"{v:8.2f}" if v is not None else "       -" for v in values))
        for warning in case["warnings"]:
            print(f"Warning: {warning}", file=sys.stderr)
        failed |= not case["cores"]
    print(f"Saved {output}")
    if failed:
        sys.exit("Missing per-core data. Inspect the msprof logs and raw exports before using this report.")


if __name__ == "__main__":
    main()
