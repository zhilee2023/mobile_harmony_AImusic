#!/usr/bin/env python3
"""Validate and summarize Lite97 Qwen3 projection probe phone reports."""
import json
import math
import statistics
import sys

# From tools/kirin_lite97.py: (op, K, N)
OPS = (
    ("qkv", 1024, 4096),
    ("out", 2048, 1024),
    ("gateup", 1024, 6144),
    ("down", 3072, 1024),
)
MS = (1, 64)
EXPECTED = {f"{op}-m{m}": (op, k, n, m) for op, k, n in OPS for m in MS}
TIMING_KEYS = ("inputSeconds", "runSyncSeconds", "outputSeconds", "totalSeconds")


def _finite_positive(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def analyze(report):
    """Return (rows, errors) for a decoded probe report."""
    errors = []
    rows = []
    if not isinstance(report, dict):
        return rows, ["report root is not a JSON object"]
    cases = report.get("cases")
    if not isinstance(cases, list):
        return rows, ["missing or non-array 'cases'"]

    by_id = {}
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            errors.append(f"case[{index}]: not an object")
            continue
        case_id = case.get("id")
        if not isinstance(case_id, str):
            errors.append(f"case[{index}]: missing string 'id'")
            continue
        if case_id not in EXPECTED:
            errors.append(f"{case_id}: unexpected case")
            continue
        if case_id in by_id:
            errors.append(f"{case_id}: duplicate case")
            continue
        by_id[case_id] = case

    for case_id, (op, k, n, m) in EXPECTED.items():
        case = by_id.get(case_id)
        if case is None:
            errors.append(f"{case_id}: missing case")
            continue
        case_errors = []
        if case.get("success") is not True:
            case_errors.append("success is not true")
        rel = case.get("relativeL2")
        if not _finite_number(rel):
            case_errors.append("relativeL2 is not finite")
        elif rel < 0 or rel > 0.01:
            case_errors.append(f"relativeL2 {rel} exceeds 0.01")
        runs = case.get("runs")
        if not isinstance(runs, list):
            case_errors.append("missing or non-array 'runs'")
        else:
            warm = [r for r in runs if isinstance(r, dict) and r.get("mode") == "warm"]
            if len(warm) != 3:
                case_errors.append(f"expected 3 warm runs, found {len(warm)}")
            for run_index, run in enumerate(warm):
                if not isinstance(run, dict):
                    case_errors.append(f"warm run {run_index} is not an object")
                    continue
                for key in TIMING_KEYS:
                    if not _finite_positive(run.get(key)):
                        case_errors.append(
                            f"warm run {run_index}: non-positive or invalid '{key}'"
                        )
        if case_errors:
            for message in case_errors:
                errors.append(f"{case_id}: {message}")
            continue

        median_s = statistics.median(r["runSyncSeconds"] for r in runs if r.get("mode") == "warm")
        weight_gb = 2 * k * n / 1e9  # logical FP16 weight bytes, not DRAM traffic
        weight_gbps = weight_gb / median_s
        gflops = (2 * m * k * n) / median_s / 1e9
        rows.append((case_id, median_s * 1000.0, float(rel), weight_gbps, gflops))

    return rows, errors


def main(argv):
    if len(argv) != 2:
        print("usage: lite97_analyze.py <phone-report.json>", file=sys.stderr)
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            report = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        print(f"error: cannot read report: {error}", file=sys.stderr)
        return 1

    rows, errors = analyze(report)
    if rows:
        print(f"{'case':<12} {'median_ms':>10} {'rel_l2':>9} {'fp16_GB/s':>10} {'GFLOPS':>10}")
        for case_id, median_ms, rel, weight_gbps, gflops in rows:
            print(
                f"{case_id:<12} {median_ms:10.4f} {rel:9.6f} "
                f"{weight_gbps:10.3f} {gflops:10.3f}"
            )
    for message in errors:
        print(f"invalid: {message}", file=sys.stderr)
    if errors:
        print(f"error: {len(errors)} validation problem(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
