#!/usr/bin/env python3
"""Validate paired TopK measurements and write CPU accuracy/performance reports."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


ARMS = ("baseline", "candidate")
CASE_FIELDS = ("q", "history", "top_k", "layout", "pattern", "return_values", "seed")
INTEGER_FIELDS = ("q", "history", "top_k", "return_values", "seed")
STATE_FIELDS = ("npu", "visible_min", "visible_max", "visible_sum", "eligible_rows")
ERROR_FIELDS = ("rank_error_rows", "structure_error_rows", "nan_error_rows", "value_error_rows")
CHECK_FIELDS = (*ERROR_FIELDS, "stable_tie_id_rows", "first_error_row")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header in {path}")
        return list(reader)


def normalize_case(row):
    result = {field: row[field] for field in CASE_FIELDS}
    for field in INTEGER_FIELDS:
        result[field] = int(result[field])
    if result["layout"] not in ("uniform", "causal", "mixed"):
        raise ValueError(f"Unknown layout {result['layout']}")
    if result["return_values"] not in (0, 1):
        raise ValueError("return_values must be 0 or 1")
    if min(result[field] for field in ("q", "history", "top_k")) <= 0:
        raise ValueError("q, history and top_k must be positive")
    return result


def read_inputs(cases_path, raw_paths, allow_incomplete):
    cases = {}
    for row in read_csv(cases_path):
        case_id = int(row["case"])
        if case_id in cases:
            raise ValueError(f"Duplicate case {case_id} in manifest")
        cases[case_id] = {"case": case_id, **normalize_case(row), "shard": int(row["shard"])}
    if not cases:
        raise ValueError("Case manifest is empty")

    measurements = defaultdict(lambda: defaultdict(dict))
    for path in raw_paths:
        for row in read_csv(path):
            case_id = int(row["case"])
            if case_id not in cases:
                raise ValueError(f"Unknown measured case {case_id} in {path}")
            expected = {field: cases[case_id][field] for field in CASE_FIELDS}
            if normalize_case(row) != expected:
                raise ValueError(f"Case metadata mismatch for {case_id} in {path}")
            arm, round_id = row["arm"], int(row["round"])
            if arm not in ARMS or round_id not in (1, 2, 3):
                raise ValueError(f"Invalid arm/round for case {case_id} in {path}")
            if round_id in measurements[case_id][arm]:
                raise ValueError(f"Duplicate arm/round for case {case_id}, {arm}, {round_id}")
            record = {field: int(row[field]) for field in (*STATE_FIELDS, *CHECK_FIELDS)}
            for field in ("p50_us", "p95_us"):
                record[field] = float(row[field])
                if not math.isfinite(record[field]) or record[field] <= 0:
                    raise ValueError(f"Invalid {field} for case {case_id}, {arm}, {round_id}")
            if record["p95_us"] < record["p50_us"]:
                raise ValueError(f"P95 below P50 for case {case_id}, {arm}, {round_id}")
            for field in (*ERROR_FIELDS, "stable_tie_id_rows"):
                if not 0 <= record[field] <= cases[case_id]["q"]:
                    raise ValueError(f"Invalid {field} for case {case_id}, {arm}")
            if not 0 <= record["eligible_rows"] <= cases[case_id]["q"]:
                raise ValueError(f"Invalid eligible_rows for case {case_id}")
            if not 0 <= record["visible_min"] <= record["visible_max"] <= cases[case_id]["history"]:
                raise ValueError(f"Invalid visible range for case {case_id}")
            if not cases[case_id]["q"] * record["visible_min"] <= record["visible_sum"] <= cases[case_id]["q"] * record["visible_max"]:
                raise ValueError(f"Invalid visible_sum for case {case_id}")
            measurements[case_id][arm][round_id] = record

    complete, incomplete = [], []
    for case_id, metadata in sorted(cases.items()):
        arms = measurements.get(case_id, {})
        if any(set(arms.get(arm, {})) != {1, 2, 3} for arm in ARMS):
            incomplete.append(case_id)
            continue
        all_records = [arms[arm][round_id] for arm in ARMS for round_id in (1, 2, 3)]
        for field in STATE_FIELDS:
            if len({record[field] for record in all_records}) != 1:
                raise ValueError(f"Inconsistent {field} across rounds/arms for case {case_id}")
        result = {**metadata, **{field: all_records[0][field] for field in STATE_FIELDS}}
        for arm in ARMS:
            records = list(arms[arm].values())
            for field in CHECK_FIELDS:
                if len({record[field] for record in records}) != 1:
                    raise ValueError(f"Inconsistent CPU check for case {case_id}, {arm}, {field}")
                result[f"{arm}_{field}"] = records[0][field]
            for percentile in ("p50", "p95"):
                result[f"{arm}_{percentile}_us"] = median(record[f"{percentile}_us"] for record in records)
                result[f"{arm}_{percentile}_round_min_us"] = min(record[f"{percentile}_us"] for record in records)
                result[f"{arm}_{percentile}_round_max_us"] = max(record[f"{percentile}_us"] for record in records)
        for percentile in ("p50", "p95"):
            base, candidate = (result[f"{arm}_{percentile}_us"] for arm in ARMS)
            result[f"{percentile}_saved_us"] = base - candidate
            result[f"{percentile}_reduction_pct"] = (1 - candidate / base) * 100
            result[f"{percentile}_speedup"] = base / candidate
        result["eligible_fraction"] = result["eligible_rows"] / result["q"]
        complete.append(result)
    if incomplete and not allow_incomplete:
        raise ValueError(f"Incomplete measurements for {len(incomplete)} cases. First IDs {incomplete[:20]}")
    if not complete:
        raise ValueError("No fully measured cases")
    return cases, complete, incomplete


def history_band(history):
    limits = ((4096, "up_to_4096"), (12288, "4097_to_12288"), (16384, "12289_to_16384"),
              (65536, "16385_to_65536"), (262144, "65537_to_262144"),
              (1048576, "262145_to_1048576"))
    return next((label for limit, label in limits if history <= limit), "above_1048576")


def eligibility_band(row):
    if row["eligible_rows"] == 0:
        return "none"
    return "all" if row["eligible_rows"] == row["q"] else "partial"


def stats(rows):
    out = {"cases": len(rows), "rows_per_implementation": sum(row["q"] for row in rows)}
    for percentile in ("p50", "p95"):
        reductions = [row[f"{percentile}_reduction_pct"] for row in rows]
        saved = [row[f"{percentile}_saved_us"] for row in rows]
        out[percentile] = {
            "candidate_faster_cases": sum(value > 0 for value in saved),
            "candidate_equal_cases": sum(value == 0 for value in saved),
            "candidate_slower_cases": sum(value < 0 for value in saved),
            "slower_by_more_than_5_us_cases": sum(value < -5 for value in saved),
            "median_reduction_pct": median(reductions),
            "minimum_reduction_pct": min(reductions),
            "maximum_reduction_pct": max(reductions),
            "geometric_mean_speedup": math.exp(sum(math.log(row[f"{percentile}_speedup"]) for row in rows) / len(rows)),
            "median_saved_us": median(saved),
        }
    out["cpu_accuracy"] = {}
    for arm in ARMS:
        accuracy = {field: sum(row[f"{arm}_{field}"] for row in rows) for field in (*ERROR_FIELDS, "stable_tie_id_rows")}
        accuracy["cases_with_errors"] = sum(any(row[f"{arm}_{field}"] for field in ERROR_FIELDS) for row in rows)
        out["cpu_accuracy"][arm] = accuracy
    return out


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(cases, rows, incomplete, directory):
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "performance-summary.csv", rows)
    summary = {
        "planned_cases": len(cases), "complete_cases": len(rows), "incomplete_cases": incomplete,
        "rounds_per_arm_per_case": 3, "timed_case_arm_rounds": len(rows) * 6,
        "timing_statistic": "Median of the three per-round P50 and P95 values for each arm",
        "accuracy_statistic": "CPU error counters counted once per case and arm",
        "overall": stats(rows),
        "coverage": {field: sorted({row[field] for row in rows}) for field in CASE_FIELDS},
        "groups": {},
    }
    groups = {
        "distribution": lambda row: row["pattern"], "layout": lambda row: row["layout"],
        "batch_rows": lambda row: str(row["q"]), "top_k": lambda row: str(row["top_k"]),
        "output_mode": lambda row: "values_and_ids" if row["return_values"] else "ids_only",
        "history_band": lambda row: history_band(row["history"]),
        "eligible_rows": eligibility_band,
    }
    coverage_rows = []
    for dimension, key in groups.items():
        buckets = defaultdict(list)
        for row in rows:
            buckets[key(row)].append(row)
        summary["groups"][dimension] = {}
        for label, values in sorted(buckets.items()):
            bucket = stats(values)
            summary["groups"][dimension][label] = bucket
            coverage_rows.append({"dimension": dimension, "value": label, "cases": len(values),
                                  "rows_per_implementation": bucket["rows_per_implementation"],
                                  "p50_candidate_faster_cases": bucket["p50"]["candidate_faster_cases"],
                                  "p50_median_reduction_pct": bucket["p50"]["median_reduction_pct"],
                                  "p95_candidate_faster_cases": bucket["p95"]["candidate_faster_cases"],
                                  "p95_median_reduction_pct": bucket["p95"]["median_reduction_pct"]})
    write_csv(directory / "coverage-summary.csv", coverage_rows)
    summary["cases_with_cpu_errors"] = [row["case"] for row in rows
        if any(row[f"{arm}_{field}"] for arm in ARMS for field in ERROR_FIELDS)]
    for percentile in ("p50", "p95"):
        summary[f"worst_{percentile}_regressions"] = [
            {key: row[key] for key in ("case", *CASE_FIELDS, "npu", f"baseline_{percentile}_us",
                                      f"candidate_{percentile}_us", f"{percentile}_reduction_pct")}
            for row in sorted(rows, key=lambda row: row[f"{percentile}_reduction_pct"])[:20]]
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    overall = summary["overall"]
    lines = [f"Measured {len(rows):,} of {len(cases):,} planned cases, with three rounds for each implementation.", "",
             "Each case compares the DeepSelect baseline with the candidate on the same NPU using identical FP32 input. The table uses the median of per-round P50 and P95. Positive reduction means lower candidate latency.", "",
             "| Metric | Candidate faster | Candidate slower | Median reduction | Geometric mean speedup | Slower by more than 5 µs |",
             "|---|---:|---:|---:|---:|---:|"]
    for percentile in ("p50", "p95"):
        item = overall[percentile]
        lines.append(f"| {percentile.upper()} | {item['candidate_faster_cases']} | {item['candidate_slower_cases']} | {item['median_reduction_pct']:+.3f}% | {item['geometric_mean_speedup']:.4f}× | {item['slower_by_more_than_5_us_cases']} |")
    lines.extend(["", f"The CPU oracle checked {overall['rows_per_implementation']:,} rows per implementation. Error counters are counted once per case and implementation.", "",
                  "| Implementation | Rank error rows | Structure error rows | NaN error rows | Value error rows | Same-score ID differences |",
                  "|---|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        accuracy = overall["cpu_accuracy"][arm]
        lines.append("| " + " | ".join([arm, *[str(accuracy[field]) for field in (*ERROR_FIELDS, "stable_tie_id_rows")]]) + " |")
    lines.extend(["", "Same-score ID differences use a CPU reference that prefers lower IDs when scores compare equal. They are reported separately from incorrect selected score sets. Value checks apply when value output is requested.", "",
                  "| Distribution | Cases | P50 faster | Median P50 reduction | P95 faster | Median P95 reduction |",
                  "|---|---:|---:|---:|---:|---:|"])
    for label, item in summary["groups"]["distribution"].items():
        lines.append(f"| {label} | {item['cases']} | {item['p50']['candidate_faster_cases']} | {item['p50']['median_reduction_pct']:+.3f}% | {item['p95']['candidate_faster_cases']} | {item['p95']['median_reduction_pct']:+.3f}% |")
    lines.extend(["", "| Candidate path eligibility | Cases | P50 faster | Median P50 reduction | P95 faster | Median P95 reduction |",
                  "|---|---:|---:|---:|---:|---:|"])
    for label, item in summary["groups"]["eligible_rows"].items():
        lines.append(f"| {label} | {item['cases']} | {item['p50']['candidate_faster_cases']} | {item['p50']['median_reduction_pct']:+.3f}% | {item['p95']['candidate_faster_cases']} | {item['p95']['median_reduction_pct']:+.3f}% |")
    lines.extend(["", "The full per-case measurements are in [performance-summary.csv](performance-summary.csv). Coverage by Q, K, layout, history band and output mode is in [coverage-summary.csv](coverage-summary.csv). The structured report records the worst P50 and P95 regressions in [summary.json](summary.json)."])
    if incomplete:
        lines.extend(["", f"This is an interim report with {len(incomplete):,} incomplete cases. Incomplete case IDs are recorded in summary.json."])
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path(__file__).resolve().parent / "cases.csv")
    parser.add_argument("--raw", type=Path, nargs="+", help="Explicit shard CSV paths")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--allow-incomplete", action="store_true", help="Write a clearly marked interim report")
    args = parser.parse_args()
    raw_paths = args.raw if args.raw else sorted(args.cases.parent.glob("shard-*.csv"))
    if args.allow_incomplete:
        raw_paths = [path for path in raw_paths if path.stat().st_size > 0]
    if not raw_paths:
        raise ValueError("No shard CSV files found")
    cases, rows, incomplete = read_inputs(args.cases, raw_paths, args.allow_incomplete)
    summary = report(cases, rows, incomplete, args.output_dir)
    print(json.dumps({"complete_cases": len(rows), "planned_cases": len(cases),
                      "incomplete_cases": len(incomplete),
                      "cpu_error_cases": len(summary["cases_with_cpu_errors"]),
                      "p50_candidate_faster_cases": summary["overall"]["p50"]["candidate_faster_cases"],
                      "p95_candidate_faster_cases": summary["overall"]["p95"]["candidate_faster_cases"]}))


if __name__ == "__main__":
    main()
