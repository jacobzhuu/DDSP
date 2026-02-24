#!/usr/bin/env python3
import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path


NUM_RE = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
REC_RE = re.compile(rf"Recall 10:({NUM_RE})\s*\|\s*NDCG 10:({NUM_RE})")
ATK_RE = re.compile(rf"Attack Recall 10:({NUM_RE})\s*\|\s*Attack NDCG 10:({NUM_RE})")
FINAL_REC_RE = re.compile(
    rf"Recommendation performance:\s*\[\s*'Recall 10:({NUM_RE})'\s*,\s*'NDCG 10:({NUM_RE})'\s*\]"
)
FINAL_ATK_RE = re.compile(
    rf"Attack performance:\s*\[\s*'Attack Recall 10:({NUM_RE})'\s*,\s*'Attack NDCG 10:({NUM_RE})'\s*\]"
)
LOG_NAME_RE = re.compile(r"^(beauty|sports|toys)_(SASRec|CL4SRec)_(greedy|beam)_seed(\d+)\.log$")

DATASET_FULL_NAME = {
    "beauty": "amazon-beauty",
    "sports": "amazon-Sports_and_Outdoors",
    "toys": "amazon-Toys_and_Games",
}


def parse_log_metrics(log_path: Path):
    rec = None
    atk = None
    final_rec = None
    final_atk = None
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            final_rec_match = FINAL_REC_RE.search(line)
            if final_rec_match:
                final_rec = (float(final_rec_match.group(1)), float(final_rec_match.group(2)))
            final_atk_match = FINAL_ATK_RE.search(line)
            if final_atk_match:
                final_atk = (float(final_atk_match.group(1)), float(final_atk_match.group(2)))

            rec_match = REC_RE.search(line)
            if rec_match:
                rec = (float(rec_match.group(1)), float(rec_match.group(2)))
            atk_match = ATK_RE.search(line)
            if atk_match:
                atk = (float(atk_match.group(1)), float(atk_match.group(2)))

    # Prefer the final "Testing/Evaluating" lines when available.
    if final_rec is not None and final_atk is not None:
        return final_rec, final_atk, "final_test"
    if rec is not None and atk is not None:
        return rec, atk, "fallback_last_inline"
    return rec, atk, "missing"


def mean_std(values):
    if len(values) == 0:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def main():
    parser = argparse.ArgumentParser(description="Summarize paper reproduction logs.")
    parser.add_argument("--run-dir", required=True, help="Run directory produced by scripts/run_paper_repro.sh")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    log_dir = run_dir / "logs"
    result_dir = run_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    if not log_dir.exists():
        raise FileNotFoundError(f"Log directory not found: {log_dir}")

    per_run_rows = []
    missing_metrics_logs = []

    for log_path in sorted(log_dir.glob("*.log")):
        name_match = LOG_NAME_RE.match(log_path.name)
        if not name_match:
            continue
        ds_alias, victim, generator, seed = name_match.groups()
        rec, atk, metric_source = parse_log_metrics(log_path)
        if rec is None or atk is None:
            missing_metrics_logs.append(str(log_path))
            per_run_rows.append({
                "dataset": DATASET_FULL_NAME[ds_alias],
                "dataset_alias": ds_alias,
                "victim": victim,
                "generator": generator,
                "seed": int(seed),
                "recall10": "",
                "ndcg10": "",
                "attack_recall10": "",
                "attack_ndcg10": "",
                "metric_source": metric_source,
                "log_path": str(log_path),
                "status": "missing_metrics",
            })
            continue
        per_run_rows.append({
            "dataset": DATASET_FULL_NAME[ds_alias],
            "dataset_alias": ds_alias,
            "victim": victim,
            "generator": generator,
            "seed": int(seed),
            "recall10": rec[0],
            "ndcg10": rec[1],
            "attack_recall10": atk[0],
            "attack_ndcg10": atk[1],
            "metric_source": metric_source,
            "log_path": str(log_path),
            "status": "ok",
        })

    per_run_csv = result_dir / "per_run_metrics.csv"
    with per_run_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "dataset_alias",
                "victim",
                "generator",
                "seed",
                "recall10",
                "ndcg10",
                "attack_recall10",
                "attack_ndcg10",
                "metric_source",
                "log_path",
                "status",
            ],
        )
        writer.writeheader()
        for row in per_run_rows:
            writer.writerow(row)

    grouped = defaultdict(list)
    for row in per_run_rows:
        if row["status"] != "ok":
            continue
        key = (row["dataset"], row["victim"], row["generator"])
        grouped[key].append(row)

    mean_std_csv = result_dir / "mean_std_metrics.csv"
    with mean_std_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset",
            "victim",
            "generator",
            "n_runs",
            "recall10_mean",
            "recall10_std",
            "ndcg10_mean",
            "ndcg10_std",
            "attack_recall10_mean",
            "attack_recall10_std",
            "attack_ndcg10_mean",
            "attack_ndcg10_std",
        ])

        for key in sorted(grouped.keys()):
            ds, victim, generator = key
            rows = grouped[key]
            rec_vals = [float(r["recall10"]) for r in rows]
            ndcg_vals = [float(r["ndcg10"]) for r in rows]
            atk_rec_vals = [float(r["attack_recall10"]) for r in rows]
            atk_ndcg_vals = [float(r["attack_ndcg10"]) for r in rows]

            rec_mean, rec_std = mean_std(rec_vals)
            ndcg_mean, ndcg_std = mean_std(ndcg_vals)
            atk_rec_mean, atk_rec_std = mean_std(atk_rec_vals)
            atk_ndcg_mean, atk_ndcg_std = mean_std(atk_ndcg_vals)

            writer.writerow([
                ds,
                victim,
                generator,
                len(rows),
                f"{rec_mean:.6f}",
                f"{rec_std:.6f}",
                f"{ndcg_mean:.6f}",
                f"{ndcg_std:.6f}",
                f"{atk_rec_mean:.6f}",
                f"{atk_rec_std:.6f}",
                f"{atk_ndcg_mean:.6f}",
                f"{atk_ndcg_std:.6f}",
            ])

    summary_txt = result_dir / "summary.txt"
    with summary_txt.open("w", encoding="utf-8") as f:
        f.write(f"Run directory: {run_dir}\n")
        f.write(f"Per-run metrics: {per_run_csv}\n")
        f.write(f"Mean/std metrics: {mean_std_csv}\n")
        f.write("\n")
        if missing_metrics_logs:
            f.write("Logs with missing metrics:\n")
            for log in missing_metrics_logs:
                f.write(f"- {log}\n")
            f.write("\n")
        f.write("Completed grouped settings:\n")
        for key in sorted(grouped.keys()):
            f.write(f"- {key[0]} | {key[1]} | {key[2]} | n={len(grouped[key])}\n")

    print(f"Saved per-run metrics to: {per_run_csv}")
    print(f"Saved mean/std metrics to: {mean_std_csv}")
    print(f"Saved summary text to: {summary_txt}")

    if missing_metrics_logs:
        print("WARNING: Some logs are missing final metrics. See summary.txt for details.")


if __name__ == "__main__":
    main()
