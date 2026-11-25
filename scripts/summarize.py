#!/usr/bin/env python3
"""Dataset-agnostic and backbone-aware summary aggregator for completed MTDA runs."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def mean_std(values):
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else None)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _extract_run_meta(run):
    cfg = run.get("config", {})
    dataset = run.get("dataset") or cfg.get("dataset") or "officehome"
    backbone = run.get("backbone") or cfg.get("backbone") or "RN50"
    method = run.get("method") or cfg.get("method") or cfg.get("variant")
    source = run.get("source") or cfg.get("source")
    seed = cfg.get("seed", run.get("seed", 42))
    return dataset, backbone, method, source, seed


def summarize(runs_dir, output_dir, dataset_filter=None, backbone_filter=None):
    runs_dir, output_dir = Path(runs_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_runs = [json.loads(p.read_text()) for p in sorted(runs_dir.rglob("metrics.json"))]

    groups = {}
    for run in raw_runs:
        dataset, backbone, method, source, seed = _extract_run_meta(run)
        if dataset_filter and dataset != dataset_filter:
            continue
        if backbone_filter and backbone != backbone_filter:
            continue
        groups.setdefault((dataset, backbone), []).append((method, source, seed, run))

    summaries = {}
    for (dataset, backbone), items in sorted(groups.items()):
        group_dir = output_dir / dataset / backbone.replace("/", "_").replace("@", "_")
        group_dir.mkdir(parents=True, exist_ok=True)
        methods = sorted({m for m, _, _, _ in items})
        sources = sorted({s for _, s, _, _ in items})
        seeds = sorted({seed for _, _, seed, _ in items})

        scores = {}
        inferred_zs = {}
        tasks_set = set()
        resources = []
        for method, source, seed, run in items:
            for target, metric in run["targets"].items():
                key = (seed, source, target, method)
                if key in scores:
                    raise ValueError(f"duplicate task result: {key}")
                scores[key] = 100.0 * metric["accuracy"]
                tasks_set.add((source, target))
                if "zero_shot" in metric and method != "zero_shot":
                    zs_key = (seed, source, target, "zero_shot")
                    inferred_zs.setdefault(zs_key, 100.0 * metric["zero_shot"])
            resources.append({
                "dataset": dataset,
                "backbone": backbone,
                "method": method,
                "source": source,
                "seed": seed,
                "training_seconds": run.get("training_seconds", 0.0),
                "peak_memory_bytes": run.get("peak_memory_bytes", 0),
            })
        for zs_key, zs_val in inferred_zs.items():
            scores.setdefault(zs_key, zs_val)

        all_methods = (["zero_shot", *[m for m in methods if m != "zero_shot"]]
                       if any(k[3] == "zero_shot" for k in scores) else methods)
        tasks = sorted(tasks_set)
        per_seed_rows = []
        for seed in seeds:
            for source, target in tasks:
                row = {"dataset": dataset, "backbone": backbone, "seed": seed, "source": source, "target": target}
                for m in all_methods:
                    row[m] = scores.get((seed, source, target, m))
                per_seed_rows.append(row)

        task_rows = []
        for source, target in tasks:
            row = {"dataset": dataset, "backbone": backbone, "source": source, "target": target}
            subset = [r for r in per_seed_rows if r["source"] == source and r["target"] == target]
            for m in all_methods:
                vals = [r[m] for r in subset if r[m] is not None]
                row[m], row[f"{m}_std"] = mean_std(vals)
                row[f"{m}_seeds"] = len(vals)
            task_rows.append(row)

        macro_rows = []
        for src in (*sources, "All"):
            row = {"dataset": dataset, "backbone": backbone, "source": src}
            for m in all_methods:
                seed_macros = []
                for seed in seeds:
                    subset = [r for r in per_seed_rows if r["seed"] == seed and (src == "All" or r["source"] == src)]
                    if subset and all(r[m] is not None for r in subset):
                        seed_macros.append(statistics.mean(r[m] for r in subset))
                row[m], row[f"{m}_std"] = mean_std(seed_macros)
                row[f"{m}_complete_seeds"] = len(seed_macros)
            macro_rows.append(row)

        write_csv(group_dir / "per_seed.csv", per_seed_rows)
        write_csv(group_dir / "tasks.csv", task_rows)
        write_csv(group_dir / "macro_summary.csv", macro_rows)
        write_csv(group_dir / "resources.csv", resources)

        # Write Markdown summary
        lines = [
            f"# MTDA Summary: {dataset} ({backbone})",
            "",
            f"Completed runs: **{len(items)}**, Seeds: `{seeds}`, Tasks: `{len(tasks)}`.",
            "",
            "## Source & Overall Macro Accuracy (%)",
            "",
            "| Source | " + " | ".join(all_methods) + " |",
            "|---|" + "|".join(["---:"] * len(all_methods)) + "|",
        ]
        for row in macro_rows:
            cells = []
            for m in all_methods:
                v, s = row[m], row[f"{m}_std"]
                if v is None:
                    cells.append("pending")
                elif s is not None:
                    cells.append(f"{v:.2f} ± {s:.2f}")
                else:
                    cells.append(f"{v:.2f}")
            lines.append(f"| {row['source']} | " + " | ".join(cells) + " |")
        (group_dir / "report.md").write_text("\n".join(lines) + "\n")

        summaries[(dataset, backbone)] = {
            "tasks": task_rows,
            "macro": macro_rows,
            "per_seed": per_seed_rows,
            "report": str(group_dir / "report.md"),
        }
    return summaries


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs-dir", default="runs")
    cli.add_argument("--output-dir", default="reports/summary")
    cli.add_argument("--dataset")
    cli.add_argument("--backbone")
    args = cli.parse_args()
    result = summarize(args.runs_dir, args.output_dir, args.dataset, args.backbone)
    print(json.dumps({f"{k[0]}/{k[1]}": v["report"] for k, v in result.items()}, indent=2))


if __name__ == "__main__":
    main()
