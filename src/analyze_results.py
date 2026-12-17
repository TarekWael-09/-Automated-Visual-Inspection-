"""Aggregate per-seed runs and perform paired image-level bootstrap comparisons."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from .metrics import paired_bootstrap_delta

NUMERIC_METRICS = ["image_auroc", "pixel_auroc", "aupro", "image_precision", "image_recall", "image_f1",
                   "pixel_precision", "pixel_recall", "pixel_f1", "inference_ms_per_image", "process_rss_mb_after_inference"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True, help="Per-seed metrics/seed_results.csv files")
    p.add_argument("--scores-root", required=True, help="Folder containing scores/<category>/*.npz")
    p.add_argument("--output-dir", default="results/analysis")
    args = p.parse_args()
    frames = [pd.read_csv(x) for x in args.inputs]
    data = pd.concat(frames, ignore_index=True)
    for metric in NUMERIC_METRICS:
        if metric in data:
            data[metric] = pd.to_numeric(data[metric], errors="coerce")
    summary = data.groupby(["category", "method"], dropna=False)[[m for m in NUMERIC_METRICS if m in data]].agg(["mean", "std", "count"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    macro_rows = []
    for method, subset in summary.groupby("method"):
        row = {"category": "MACRO_AVERAGE", "method": method}
        for metric in NUMERIC_METRICS:
            col = f"{metric}_mean"
            if col in subset and subset[col].notna().any():
                row[col] = subset[col].mean()
        macro_rows.append(row)
    result = pd.concat([summary, pd.DataFrame(macro_rows)], ignore_index=True)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "summary_by_category_and_macro.csv", index=False)

    # Paired bootstrap compares the two methods on the exact same test-image order.
    comparisons = []
    scores_root = Path(args.scores_root)
    for category in ["pill", "capsule"]:
        seeds = sorted({int(p.stem.split("seed")[-1]) for p in (scores_root / category).glob("padim_seed*.npz")})
        for seed in seeds:
            pa = np.load(scores_root / category / f"padim_seed{seed}.npz", allow_pickle=True)
            pc = np.load(scores_root / category / f"patchcore_seed{seed}.npz", allow_pickle=True)
            if not np.array_equal(pa["labels"], pc["labels"]) or not np.array_equal(pa["paths"], pc["paths"]):
                raise RuntimeError(f"Image order mismatch for {category}, seed {seed}")
            lo, hi, pvalue = paired_bootstrap_delta(pa["image_scores"], pc["image_scores"], pa["labels"], n_boot=1000, seed=seed)
            comparisons.append({"category": category, "seed": seed, "delta_definition": "PatchCore image AUROC - PaDiM image AUROC",
                                "delta_ci95_low": lo, "delta_ci95_high": hi, "two_sided_bootstrap_p": pvalue})
    pd.DataFrame(comparisons).to_csv(out / "paired_bootstrap_comparisons.csv", index=False)
    print("Category and macro summary:\n", result.to_string(index=False))
    print("Paired comparisons:\n", pd.DataFrame(comparisons).to_string(index=False))

if __name__ == "__main__":
    main()
