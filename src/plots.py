"""Generate figures from actual experiment CSV outputs only."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--output-dir", default="results/figures")
    args = p.parse_args()
    df = pd.read_csv(args.csv)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    for metric in ["image_auroc", "pixel_auroc", "aupro"]:
        if metric not in df.columns:
            continue
        data = df.copy()
        data[metric] = pd.to_numeric(data[metric], errors="coerce")
        data = data.dropna(subset=[metric])
        if data.empty:
            continue
        pivot = data.groupby(["category", "method"])[metric].mean().unstack()
        ax = pivot.plot(kind="bar", rot=0)
        ax.set_ylabel(metric.replace("_", " ").upper())
        ax.set_title(f"{metric.replace('_', ' ').title()} by Category and Method")
        ax.legend(title="Method", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(out / f"{metric}.png", dpi=220)
        plt.close()
    print(f"Figures saved in {out.resolve()}")

if __name__ == "__main__":
    main()
