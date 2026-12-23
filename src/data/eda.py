"""Exploratory data analysis of the 5 datasets. Run: python -m src.data.eda

Output:
    results/dataset_summary.csv           summary table (dataset table of the report)
    figures/eda_class_distribution.png    class distribution (small multiples)
    figures/eda_corr_<dataset>.png        Spearman correlation matrix
    figures/eda_california_target.png     distribution of the regression target
    figures/eda_feature_scales.png        per-feature standard deviation (log) -> scaling is needed
"""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loaders import LOADERS, ROOT, load_dataset
from src.viz import DIV, INK2, SERIES, save, setup


def summarize(ds) -> dict:
    X = ds.X
    f = X.shape[1]
    corr = X.corr(method="spearman").abs().to_numpy()
    iu = np.triu_indices(f, 1)
    row = {
        "dataset": ds.name, "task": ds.task, "n": len(X), "f": f,
        "n_over_f": round(len(X) / f, 2), "n_cat_cols": len(ds.cat_cols),
        "missing_cells": int(X.isna().sum().sum()),
        "missing_pct": round(100 * X.isna().mean().mean(), 3),
        "ama_branches_n": max(2, math.ceil(math.sqrt(f))),  # Eq.(1)
        "pairs_abs_spearman_gt_0.9": int(np.nansum(corr[iu] > 0.9)),
        "feature_std_ratio_max_min": round(float(X.std().max() / max(X.std()[X.std() > 0].min(), 1e-12)), 1),
        "notes": ds.notes,
    }
    if ds.task == "classification":
        counts = np.bincount(ds.y)
        row.update({
            "n_classes": ds.n_classes,
            "class_counts": "/".join(map(str, counts)),
            "imbalance_ratio": round(counts.max() / counts.min(), 1),
            "min_class_count": int(counts.min()),
            # F1-weighted when always predicting the majority class: a trivial reference
            "majority_f1_weighted": round(float((counts.max() / counts.sum()) ** 2 * 1.0
                                                 * 2 / (1 + counts.max() / counts.sum())), 4),
        })
    else:
        row.update({"target_mean": round(float(ds.y.mean()), 3), "target_std": round(float(ds.y.std()), 3),
                    "target_capped_pct": round(100 * float((ds.y >= ds.y.max() - 1e-6).mean()), 2)})
    return row


def plot_class_distribution(dss):
    cls = [d for d in dss if d.task == "classification"]
    fig, axes = plt.subplots(1, len(cls), figsize=(3.2 * len(cls), 2.8),
                             gridspec_kw={"width_ratios": [max(2, d.n_classes) for d in cls]})
    for ax, d in zip(axes, cls):
        counts = np.bincount(d.y)
        ax.bar(range(len(counts)), counts, color=SERIES[0], width=0.7)
        ax.set_xticks(range(len(counts)), d.class_names, fontsize=7 if len(counts) > 6 else 8)
        ax.set_title(d.name.replace("_", "\n"), loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
        top = counts.argmax()
        ax.annotate(f"{counts[top]}", (top, counts[top]), ha="center", va="bottom", fontsize=8, color=INK2)
    axes[0].set_ylabel("samples")
    fig.suptitle("Class distribution: Heart and Arrhythmia are strongly imbalanced", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, "eda_class_distribution.png")


def plot_corr(d):
    c = d.X.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(c, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(c)), c.columns, fontsize=6)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Spearman ρ")
    ax.set_title(f"{d.name.replace('_', ' ')}: Spearman correlation between features", loc="left")
    return save(fig, f"eda_corr_{d.name}.png")


def plot_target(d):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(d.y, bins=60, color=SERIES[0], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("MedHouseVal (×100k USD)")
    ax.set_ylabel("samples")
    capped = (d.y >= d.y.max() - 1e-6).mean()
    ax.set_title(f"California Housing: target capped at 5.0 ({capped:.1%} of samples)", loc="left")
    return save(fig, "eda_california_target.png")


def plot_scales(dss):
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, d in enumerate(dss):
        s = np.log10(d.X.std().replace(0, np.nan).dropna())
        jitter = np.random.default_rng(42).uniform(-0.18, 0.18, len(s))
        ax.scatter(i + jitter, s, s=10, color=SERIES[0], alpha=0.6, linewidths=0)
    ax.set_xticks(range(len(dss)), [d.name.replace("_", "\n") for d in dss])
    ax.set_ylabel("log10(feature std)")
    ax.set_title("Feature scales differ by orders of magnitude → scale inside each fold", loc="left")
    ax.grid(axis="x", visible=False)
    return save(fig, "eda_feature_scales.png")


def main():
    setup()
    dss = [load_dataset(n) for n in LOADERS]
    summary = pd.DataFrame([summarize(d) for d in dss])
    out = ROOT / "results" / "dataset_summary.csv"
    summary.to_csv(out, index=False)
    print(summary.drop(columns=["notes"]).to_string())
    print("->", out)
    print(plot_class_distribution(dss))
    for d in dss:
        if d.name in {"breast_cancer", "diabetic_retinopathy", "heart_disease"}:
            print(plot_corr(d))
    print(plot_target(next(d for d in dss if d.task == "regression")))
    print(plot_scales(dss))


if __name__ == "__main__":
    main()
