"""Figures for the slides (large text, little detail), read from CSV: python -m src.slide_figures"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loaders import ROOT
from src.viz import INK, INK2, SERIES, save, setup

RES = ROOT / "results"
BLUE, ORANGE, GRAY = SERIES[0], SERIES[1], "#b5b5b5"
DS = {"breast_cancer": "Breast Cancer", "heart_disease": "Heart", "diabetic_retinopathy": "Diabetic Ret.", "arrhythmia": "Arrhythmia"}


def gap():
    """RQ1: paper minus reproduction, for every configuration."""
    d = pd.read_csv(RES / "rq1_table.csv").dropna(subset=["paper_f1"])
    d["gap"] = -d["diff"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    rng = np.random.default_rng(1)
    for y, (ama, lab, c) in enumerate([(False, "Baseline\n(24 configurations)", "#8a8a8a"), (True, "AMA\n(16 configurations)", BLUE)]):
        g = d[d.model.str.startswith("AMA") == ama]
        ax.scatter(g.gap, y + rng.uniform(-.17, .17, len(g)), s=80, color=c, alpha=.75, lw=0)
        ax.vlines(g.gap.mean(), y - .33, y + .33, color=INK, lw=2.5)
        ax.text(g.gap.mean(), y + .37, f"mean {g.gap.mean():+.3f}".replace("-", "−"), ha="center", fontsize=12, color=INK)
    ax.text(.081, 1.26, "AMA-add and Hadamard\non Arrhythmia;\nHadamard on Heart", ha="center", va="bottom", fontsize=11, color=INK2)
    ax.axvline(0, color=INK2, lw=1)
    ax.set(yticks=[0, 1], yticklabels=["Baseline\n(24 configurations)", "AMA\n(16 configurations)"], ylim=(-.5, 1.85), xlim=(-.065, .1))
    ax.tick_params(labelsize=13)
    ax.set_xlabel("Paper F1 minus reproduced F1  (right: paper is higher)", fontsize=12.5)
    ax.grid(axis="y", visible=False)
    save(fig, "slide_rq1_gap.png")


def rq1_pairs():
    """RQ1: for each model and dataset, the F1 printed in the paper (orange) and our rerun with its 95% interval (blue)."""
    d = pd.read_csv(RES / "rq1_table.csv").dropna(subset=["paper_f1"])
    rows = ["AMA-add", "AMA-avg", "AMA-concat", "AMA-hadamard", "CatBoost", "DT", "MLP", "RF", "SVM-RBF", "XGBoost"]
    ypos = {m: i + (i >= 4) * .6 for i, m in enumerate(rows)}  # small gap between AMA and the baselines
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.2), sharey=True)
    for ax, (key, name) in zip(axes.flat, DS.items()):
        g = d[d.dataset == key].set_index("model")
        ax.axhspan(-.5, 3.5, color="#edf3fb", zorder=0)
        lo = min(g.loc[rows, "ci_lo"].min(), g.loc[rows, "paper_f1"].min())
        hi = max(g.loc[rows, "ci_hi"].max(), g.loc[rows, "paper_f1"].max())
        for m in rows:
            r, y = g.loc[m], ypos[m]
            ax.hlines(y, r.ci_lo, r.ci_hi, color=BLUE, lw=3, alpha=.45, zorder=2)
            ax.scatter(r.f1, y, s=42, color=BLUE, zorder=3, lw=0)
            ax.scatter(r.paper_f1, y, s=60, color=ORANGE, zorder=4, edgecolor="white", lw=1)
            if not r.in_ci:
                gap = r.paper_f1 - r.f1
                ax.text(max(r.paper_f1, r.ci_hi) + (hi - lo) * .035, y, f"{gap:+.3f}".replace("-", "−"), va="center", fontsize=11,
                        color=INK, fontweight="bold")
        ax.set_xlim(lo - .01, hi + (hi - lo) * .28)
        ax.set_title(name, fontsize=13.5, loc="left", color=INK, fontweight="bold")
        ax.tick_params(labelsize=10.5)
        ax.grid(axis="y", visible=False)
    axes[0, 0].set_yticks([ypos[m] for m in rows], rows, fontsize=11.5)
    axes[0, 0].invert_yaxis()
    for ax in axes[1]:
        ax.set_xlabel("Weighted F1", fontsize=11)
    h = [plt.Line2D([], [], marker="o", ls="", color=ORANGE, ms=8, label="F1 printed in the paper"),
         plt.Line2D([], [], marker="o", ls="-", lw=3, color=BLUE, ms=6, label="F1 of my rerun, with 95% interval")]
    fig.legend(handles=h, loc="upper center", ncol=2, fontsize=12, bbox_to_anchor=(.5, 1.03))
    fig.text(.5, -.02, "Bold: paper outside my interval (paper minus mine). Shaded: AMA.", ha="center", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, "slide_rq1_pairs.png")


def table7():
    d = pd.read_csv(RES / "rq3_table7_summary.csv").set_index(["source", "method"])["mean"]
    p = pd.read_csv(ROOT / "configs" / "paper_table7.csv").set_index("method").f1_mean
    ms = ["AMA-add", "CatBoost", "RF", "XGBoost"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    r = d["reference", "random3"]
    ax.axvline(r, color=INK2, ls="--", lw=1.3)
    ax.text(r, -.62, f"3 random features: {r:.3f}", ha="center", va="bottom", fontsize=11.5, color=INK, bbox=dict(fc="white", ec="none", pad=1.5))
    for y, m in zip(range(3, -1, -1), ms):
        a, b = p[m], d["paper_list", m]
        ax.plot([a, b], [y, y], color="#c9c9c9", lw=3, zorder=1)
        ax.scatter(a, y, s=150, color=ORANGE, zorder=3, label="reported in the paper" if y == 3 else None)
        ax.scatter(b, y, s=150, color=BLUE, zorder=3, label="same lists, rerun" if y == 3 else None)
        lo, hi = sorted([(a, f"{a:.3f}"), (b, f"{b:.3f}")])
        ax.text(lo[0] - .003, y, lo[1], ha="right", va="center", fontsize=13)
        ax.text(hi[0] + .003, y, hi[1], ha="left", va="center", fontsize=13)
    ax.set(yticks=range(3, -1, -1), yticklabels=ms, ylim=(-.65, 3.5), xlim=(.862, .995))
    ax.tick_params(labelsize=13)
    ax.set_xlabel("Weighted F1 of an SVM on three features", fontsize=12.5)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=12, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    save(fig, "slide_table7.png")


def excitation():
    d = pd.read_csv(RES / "rq4_ablation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    names = {**DS, "california_housing": "California (−ΔMAE)"}
    for ax, (v, t) in zip(axes, [("AMA-noExc", "Without excitation"), ("AMA-noTrA", "Without TrA")]):
        q = d[d.variant == v].set_index("dataset").loc[list(names)]
        y = np.arange(5)[::-1]
        ax.axvline(0, color=INK2, lw=1)
        sig = q.p_holm < .05
        ax.hlines(y, q.lo, q.hi, color=[ORANGE if s else BLUE for s in sig], lw=2.5)
        ax.scatter(q["diff"], y, s=90, color=[ORANGE if s else BLUE for s in sig], zorder=3)
        for yi, (x_, s) in zip(y, zip(q["diff"], sig)):
            ax.text(x_, yi + .2, f"{x_:+.3f}".replace("-", "−") + ("*" if s else ""), ha="center", fontsize=12)
        ax.set_yticks(y, names.values())
        ax.set(xlim=(-.12, .12), ylim=(-.5, 4.6))
        ax.set_title(t, loc="left", fontsize=15)
        ax.tick_params(labelsize=12.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("worse  ←   vs AMA-add   →  better", fontsize=12)
    fig.tight_layout()
    save(fig, "slide_ablation.png")


def truth():
    d = pd.read_csv(RES / "rq3_ground_truth.csv").groupby(["dataset", "model", "method"]).precision5.mean()
    sets = {"synth_cls": "Linear", "synth_friedman_cls": "Friedman\n(classification)", "synth_corr": "Correlated\ncopies", "synth_friedman_reg": "Friedman\n(regression)"}
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    x = np.arange(4)
    for k, (m, lab, c) in enumerate([(("AMA-add", "attention"), "AMA attention", BLUE), (("AMA-add", "permutation"), "permutation on the same AMA", "#8fb9e8"),
                                     (("XGBoost", "shap"), "SHAP of XGBoost", GRAY)]):
        v = [d[(s, *m)] for s in sets]
        b = ax.bar(x + (k - 1) * .27, v, .25, color=c, label=lab)
        ax.bar_label(b, [f"{t:.2f}" for t in v], fontsize=12, padding=2)
    ax.axhline(.25, color=INK2, ls="--", lw=1.2)
    ax.text(3.5, .26, "random", ha="left", fontsize=11, color=INK2)
    ax.set(ylim=(0, 1.22), xticks=x, xticklabels=sets.values(), ylabel="precision@5")
    ax.set_xlim(-.55, 3.95)
    ax.tick_params(labelsize=13)
    ax.yaxis.label.set_size(12.5)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=12, loc="upper left", ncol=3)
    save(fig, "slide_truth.png")


def deletion():
    """RQ3: deletion curve of AMA-add on Breast Cancer, mean of 10 seeds; the shaded area is the number in the table."""
    d = pd.read_csv(RES / "rq3_deletion.csv")
    d = d[(d.dataset == "breast_cancer") & (d.model == "AMA-add")]
    c = d.groupby(["method", "n_removed"]).score.mean()
    a = d.drop_duplicates(["method", "seed"]).groupby("method").auc.mean()
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    for m, lab, col, ls in [("random", "random order", GRAY, "--"), ("attention", "attention order", BLUE, "-")]:
        y = c[m]
        x = y.index / y.index.max()
        ax.plot(x, y.values, color=col, ls=ls, lw=3, label=f"{lab}: area {a[m]:.2f}")
        if m == "attention":
            ax.fill_between(x, 0, y.values, color=BLUE, alpha=.15)
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="share of features removed", ylabel="F1 of AMA")
    ax.tick_params(labelsize=13)
    ax.xaxis.label.set_size(14)
    ax.yaxis.label.set_size(14)
    ax.legend(fontsize=13.5, loc="lower left")
    ax.set_title("Breast Cancer, AMA-add, mean of 10 seeds", fontsize=13.5, loc="left", color=INK)
    save(fig, "slide_deletion.png")


if __name__ == "__main__":
    setup()
    gap()
    rq1_pairs()
    table7()
    excitation()
    truth()
    deletion()
