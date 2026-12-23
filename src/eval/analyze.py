"""Analysis of RQ1, RQ2, RQ4: CSV logs -> tables in results/ and figures in figures/.

    python -m src.eval.analyze rq1 rq2 rq4
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loaders import ROOT
from src.eval.run_all import ALL, CLS
from src.eval.stats import friedman_nemenyi, holm, nadeau_bengio, nb_ci
from src.models.registry import ABLATIONS, AMA_NAMES, BASELINES
from src.viz import INK, INK2, SERIES, save, setup

RES = ROOT / "results"
NICE = {"breast_cancer": "Breast Cancer", "heart_disease": "Heart Disease", "california_housing": "California Housing",
        "diabetic_retinopathy": "Diabetic Retinopathy", "arrhythmia": "Arrhythmia"}
BLUE, ORANGE, GRAY = SERIES[0], SERIES[1], "#9c9c9c"


def load(stem):
    """Merge the CPU and GPU logs of one experiment and check that no fold is duplicated."""
    d = pd.concat([pd.read_csv(p) for p in (RES / f"{stem}.csv", RES / f"{stem}_gpu.csv") if p.exists()], ignore_index=True)
    key = ["dataset", "model", "protocol", "tuned", "repeat", "fold"]
    assert not d.duplicated(key).any(), stem
    return d.sort_values(key).reset_index(drop=True)


def ratio(g):  # n_test / n_train, used by the Nadeau-Bengio correction
    return g.n_test.mean() / g.n_train.mean()


# ------------------------------------------------------------------------------------------ RQ1
def rq1():
    clean = pd.concat([load("rq1x10_ama_log"), load("rq1x10_baselines_log")])
    paper = pd.read_csv(ROOT / "configs" / "paper_table2.csv").set_index(["dataset", "model"])
    rows = []
    for (ds, m), g in clean.groupby(["dataset", "model"]):
        x, reps = g.f1_weighted, g.groupby("repeat").f1_weighted.mean()
        lo, hi = nb_ci(x, ratio(g))
        pm = "AMA-mul" if m == "AMA-hadamard" else m
        pf, ps = paper.loc[(ds, pm), ["f1_mean", "f1_std"]] if (ds, pm) in paper.index else (np.nan, np.nan)
        rows.append(dict(dataset=ds, model=m, n_folds=len(g), f1=x.mean(), std_fold=x.std(), std_repeat=reps.std(),
                         rep_min=reps.min(), rep_max=reps.max(), ci_lo=lo, ci_hi=hi, paper_f1=pf, paper_std=ps,
                         diff=x.mean() - pf, in_ci=lo <= pf <= hi if pf == pf else None,
                         in_rep_range=reps.min() <= pf <= reps.max() if pf == pf else None))
    s = pd.DataFrame(rows)
    s["rank"] = s.groupby("dataset").f1.rank(ascending=False)
    s.round(4).to_csv(RES / "rq1_table.csv", index=False)
    print(s.round(3).drop(columns=["n_folds"]).to_string())
    h = s.dropna(subset=["paper_f1"]).assign(ama=lambda d: d.model.str.startswith("AMA"), in_ci=lambda d: d.in_ci.astype(bool),
                                             in_rep_range=lambda d: d.in_rep_range.astype(bool))
    print("\nPaper value inside CI95 (NB) / inside the range of the 10 repeats:")
    agg = h.groupby("ama").agg(n=("model", "size"), in_ci=("in_ci", "sum"), in_rep=("in_rep_range", "sum"), mean_diff=("diff", "mean"),
                               above_all=("diff", lambda d: int((h.loc[d.index, "paper_f1"] > h.loc[d.index, "rep_max"]).sum())))
    print(agg)
    agg.to_csv(RES / "rq1_agreement.csv")

    # each AMA variant against the best non-AMA model, on the same folds
    rows = []
    for ds in CLS:
        p = clean[clean.dataset == ds].pivot(index=["repeat", "fold"], columns="model", values="f1_weighted")
        base = p[BASELINES].mean().idxmax()
        for m in AMA_NAMES:
            q = p[[m, base]].dropna()  # CatBoost/Arrhythmia may have only part of the folds
            d, pv = nadeau_bengio(q[m], q[base], 1 / 9)
            rows.append(dict(dataset=ds, ama=m, best_baseline=base, diff=d, p=pv, n_folds=len(q)))
        d, pv = nadeau_bengio(p["AMA-add"], p["AMA-avg"], 1 / 9)
        rows.append(dict(dataset=ds, ama="AMA-add", best_baseline="AMA-avg", diff=d, p=pv,
                         max_fold_gap=(p["AMA-add"] - p["AMA-avg"]).abs().max()))
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    i = t.best_baseline != "AMA-avg"
    t.loc[i, "p_holm"] = holm(t[i].p)
    t.round(4).to_csv(RES / "rq1_tests.csv", index=False)
    print(t.round(4).to_string())

    # leakage: protocol "paper" minus "clean", paired by fold
    leak, rows = load("rq1x10_paper_log"), []
    for (ds, m), g in leak.groupby(["dataset", "model"]):
        c = clean[(clean.dataset == ds) & (clean.model == m)].set_index(["repeat", "fold"]).f1_weighted
        q = g.set_index(["repeat", "fold"]).f1_weighted
        d, pv = nadeau_bengio(q, c.loc[q.index], 1 / 9)
        rows.append(dict(dataset=ds, model=m, clean=c.mean(), paper=q.mean(), diff=d, p=pv))
    lk = pd.DataFrame(rows)
    lk.round(4).to_csv(RES / "rq1_leakage.csv", index=False)
    print(lk.round(4).to_string())

    order = AMA_NAMES + BASELINES
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.2), sharey=True)
    for ax, ds in zip(axes.flat, CLS):
        t = s[s.dataset == ds].set_index("model").loc[order]
        y = np.arange(len(order))[::-1]
        ax.hlines(y, t.ci_lo, t.ci_hi, color=BLUE, lw=1, alpha=.55, label="95% confidence interval (Nadeau–Bengio)")
        ax.hlines(y, t.rep_min, t.rep_max, color=BLUE, lw=5, alpha=.35, label="range over 10 repeats")
        ax.scatter(t.f1, y, color=BLUE, s=26, zorder=3, label="reproduction (mean)")
        ax.scatter(t.paper_f1, y, marker="D", s=28, facecolor="white", edgecolor=ORANGE, lw=1.6, zorder=4, label="paper, Table II")
        ax.axhline(len(BASELINES) - .5, color="#cccccc", lw=.8)
        ax.set_title(NICE[ds], loc="left")
        ax.set_yticks(y, order)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("F1-weighted")
        ax.locator_params(axis="x", nbins=5)
    fig.tight_layout()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.08, 1.0), ncol=4, fontsize=8.5)
    save(fig, "rq1_reproduction.png")


# ------------------------------------------------------------------------------------------ RQ2
def rq2():
    d = load("rq2_log")
    d["label"] = np.where(d.tuned, d.model.replace({"AMA": "AMA (tuned)"}), d.model + " (default)")
    d["score"] = np.where(d.dataset == "california_housing", -d.mae, d.f1_weighted)
    tuned = ["LogReg", "SVM-RBF", "MLP", "RF", "XGBoost", "LightGBM", "CatBoost", "AMA (tuned)"]
    main = tuned + ["AMA-add (default)"]
    cnt = d.groupby(["label", "dataset"]).size().unstack()
    assert (cnt.loc[main] == 5).all().all(), cnt
    mean, std = (d.groupby(["dataset", "label"]).score.agg(f).unstack() for f in ("mean", "std"))
    mean.loc[ALL, main].T.round(4).to_csv(RES / "rq2_scores.csv")
    std.loc[ALL, main].T.round(4).to_csv(RES / "rq2_scores_std.csv")
    print(mean.loc[ALL, main].T.round(4).to_string())

    r = friedman_nemenyi(mean.loc[ALL, main])
    r["ranks"].T.assign(avg=r["ranks"].mean()).round(2).to_csv(RES / "rq2_ranks.csv")
    r["nemenyi_p"].round(4).to_csv(RES / "rq2_nemenyi.csv")
    pd.Series({k: r[k] for k in ["N", "k", "chi2", "p", "iman_davenport_F", "iman_davenport_p", "cd"]}).to_csv(RES / "rq2_friedman.csv")
    print(r["avg_rank"], {k: r[k] for k in ["chi2", "p", "iman_davenport_p", "cd"]})

    rows, gains = [], []
    for ds in ALL:
        g = d[d.dataset == ds]
        p = g.pivot(index="fold", columns="label", values="score")
        for m in tuned[:-1]:
            diff, pv = nadeau_bengio(p["AMA (tuned)"], p[m], 1 / 4)
            rows.append(dict(dataset=ds, baseline=m, ama_minus_baseline=diff, p=pv))
        for m in tuned[:-1] + ["AMA"]:
            a, b = ("AMA (tuned)", "AMA-add (default)") if m == "AMA" else (m, f"{m} (default)")
            gains.append(dict(dataset=ds, model=m, default=p[b].mean(), tuned=p[a].mean(), gain=(p[a] - p[b]).mean(),
                              folds_improved=int((p[a] > p[b]).sum())))
    t = pd.DataFrame(rows)
    t["p_holm"] = t.groupby("dataset").p.transform(holm)
    t.round(4).to_csv(RES / "rq2_tests.csv", index=False)
    gn = pd.DataFrame(gains)
    gn.round(4).to_csv(RES / "rq2_tuning_gain.csv", index=False)
    print(t.round(4).to_string())
    print(gn.pivot(index="model", columns="dataset", values="gain").round(4).to_string())
    tm = d[d.label.isin(main)].groupby(["label", "dataset"]).agg(fit=("fit_seconds", "median"), total=("seconds", "median"),
                                                                 min_trials=("n_trials", "min")).unstack()
    tm.round(2).to_csv(RES / "rq2_time.csv")
    print(tm.round(1).to_string())
    a = d[d.model == "AMA"]
    print("AMA merge chosen:", a.groupby("dataset").params.apply(lambda s: [eval(x)["merge"] for x in s]).to_dict())

    _cd_diagram(r, "rq2_cd_diagram.png")
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharey=True)
    axes.flat[5].axis("off")
    for ax, ds in zip(axes.flat, ALL):
        sg = -1 if ds == "california_housing" else 1
        y = np.arange(len(main))[::-1]
        col = [BLUE if m.startswith("AMA") else GRAY for m in main]
        pts = d[d.dataset == ds]
        for yi, m, c in zip(y, main, col):
            v = sg * pts[pts.label == m].score
            ax.scatter(v, [yi] * len(v), s=12, color=c, alpha=.45, lw=0)
            ax.scatter(v.mean(), yi, s=44, color=c, zorder=3, edgecolor="white")
        best = (sg * mean.loc[ds, main]).agg("max" if sg > 0 else "min")
        ax.axvline(best, color=INK2, lw=.8, ls=":")
        ax.set_yticks(y, main)
        ax.set_title(NICE[ds], loc="left")
        ax.set_xlabel("F1-weighted (higher is better)" if sg > 0 else "MAE (lower is better)")
        ax.grid(axis="y", visible=False)
        ax.locator_params(axis="x", nbins=4)
    fig.tight_layout()
    save(fig, "rq2_scores.png")


def _cd_diagram(r, name):
    """Critical difference diagram (Demšar): models joined by a bar do not differ significantly."""
    ar, cd, k = r["avg_rank"], r["cd"], r["k"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    half = (k + 1) // 2
    ax.set(xlim=(0.2, k + .8), ylim=(-half * .5 - .9, 1.5))
    ax.axis("off")
    ax.hlines(0, 1, k, color=INK, lw=1.2)
    for i in range(1, k + 1):
        ax.vlines(i, 0, .12, color=INK, lw=1)
        ax.text(i, .2, i, ha="center", fontsize=9, color=INK2)
    ax.hlines(1.0, 1, 1 + cd, color=INK, lw=2)
    ax.text(1 + cd / 2, 1.1, f"CD = {cd:.2f} (Nemenyi, α = 0.05)", ha="center", fontsize=9)
    for i, (m, v) in enumerate(ar.items()):
        left = i < half
        yy = -.75 - .5 * (i if left else k - 1 - i)
        x = 1 - .1 if left else k + .1
        c = BLUE if m.startswith("AMA") else INK2
        ax.plot([v, v, x], [0, yy, yy], color=c, lw=1.2)
        ax.text(x - .05 if left else x + .05, yy, f"{m}  {v:.1f}", ha="right" if left else "left", va="center", fontsize=9,
                fontweight="bold" if m.startswith("AMA") else None, color=INK)
    groups, vals = [], ar.to_numpy()
    for i in range(k):
        j = max(j for j in range(k) if vals[j] - vals[i] <= cd)
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    for n, (i, j) in enumerate(groups):
        ax.hlines(-.2 - .16 * n, vals[i] - .05, vals[j] + .05, color=INK, lw=4)
    save(fig, name)


# ------------------------------------------------------------------------------------------ RQ4
LABEL4 = {"AMA-avg": "merge avg", "AMA-concat": "merge concat", "AMA-hadamard": "merge Hadamard",
          "AMA-hadamard-eps1e-3": "Hadamard, LayerNorm eps 1e-3", "AMA-noExc": "no excitation", "AMA-noTrA": "no TrA",
          "AMA-noExc-noTrA": "neither", "AMA-W0zeros": "W_t initialised to 0", "AMA-TrAelem": "element-wise TrA"}


def rq4():
    d = load("rq4_log")
    d["score"] = np.where(d.dataset == "california_housing", -d.mae, d.f1_weighted)
    rows = []
    for ds in ALL:
        g = d[d.dataset == ds]
        p = g.pivot(index=["repeat", "fold"], columns="model", values="score")
        assert len(p) == 15 and not p.isna().any().any(), ds
        for m in LABEL4:
            diff, pv = nadeau_bengio(p[m], p["AMA-add"], 1 / 4)
            lo, hi = nb_ci(p[m] - p["AMA-add"], 1 / 4)
            rows.append(dict(dataset=ds, variant=m, label=LABEL4[m], base=abs(p["AMA-add"].mean()), score=abs(p[m].mean()),
                             diff=diff, lo=lo, hi=hi, p=pv))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    t.round(4).to_csv(RES / "rq4_ablation.csv", index=False)
    print(t.round(4).to_string())
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharey=True)
    axes.flat[5].axis("off")
    for ax, ds in zip(axes.flat, ALL):
        q = t[t.dataset == ds]
        y = np.arange(len(q))[::-1]
        ax.axvline(0, color=INK2, lw=.9)
        ax.hlines(y, q.lo, q.hi, color=BLUE, lw=1.4)
        ax.scatter(q["diff"], y, color=BLUE, s=30, zorder=3)
        ax.set_yticks(y, q.label)
        ax.set_title(NICE[ds], loc="left")
        ax.grid(axis="y", visible=False)
        ax.locator_params(axis="x", nbins=4)
        ax.set_xlabel("Δ F1 vs AMA-add" if ds in CLS else "−Δ MAE vs AMA-add")
    fig.tight_layout()
    save(fig, "rq4_ablation.png")

    g = pd.read_csv(RES / "rq4_init_diagnostics.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for i, ds in enumerate(["breast_cancer", "arrhythmia"]):
        for j, (c, lab) in enumerate([("signal_ratio", "‖TrA‖ / ‖z‖"), ("loss", "train loss")]):
            ax = axes[i, j]
            for k, (v, q) in enumerate(g[(g.dataset == ds) & (g.step < 60)].groupby("variant", sort=False)):
                w = q.pivot(index="step", columns="seed", values=c)
                ax.plot(w.index, w.median(axis=1), color=SERIES[k], label=v)
                ax.fill_between(w.index, w.min(axis=1), w.max(axis=1), color=SERIES[k], alpha=.12, lw=0)
            ax.set_xlabel("training step")
            ax.set_ylabel(lab)
            ax.set_title(NICE[ds], loc="left")
    fig.tight_layout()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.06, 1), ncol=3)
    save(fig, "rq4_init.png")


if __name__ == "__main__":
    setup()
    for a in sys.argv[1:] or ["rq1", "rq2", "rq4"]:
        print(f"\n================ {a}")
        {"rq1": rq1, "rq2": rq2, "rq4": rq4}[a]()
