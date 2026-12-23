"""RQ3 analysis -> tables in results/ and figures in figures/. Run: python -m src.interpret.analyze"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as tdist, wilcoxon
from sklearn.metrics import roc_auc_score

from src.data.loaders import ROOT
from src.data.synthetic import SYNTHETIC, make_synthetic
from src.eval.analyze import NICE
from src.interpret.rq3 import REAL
from src.viz import INK2, SERIES, save, setup

RES = ROOT / "results"
NS = {"synth_cls": "Linear", "synth_corr": "Correlated copies", "synth_friedman_cls": "Friedman (classification)",
      "synth_friedman_reg": "Friedman (regression)", **NICE}
METHODS = [("AMA-add", "attention"), ("AMA-concat", "attention"), ("AMA-hadamard", "attention"), ("AMA-add", "grad_input"),
           ("AMA-add", "permutation"), ("XGBoost", "shap"), ("XGBoost", "permutation"), ("Linear", "coef")]
NM = {"attention": "attention", "grad_input": "gradient×input", "permutation": "permutation", "shap": "SHAP", "coef": "|coefficient|"}


def ci(x):
    x = np.asarray(x)
    return tdist.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def ground_truth(imp):
    rows = []
    for (ds, seed, mo, me), g in imp[imp.dataset.isin(SYNTHETIC)].groupby(["dataset", "seed", "model", "method"]):
        tr = make_synthetic(ds, n=10).true_importance  # true weights; feature names do not depend on the seed
        yes = g.feature.isin(tr)
        top = g.sort_values("importance", ascending=False, kind="stable").head(5).feature
        rows.append(dict(dataset=ds, seed=seed, model=mo, method=me, precision5=top.isin(tr).mean(),
                         auroc=roc_auc_score(yes, g.importance),
                         spearman=spearmanr(g.importance, g.feature.map(tr).fillna(0)).statistic))
    r = pd.DataFrame(rows)
    r.round(4).to_csv(RES / "rq3_ground_truth.csv", index=False)
    s = r.groupby(["dataset", "model", "method"])[["precision5", "auroc", "spearman"]].agg(["mean", "std"])
    s.round(3).to_csv(RES / "rq3_ground_truth_summary.csv")
    print(s.round(3).to_string())
    for ds in SYNTHETIC:  # paired comparison by seed
        p = r[r.dataset == ds].pivot(index="seed", columns=["model", "method"], values="precision5")
        a = p["AMA-add", "attention"]
        print(ds, {f"{m}-{k}": (round((a - p[m, k]).mean(), 3), round(wilcoxon(a, p[m, k], zero_method="zsplit").pvalue, 4))
                   for m, k in METHODS[3:]})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for ax, ds in zip(axes.flat, SYNTHETIC):
        y = np.arange(len(METHODS))[::-1]
        for yi, (m, k) in zip(y, METHODS):
            v = r[(r.dataset == ds) & (r.model == m) & (r.method == k)].precision5
            c = SERIES[0] if k == "attention" else "#9c9c9c"
            ax.barh(yi, v.mean(), color=c, height=.62)
            ax.errorbar(v.mean(), yi, xerr=ci(v), color=INK2, lw=1.2)
        ax.axvline(.25, color=INK2, lw=.9, ls=":")
        ax.set_yticks(y, [f"{m}: {NM[k]}" for m, k in METHODS])
        ax.set_title(NS[ds], loc="left")
        ax.set(xlim=(0, 1.05), xlabel="precision@5 (dotted: random)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "rq3_ground_truth.png")


def agreement(imp):
    """Does attention agree with the permutation importance of the SAME AMA model?"""
    rows = []
    for (ds, seed, mo), g in imp[imp.model.str.startswith("AMA")].groupby(["dataset", "seed", "model"]):
        p = g.pivot(index="feature", columns="method", values="importance")
        rows.append(dict(dataset=ds, seed=seed, model=mo, rho=spearmanr(p.attention, p.permutation).statistic,
                         rho_gi=spearmanr(p.grad_input, p.permutation).statistic))
    r = pd.DataFrame(rows).groupby(["dataset", "model"])[["rho", "rho_gi"]].agg(["mean", "std"])
    r.round(3).to_csv(RES / "rq3_agreement.csv")
    print(r.round(3).to_string())


def deletion():
    d = pd.read_csv(RES / "rq3_deletion.csv")
    key = ["dataset", "seed", "model", "method"]
    raw = d.drop_duplicates(key).pivot(index=["model", "dataset", "seed"], columns="method", values="auc")
    raw.groupby(level=[0, 1]).mean().round(4).to_csv(RES / "rq3_deletion_auc_raw.csv")
    # R² has no lower bound: a poor ranking that pushes the model off-distribution still gets a "good" AUC. Clip R² at 0.
    # F1 is always >= 0, so the classification tasks do not change.
    auc = (d.assign(s=d.score.clip(lower=0)).sort_values(key + ["n_removed"]).groupby(key)
           .agg(auc=("s", lambda v: np.trapezoid(v, dx=1 / (len(v) - 1)))).reset_index())
    w = auc.pivot(index=["model", "dataset", "seed"], columns="method", values="auc")
    s = w.groupby(level=[0, 1]).mean()
    rows = []
    for (m, ds), g in w.groupby(level=[0, 1]):
        row = dict(model=m, dataset=ds)
        for o in ["random", "grad_input", "permutation", "xgb_shap"]:
            row[f"d_{o}"], row[f"p_{o}"] = (g.attention - g[o]).mean(), wilcoxon(g.attention, g[o], zero_method="zsplit").pvalue
        rows.append(row)
    s.round(4).to_csv(RES / "rq3_deletion_auc.csv")
    t = pd.DataFrame(rows)
    t.round(4).to_csv(RES / "rq3_deletion_tests.csv", index=False)
    print(s.round(3).to_string(), "\n", t.round(3).to_string())
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 7.8))
    show = {"attention": SERIES[0], "permutation": SERIES[2], "xgb_shap": SERIES[1], "random": "#9c9c9c"}
    lab = {"attention": "AMA attention", "permutation": "permutation (on AMA)", "xgb_shap": "SHAP (from XGBoost)", "random": "random"}
    for ax, ds in zip(axes.flat, SYNTHETIC + REAL):
        g = d[(d.dataset == ds) & (d.model == "AMA-add")]
        for k, c in show.items():
            q = g[g.method == k].groupby("n_removed").score.mean()
            ax.plot(q.index / q.index.max(), q, color=c, lw=1.8, ls="--" if k == "random" else "-", label=lab[k])
        if g.score.min() < -1:  # R² can be very negative
            ax.set_ylim(-1, 1)
        ax.set_title(NS[ds], loc="left", fontsize=10)
        ax.set_ylabel("R²" if ds in ("synth_friedman_reg", "california_housing") else "F1-weighted")
        ax.set_xlabel("fraction of features removed")
    fig.tight_layout()
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.05, 1.0), ncol=4, fontsize=10)
    save(fig, "rq3_deletion.png")


def stability():
    d, rows = pd.read_csv(RES / "rq3_init_stability.csv"), []
    for (ds, me), g in d.groupby(["dataset", "method"]):
        p = g.pivot(index="feature", columns="seed", values="importance")
        pairs = list(itertools.combinations(p.columns, 2))
        top = {s: set(p[s].nlargest(3).index) for s in p}
        rows.append(dict(dataset=ds, method=me, spearman=np.mean([spearmanr(p[a], p[b]).statistic for a, b in pairs]),
                         top3_overlap=np.mean([len(top[a] & top[b]) / 3 for a, b in pairs]),
                         top1=p.idxmax().value_counts().to_dict()))
    r = pd.DataFrame(rows)
    r.round(3).to_csv(RES / "rq3_stability_summary.csv", index=False)
    print(r.round(3).to_string())


def table7():
    d = pd.read_csv(RES / "rq3_table7.csv")
    s = d.groupby(["source", "method"]).f1.agg(["mean", "std", "count"])
    rep = d.assign(rep=d.fold // 10).groupby(["source", "method", "rep"]).f1.mean().groupby(level=[0, 1])
    s["rep_min"], s["rep_max"] = rep.min(), rep.max()
    s.round(4).to_csv(RES / "rq3_table7_summary.csv")
    print(s.round(4).to_string())
    f = d[d.source == "infold"]
    c = f.assign(x=f.features.str.split("|")).explode("x").groupby(["method", "x"]).size()
    print("Frequency (%) in the top 3:\n", c[c >= 10].sort_values(ascending=False).to_string())
    c.to_csv(RES / "rq3_table7_freq.csv")


if __name__ == "__main__":
    setup()
    imp = pd.read_csv(RES / "rq3_importance.csv")
    n = pd.read_csv(RES / "rq3_performance.csv").groupby("dataset").seed.nunique()
    print("number of seeds:", n.to_dict())
    print(pd.read_csv(RES / "rq3_performance.csv").groupby(["dataset", "model"]).score.mean().unstack().round(3).to_string())
    ground_truth(imp)
    agreement(imp)
    deletion()
    stability()
    table7()
