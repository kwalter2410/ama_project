"""Tables of the report. Result tables are always read from the CSV files in results/, never typed by hand.

Each function returns a dict: head, rows, widths (column ratios), size (font size), left (left-aligned columns).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DS = {"breast_cancer": "Breast Cancer", "heart_disease": "Heart", "diabetic_retinopathy": "Diabetic Ret.",
      "arrhythmia": "Arrhythmia", "california_housing": "California"}
CLS = list(DS)[:4]
SYN = {"synth_cls": "Linear", "synth_corr": "Correlated copies", "synth_friedman_cls": "Friedman (C)", "synth_friedman_reg": "Friedman (R)"}


def pv(p):
    return "<0.001" if p < .001 else f"{p:.3f}"


def sg(x, k=3):
    return f"{x:+.{k}f}".replace("-", "−")


# ------------------------------------------------------------------ descriptive tables
def ambiguities():
    return dict(head=["Point", "What the paper says", "Choice made here", "Alternative tested"], widths=[2.4, 4.9, 5.0, 3.3], left=[1, 2, 3], rows=[
        ["Eq. (1)", "Rounding brackets lost", "n = max(2, ⌈√f⌉)", "No"],
        ["Initial W_t", "Section III-B: 0.1·I; Section V: zeros", "0.1·I", "Yes (RQ4)"],
        ["TrA layer", "Called a “dot product”", "Matrix product z σ(W_t)", "Yes (RQ4): element-wise"],
        ["LayerNorm ε", "Not stated", "10⁻⁵ (PyTorch default)", "Yes (RQ4): 10⁻³ (Keras)"],
        ["Hadamard merge", "Eq. (4) writes ∏ s(i−1)·s(i)", "Product of all s(i), each used once", "No"],
        ["Concat merge", "Mapping from nf back to f not given", "One linear layer nf → f", "No"],
        ["Regression loss", "Not stated", "MSE on y standardised in the fold", "No"]])


def datasets():
    d = pd.read_csv(RES / "dataset_summary.csv").set_index("dataset")
    rows = []
    for k, n in DS.items():
        r = d.loc[k]
        c = r.task == "classification"
        rows.append([n, f"{int(r.n):,}", int(r.f), f"{r.n_over_f:.1f}", int(r.n_classes) if c else "regression",
                     f"{r.imbalance_ratio:.1f}" if c else "–", int(r.missing_cells), f"{r.majority_f1_weighted:.3f}" if c else "–",
                     int(r.ama_branches_n)])
    return dict(head=["Dataset", "Samples", "Features", "n/f", "Classes", "Imbalance", "Missing cells", "Baseline F1", "AMA branches"],
                widths=[2.4, 1.5, 1.6, 1.3, 1.9, 1.8, 1.5, 1.6, 1.6], rows=rows)


def synthetic():
    return dict(head=["Set", "How y is generated", "Irrelevant features", "Purpose"], widths=[3.7, 5.4, 3.5, 3.9], left=[1, 2, 3], rows=[
        ["`synth_cls`", "Logistic, weights 3 / 2.5 / 2 / 1.5 / 1", "15 independent noise", "Easiest case"],
        ["`synth_corr`", "Same", "10 noisy copies, 5 noise", "Cause versus correlation"],
        ["`synth_friedman_cls`", "Friedman #1, split at the median", "15 independent noise", "Nonlinear, with interaction"],
        ["`synth_friedman_reg`", "Friedman #1", "15 independent noise", "Same, regression"]])


def protocols():
    return dict(head=["", "Datasets", "Splitting", "Models", "Metrics"], widths=[1.1, 3, 4.6, 5.2, 2.7], left=[1, 2, 3, 4], rows=[
        ["RQ1", "4 classification", "Stratified 10-fold, 10 repeats", "4 AMA variants, 8 baselines as in the paper", "Weighted F1"],
        ["RQ2", "5 real", "Nested: 5 outer, 3 inner folds, 20 trials", "AMA and 7 tuned baselines, plus defaults", "Weighted F1, MAE"],
        ["RQ3", "4 synthetic, 5 real", "60/20/20, 10 seeds", "3 AMA variants, XGBoost, linear model", "Precision@5, deletion area"],
        ["RQ4", "5 real", "5-fold, 3 repeats", "AMA-add and 9 variants", "Weighted F1, MAE"]])


def code_modules():
    return dict(head=["Module", "Role"], widths=[4.6, 11.4], left=[1], rows=[
        ["`src/data/`", "Loading, exploratory analysis, synthetic data, preprocessing pipeline"],
        ["`src/models/ama.py`", "AMA architecture and variants with components removed; returns the attention values"],
        ["`src/models/train.py`", "Training loop with a scikit-learn interface"],
        ["`src/models/registry.py`", "Configuration of every model and the Optuna search spaces"],
        ["`src/eval/pipeline.py`", "Cross-validation, nested tuning, parallel execution, logging per fold"],
        ["`src/eval/stats.py`", "Nadeau–Bengio, Holm, Friedman and Nemenyi tests"],
        ["`src/interpret/`", "Importance methods, deletion curves, RQ3 experiments"],
        ["`tests/`", "58 unit tests: equations, leakage, statistics, pipeline"]])


# ------------------------------------------------------------------ RQ1
def rq1_table():
    d = pd.read_csv(RES / "rq1_table.csv")
    order = ["AMA-add", "AMA-avg", "AMA-concat", "AMA-hadamard", "LogReg", "SVM-RBF", "DT", "MLP", "RF", "XGBoost", "LightGBM", "CatBoost"]
    best = d.loc[d.groupby("dataset").f1.idxmax()].set_index("dataset").model
    rows = []
    for m in order:
        row = [m]
        for ds in CLS:
            r = d[(d.dataset == ds) & (d.model == m)].iloc[0]
            v = f"{r.f1:.3f}"
            row += [f"**{v}**" if best[ds] == m else v, f"{r.paper_f1:.3f}" if pd.notna(r.paper_f1) else "–"]
        rows.append(row)
    head = ["Model"] + [x for ds in CLS for x in (DS[ds], "paper")]
    return dict(head=head, rows=rows, widths=[2.6] + [1.95, 1.4] * 4, size=8.5)


def rq1_gap():
    """AMA configurations whose published value lies outside the confidence interval."""
    d = pd.read_csv(RES / "rq1_table.csv")
    d = d[d.model.str.startswith("AMA") & (d.in_ci.astype(str) != "True")].sort_values("diff")
    assert len(d) == 5
    return dict(head=["Dataset", "Variant", "Reproduced", "95% CI", "Range of 10 repeats", "Paper", "Difference"],
                widths=[2.2, 2.6, 1.3, 2.3, 2.8, 1.3, 1.7], left=[1], rows=[
        [DS[r.dataset], r.model, f"{r.f1:.3f}", f"{r.ci_lo:.3f}–{r.ci_hi:.3f}", f"{r.rep_min:.3f}–{r.rep_max:.3f}", f"{r.paper_f1:.3f}",
         sg(r["diff"])] for _, r in d.iterrows()])


# ------------------------------------------------------------------ RQ2
def rq2_scores():
    m, s = (pd.read_csv(RES / f"{n}.csv", index_col=0) for n in ("rq2_scores", "rq2_scores_std"))
    rk = pd.read_csv(RES / "rq2_ranks.csv", index_col=0).avg
    best = m.idxmax()
    rows = []
    for k in rk.sort_values().index:
        row = [k]
        for ds in DS:
            t = f"{abs(m.loc[k, ds]):.3f} ± {s.loc[k, ds]:.3f}"
            row.append(f"**{t}**" if best[ds] == k else t)
        rows.append(row + [f"{rk[k]:.1f}"])
    head = ["Model"] + [n + (" (MAE ↓)" if k == "california_housing" else "") for k, n in DS.items()] + ["Avg. rank"]
    return dict(head=head, rows=rows, widths=[3.4] + [2.5] * 5 + [1.2], size=9)


def rq2_tests():
    d = pd.read_csv(RES / "rq2_tests.csv")
    a, p = (d.pivot(index="baseline", columns="dataset", values=v) for v in ("ama_minus_baseline", "p_holm"))
    order = ["LogReg", "SVM-RBF", "MLP", "RF", "XGBoost", "LightGBM", "CatBoost"]
    return dict(head=["Baseline"] + list(DS.values()), size=9, widths=[2.2] + [2.8] * 5,
                rows=[[m] + [f"{sg(a.loc[m, ds])} ({pv(p.loc[m, ds])})" for ds in DS] for m in order])


def rq2_gain():
    d = pd.read_csv(RES / "rq2_tuning_gain.csv")
    g = d.pivot(index="model", columns="dataset", values="gain")
    n = d.pivot(index="model", columns="dataset", values="folds_improved")
    order = ["LogReg", "SVM-RBF", "MLP", "RF", "XGBoost", "LightGBM", "CatBoost", "AMA"]
    return dict(head=["Model"] + list(DS.values()), size=9, widths=[2.2] + [2.8] * 5,
                rows=[[m] + [f"{sg(g.loc[m, ds])} ({n.loc[m, ds]}/5)" for ds in DS] for m in order])


# ------------------------------------------------------------------ RQ3
MET = {"attention": "attention", "grad_input": "gradient×input", "permutation": "permutation", "shap": "SHAP", "coef": "|coefficient|"}


def _order():
    return [("AMA-add", "attention"), ("AMA-concat", "attention"), ("AMA-hadamard", "attention"), ("AMA-add", "grad_input"),
            ("AMA-add", "permutation"), ("XGBoost", "shap"), ("XGBoost", "permutation"), ("Linear", "coef")]


def rq3_truth():
    r = pd.read_csv(RES / "rq3_ground_truth.csv").groupby(["dataset", "model", "method"])[["precision5", "spearman"]].mean()
    return dict(head=["Model", "Method"] + list(SYN.values()), left=[1], size=9, widths=[2.9, 2.6] + [2.7] * 4, rows=[
        [m, MET[k]] + ["{:.2f} / {:.2f}".format(*r.loc[(ds, m, k)]) for ds in SYN] for m, k in _order()])


def rq3_deletion():
    d = pd.read_csv(RES / "rq3_deletion_auc.csv").set_index(["model", "dataset"]).loc["AMA-add"]
    t = pd.read_csv(RES / "rq3_deletion_tests.csv").set_index(["model", "dataset"]).loc["AMA-add"]
    rows = []
    for ds, n in {**SYN, **DS}.items():
        r = d.loc[ds]
        b = r.drop("random").idxmin()
        c = lambda k: f"**{r[k]:.3f}**" if k == b else f"{r[k]:.3f}"  # noqa: E731
        rows.append([n] + [c(k) for k in ("attention", "grad_input", "permutation", "xgb_shap", "random")] + [pv(t.loc[ds, "p_random"]), pv(t.loc[ds, "p_permutation"])])
    return dict(head=["Dataset", "Attention", "Grad×input", "Permutation", "SHAP (XGB)", "Random", "p: random", "p: permutation"],
                rows=rows, size=8.5, widths=[2.3, 1.9, 2.0, 2.3, 1.9, 1.9, 1.9, 2.3])


def rq3_table7():
    d = pd.read_csv(RES / "rq3_table7_summary.csv").set_index(["source", "method"])
    f = lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}"  # noqa: E731
    q = pd.read_csv(ROOT / "configs" / "paper_table7.csv").set_index("method")
    paper = {m: f"{r.f1_mean:.3f} ± {r.f1_std:.3f}" for m, r in q.iterrows()}
    rows = [[m, paper[m], f(d.loc[("paper_list", m)]), f(d.loc[("infold", m)])] for m in paper]
    rows += [["3 random features", "–", "–", f(d.loc[("reference", "random3")])], ["All 30 features", "–", "–", f(d.loc[("reference", "all30")])]]
    return dict(head=["Source of the top 3", "Reported in the paper", "Paper's lists, rerun", "Reselected in training folds"], rows=rows)


# ------------------------------------------------------------------ RQ4
def rq4_table():
    d = pd.read_csv(RES / "rq4_ablation.csv")
    v, p = (d.pivot(index="variant", columns="dataset", values=c) for c in ("diff", "p_holm"))
    lab = d.drop_duplicates("variant").set_index("variant").label
    base = d.drop_duplicates("dataset").set_index("dataset").base
    star = lambda a, b: sg(v.loc[a, b]) + ("*" if p.loc[a, b] < .05 else "")  # noqa: E731
    return dict(head=["Variant"] + list(DS.values()), size=9, widths=[4] + [2.4] * 5,
                rows=[["AMA-add (score)"] + [f"{base[ds]:.3f}" for ds in DS]] + [[lab[m]] + [star(m, ds) for ds in DS] for m in lab.index])


# ------------------------------------------------------------------ appendix
def search_spaces():
    return dict(head=["Model", "Hyperparameters and ranges"], widths=[2.4, 13.6], left=[1], rows=[
        ["LogReg / Ridge", "C ∈ [10⁻³, 100] log; for regression alpha ∈ [10⁻³, 100] log"],
        ["SVM-RBF", "C ∈ [10⁻², 100] log; gamma ∈ [10⁻⁴, 1] log"],
        ["RF", "trees 100–500 log; depth {none, 4, 8, 16}; min_samples_leaf 1–10; max_features {sqrt, 0.3, 0.6, 1.0}"],
        ["XGBoost", "trees 50–600 log; depth 2–8; learning rate [0.01, 0.3] log; subsample [0.5, 1]; colsample [0.3, 1]; min_child_weight [1, 20] log; reg_lambda [10⁻³, 10] log"],
        ["LightGBM", "trees 50–600 log; num_leaves 4–64 log; learning rate [0.01, 0.3] log; min_child_samples 3–50 log; subsample [0.5, 1]; colsample [0.3, 1]; reg_lambda [10⁻³, 10] log"],
        ["CatBoost", "trees 100–800 log; depth 3–8; learning rate [0.01, 0.3] log; l2_leaf_reg [1, 10] log"],
        ["MLP", "neurons per layer 8–256 log; 1–3 hidden layers; alpha [10⁻⁵, 1] log; learning rate [10⁻⁴, 10⁻²] log; epochs 50–300 log"],
        ["AMA", "merge {add, concat, Hadamard}; learning rate [10⁻⁴, 0.03] log; weight decay [10⁻⁶, 10⁻²] log; epochs 20–200 log"]])


def answers():
    return dict(head=["Question", "Answer", "Main evidence"], left=[1, 2], widths=[2.4, 5, 8.6], rows=[
        ["RQ1. Reproduction", "Partly: baselines match, AMA is lower than published", "22/24 baseline but only 11/16 AMA configurations match; AMA is 0.024 lower on average"],
        ["RQ2. Fair benchmark", "AMA is not the best model on any dataset", "Average rank 6.0 of 9; clearly worse than trees on California; Friedman p = 0.21"],
        ["RQ3. Faithfulness", "Informative, but not reliable on its own", "Precision@5 from 0.52 to 1.00; 25% top-3 overlap between seeds (Breast Cancer); Table VII not reproduced"],
        ["RQ4. Removing components", "Excitation helps on the large dataset, TrA does not help", "Without excitation MAE +0.098 (p < 0.001); without TrA F1 changes by −0.019 to +0.008"]])
