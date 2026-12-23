"""RQ3, faithfulness: does AMA's attention point to the features that really matter?

    python -m src.interpret.rq3 run        # A+B: importance scores and deletion curves, 10 seeds
    python -m src.interpret.rq3 stability  # C: change only the initialisation seed, keep the data
    python -m src.interpret.rq3 table7     # D: re-check Table VII (SVM on the top-3 features of BC)

A. Synthetic data: compare importance with the ground truth (precision@5, AUROC, Spearman).
B. Deletion curves on the SAME AMA model with several feature rankings.
60/20/20 split: fit / explain / evaluate. Importance is computed on "explain", deletion is scored on "evaluate".
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.loaders import ROOT, load_dataset
from src.data.preprocess import make_preprocessor
from src.data.synthetic import SYNTHETIC, make_synthetic
from src.interpret import methods as M
from src.models.registry import make_model

RES = ROOT / "results"
REAL = ["breast_cancer", "heart_disease", "diabetic_retinopathy", "arrhythmia", "california_housing"]
MERGES = ["add", "concat", "hadamard"]  # avg ≡ add
N_SEEDS, N_RANDOM = 10, 20


def split(ds, seed):
    """60/20/20. Classes with < 5 samples cannot be stratified -> grouped together for splitting only."""
    strat = None
    if ds.task == "classification":
        cnt = np.bincount(ds.y)
        strat = np.where(cnt[ds.y] < 5, -1, ds.y)
    idx = np.arange(len(ds.y))
    fit, rest = train_test_split(idx, test_size=0.4, random_state=seed, stratify=strat)
    s2 = None
    if strat is not None:
        s2 = strat[rest]
        v, c = np.unique(s2, return_counts=True)
        s2 = np.where(np.isin(s2, v[c < 2]), 0, s2)
    exp, ev = train_test_split(rest, test_size=0.5, random_state=seed, stratify=s2)
    return fit, exp, ev


def one_seed(name, seed):
    """One (dataset, seed): fit the models, compute all importance vectors and deletion curves."""
    ds = make_synthetic(name, seed=1000 + seed) if name.startswith("synth_") else load_dataset(name)
    fit, exp, ev = split(ds, seed)
    prep = make_preprocessor(ds)
    Xf = np.asarray(prep.fit_transform(ds.X.iloc[fit]), dtype=np.float64)
    feats = list(prep.get_feature_names_out())
    Xe, Xv = (np.asarray(prep.transform(ds.X.iloc[i]), dtype=np.float64) for i in (exp, ev))
    yf, ye, yv = ds.y[fit], ds.y[exp], ds.y[ev]
    rng = np.random.default_rng(seed)

    imp, models = {}, {}
    for m in MERGES:
        a = models[f"AMA-{m}"] = make_model(f"AMA-{m}", ds.task, seed=seed).fit(Xf, yf)
        imp[f"AMA-{m}", "attention"] = M.ama_attention(a, Xe)
        imp[f"AMA-{m}", "grad_input"] = M.ama_grad_input(a, Xe)
        imp[f"AMA-{m}", "permutation"] = M.permutation(a, Xe, ye, ds.task, seed=seed)
    x = models["XGBoost"] = make_model("XGBoost", ds.task, seed=seed, n_jobs=1).fit(Xf, yf)
    imp["XGBoost", "shap"] = M.tree_shap(x, Xe)
    imp["XGBoost", "permutation"] = M.permutation(x, Xe, ye, ds.task, seed=seed)
    lin = models["Linear"] = make_model("LogReg", ds.task, seed=seed).fit(Xf, yf)
    imp["Linear", "coef"] = M.linear_coef(lin)

    rows_imp = [dict(dataset=name, seed=seed, model=mo, method=me, feature=fn, importance=v)
                for (mo, me), vec in imp.items() for fn, v in zip(feats, vec)]
    rows_perf = [dict(dataset=name, seed=seed, model=mo, score=M.performance(ds.task, yv, mdl.predict(Xv)))
                 for mo, mdl in models.items()]

    rows_del = []
    for m in MERGES:
        mdl = models[f"AMA-{m}"]
        orders = {me: np.argsort(-imp[f"AMA-{m}", me], kind="stable") for me in ("attention", "grad_input", "permutation")}
        orders["xgb_shap"] = np.argsort(-imp["XGBoost", "shap"], kind="stable")
        curves = {k: M.deletion_curve(mdl, Xv, yv, ds.task, o) for k, o in orders.items()}
        curves["random"] = np.mean([M.deletion_curve(mdl, Xv, yv, ds.task, rng.permutation(len(feats)))
                                    for _ in range(N_RANDOM)], axis=0)
        rows_del += [dict(dataset=name, seed=seed, model=f"AMA-{m}", method=k, n_removed=i, n_features=len(feats),
                          score=s, auc=M.curve_auc(c)) for k, c in curves.items() for i, s in enumerate(c)]
    return rows_imp, rows_perf, rows_del


def init_only(name, seed):
    """Keep the data and the split fixed (seed 0), change only AMA's seed."""
    ds = make_synthetic(name, seed=1000) if name.startswith("synth_") else load_dataset(name)
    fit, exp, _ = split(ds, 0)
    prep = make_preprocessor(ds)
    Xf, Xe = np.asarray(prep.fit_transform(ds.X.iloc[fit])), np.asarray(prep.transform(ds.X.iloc[exp]))
    a = make_model("AMA-add", ds.task, seed=seed).fit(Xf, ds.y[fit])
    vecs = {"attention": M.ama_attention(a, Xe), "grad_input": M.ama_grad_input(a, Xe),
            "permutation": M.permutation(a, Xe, ds.y[exp], ds.task, seed=0)}
    return [dict(dataset=name, seed=seed, method=k, feature=f, importance=v)
            for k, vec in vecs.items() for f, v in zip(prep.get_feature_names_out(), vec)]


# Top-3 lists published in the paper (Section VII-B); UCI suffixes 1/2/3 = mean/se/worst
PAPER_TOP3 = {"AMA-add": ["symmetry1", "area2", "texture3"],
              "RF": ["radius3", "concave_points3", "perimeter3"],
              "CatBoost": ["concave_points3", "area3", "texture3"],
              "XGBoost": ["perimeter3", "concave_points3", "radius3"]}


def table7_fold(k):
    """Linear SVM on the top-3 features. `infold`: features chosen from the training fold only (no leakage)."""
    ds = load_dataset("breast_cancer")
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=42)
    tr, te = list(cv.split(ds.X, ds.y))[k]
    cols, rows = list(ds.X.columns), []

    def svm(features):
        p = make_pipeline(StandardScaler(), SVC(kernel="linear")).fit(ds.X.iloc[tr][features], ds.y[tr])
        return f1_score(ds.y[te], p.predict(ds.X.iloc[te][features]), average="weighted")

    for m, f3 in PAPER_TOP3.items():
        rows.append(dict(fold=k, source="paper_list", method=m, features="|".join(f3), f1=svm(f3)))
    sc = StandardScaler().fit(ds.X.iloc[tr])
    Xt = sc.transform(ds.X.iloc[tr])
    for m in PAPER_TOP3:
        mdl = make_model(m, seed=42, n_jobs=1).fit(Xt, ds.y[tr])
        v = M.ama_attention(mdl, Xt) if m.startswith("AMA") else M.unwrap(mdl).feature_importances_
        f3 = [cols[i] for i in np.argsort(-v)[:3]]
        rows.append(dict(fold=k, source="infold", method=m, features="|".join(f3), f1=svm(f3)))
    rng = np.random.default_rng(k)
    f3 = list(rng.choice(cols, 3, replace=False))
    rows.append(dict(fold=k, source="reference", method="random3", features="|".join(f3), f1=svm(f3)))
    rows.append(dict(fold=k, source="reference", method="all30", features="all", f1=svm(cols)))
    return rows


def _append(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def _pool(fn, jobs, sink, workers):
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", AMA_DEVICE="cpu")
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, *j): j for j in jobs}
        for fu in as_completed(futs):
            sink(fu.result())
            print("DONE", fn.__name__, futs[fu], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "stability", "table7"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.part == "run":
        paths = [RES / f"rq3_{n}.csv" for n in ("importance", "performance", "deletion")]
        # performance is written last, so it marks a seed as finished when resuming
        done = set(map(tuple, pd.read_csv(paths[1])[["dataset", "seed"]].drop_duplicates().values)) if paths[1].exists() else set()
        jobs = [(d, s) for d in SYNTHETIC + REAL for s in range(N_SEEDS) if (d, s) not in done]

        def sink(res):
            for i in (0, 2, 1):
                _append(paths[i], res[i])
        _pool(one_seed, jobs, sink, a.workers)
    elif a.part == "stability":
        p = RES / "rq3_init_stability.csv"
        p.unlink(missing_ok=True)
        _pool(init_only, [(d, s) for d in ["breast_cancer", "diabetic_retinopathy", "synth_cls", "synth_corr"]
                          for s in range(N_SEEDS)], lambda r: _append(p, r), a.workers)
    else:
        p = RES / "rq3_table7.csv"
        p.unlink(missing_ok=True)
        _pool(table7_fold, [(k,) for k in range(100)], lambda r: _append(p, r), a.workers)


if __name__ == "__main__":
    main()
