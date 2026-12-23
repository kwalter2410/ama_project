"""Synthetic data with ground truth for RQ3 (faithfulness of attention).

For each set we know which features really determine y (`informative`) and their "true"
importance (`true_importance`, used for the Spearman correlation with learned importance).
Columns are shuffled with the seed, so column position does not reveal the answer.

    synth_cls          : linear logistic, 5 informative (weights 3,2.5,2,1.5,1) + 15 noise features
    synth_friedman_cls : Friedman #1 (sin(pi x1 x2), (x3-.5)^2, x4, x5), split at the median
    synth_friedman_reg : Friedman #1, regression
    synth_corr         : synth_cls + 2 noisy copies of each true feature (rho ~ 0.95)
                                              -> copies correlate with y but do NOT cause it (like radius/perimeter/area in BC)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.loaders import Dataset

N_SAMPLES = 2000
SEED = 42


def _shuffle_columns(X: pd.DataFrame, rng) -> pd.DataFrame:
    return X[list(rng.permutation(X.columns))]


def _linear(n, rng, n_noise=15):
    w = np.array([3.0, 2.5, 2.0, 1.5, 1.0])
    Xi = rng.standard_normal((n, len(w)))
    logit = Xi @ w / np.sqrt((w**2).sum()) * 2.5  # rescale so that the task is not too easy
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    cols = {f"inf{j}": Xi[:, j] for j in range(len(w))}
    cols.update({f"noise{j}": rng.standard_normal(n) for j in range(n_noise)})
    imp = {f"inf{j}": float(w[j]) for j in range(len(w))}
    return pd.DataFrame(cols), y, imp


def _friedman(n, rng, n_noise=15):
    U = rng.uniform(size=(n, 5 + n_noise))
    x = U.T
    f = 10 * np.sin(np.pi * x[0] * x[1]) + 20 * (x[2] - 0.5) ** 2 + 10 * x[3] + 5 * x[4]
    y = f + rng.standard_normal(n)
    names = [f"inf{j}" for j in range(5)] + [f"noise{j}" for j in range(n_noise)]
    # "true" importance = variance of each additive component (x1 and x2 share the sine term equally)
    s = 10 * np.sin(np.pi * x[0] * x[1])
    imp = {"inf0": s.var() / 2, "inf1": s.var() / 2, "inf2": (20 * (x[2] - 0.5) ** 2).var(),
           "inf3": (10 * x[3]).var(), "inf4": (5 * x[4]).var()}
    return pd.DataFrame(U, columns=names), y, imp


def make_synthetic(name: str, n: int = N_SAMPLES, seed: int = SEED) -> Dataset:
    rng = np.random.default_rng(seed)
    if name == "synth_cls":
        X, y, imp = _linear(n, rng)
        task = "classification"
    elif name == "synth_corr":
        X, y, imp = _linear(n, rng, n_noise=5)
        for j in range(5):  # 2 highly correlated copies with no causal link to y
            for k in range(2):
                X[f"dup{j}_{k}"] = X[f"inf{j}"] + 0.33 * rng.standard_normal(n)
        task = "classification"
    elif name == "synth_friedman_cls":
        X, f, imp = _friedman(n, rng)
        y = (f > np.median(f)).astype(np.int64)
        task = "classification"
    elif name == "synth_friedman_reg":
        X, y, imp = _friedman(n, rng)
        task = "regression"
    else:
        raise KeyError(name)
    X = _shuffle_columns(X, rng)
    imp = {k: float(v) for k, v in imp.items()}
    return Dataset(name, X.astype(float), y, task,
                   class_names=["0", "1"] if task == "classification" else [],
                   informative=list(imp), true_importance=imp,
                   notes=f"synthetic, {len(imp)} informative / {X.shape[1]} features, seed={seed}")


SYNTHETIC = ["synth_cls", "synth_corr", "synth_friedman_cls", "synth_friedman_reg"]


def load_synthetic(name: str) -> Dataset:
    return make_synthetic(name)


if __name__ == "__main__":  # python -m src.data.synthetic -> save the ground-truth table
    from src.data.loaders import ROOT

    rows = []
    for nm in SYNTHETIC:
        d = make_synthetic(nm)
        bal = f"{d.y.mean():.2f}" if d.task == "classification" else "-"
        print(f"{nm:<20} X={d.X.shape} task={d.task} pos_rate={bal} informative={d.informative}")
        for c in d.X.columns:
            rows.append({"dataset": nm, "feature": c, "column_index": list(d.X.columns).index(c),
                         "informative": c in d.informative, "true_importance": d.true_importance.get(c, 0.0)})
    out = ROOT / "results" / "synthetic_ground_truth.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)
