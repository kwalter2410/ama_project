"""Smoke test: train AMA on Breast Cancer with a single stratified 80/20 split (seed 42).

Compared with Logistic Regression under the same preprocessing, to check that F1 is plausible.
Run: python -m src.eval.quick_run
"""
import time

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.loaders import ROOT, load_dataset
from src.data.preprocess import make_preprocessor
from src.models.ama import MERGES
from src.models.train import AMAClassifier, get_device
from src.viz import INK2, SERIES, save, setup


def main():
    setup()
    ds = load_dataset("breast_cancer")
    Xtr, Xte, ytr, yte = train_test_split(ds.X, ds.y, test_size=0.2, stratify=ds.y, random_state=42)
    print("device:", get_device())
    rows, curves = [], {}
    models = {f"AMA-{m}": AMAClassifier(merge=m, verbose=(m == "add")) for m in MERGES}
    models["LogReg"] = LogisticRegression(max_iter=2000)
    for name, est in models.items():
        pipe = Pipeline([("prep", make_preprocessor(ds)), ("model", est)])
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        rows.append({"model": name, "f1_weighted": f1_score(yte, pred, average="weighted"),
                     "accuracy": accuracy_score(yte, pred), "fit_seconds": time.perf_counter() - t0})
        if name.startswith("AMA"):
            curves[name] = est.history_
        print(rows[-1])
    df = pd.DataFrame(rows).round(4)
    df.to_csv(ROOT / "results" / "quick_run_breast_cancer.csv", index=False)
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for i, (name, h) in enumerate(curves.items()):
        ax.plot(h, color=SERIES[i], lw=1.6, label=name)
        ax.annotate(name, (len(h) - 1, h[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=INK2, va="center")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("train loss (log)")
    ax.legend(loc="upper right")
    ax.set_title("AMA on Breast Cancer: training loss by merge type", loc="left")
    print(save(fig, "quick_run_bc_loss.png"))


if __name__ == "__main__":
    main()
