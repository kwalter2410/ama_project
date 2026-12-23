"""RQ1, reproduction (first version): does our AMA reach the weighted F1 of the paper's Table II?

Design:
  * 4 datasets that appear in Table II: breast_cancer, heart_disease, diabetic_retinopathy, arrhythmia.
  * Stratified 10-fold × 3 repeats (superseded by the 10-fold × 10 run in run_all.py / analyze.py).
  * 4 AMA variants (W_t = 0.1·I) and 8 baselines configured as in the paper.
  * protocol "clean": preprocessing inside the fold, ID dropped.
      protocol "paper": scaling on the full data, Breast Cancer keeps its ID (measures leakage).

Run:
  python -m src.eval.rq1 run --group ama        # GPU
  python -m src.eval.rq1 run --group baselines  # CPU (can run alongside the command above)
  python -m src.eval.rq1 run --group paper      # protocol paper
  python -m src.eval.rq1 analyze                # table + figure against Table II
"""
import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loaders import ROOT
from src.eval.pipeline import run_cv
from src.models.registry import AMA_NAMES, BASELINES
from src.viz import INK2, SERIES, save, setup

DATASETS = ["breast_cancer", "heart_disease", "diabetic_retinopathy", "arrhythmia"]
RES = ROOT / "results"
LOGS = {"ama": RES / "rq1_ama_log.csv", "baselines": RES / "rq1_baselines_log.csv",
        "paper": RES / "rq1_paper_protocol_log.csv"}
N_SPLITS, N_REPEATS = 10, 3
PAPER_NAME = {"AMA-hadamard": "AMA-mul"}  # column name in Table II


def run(group: str, datasets=DATASETS):
    models = {"ama": AMA_NAMES, "baselines": BASELINES,
              "paper": ["AMA-add", "AMA-hadamard", "XGBoost", "RF"]}[group]
    protocol = "paper" if group == "paper" else "clean"
    for d in datasets:
        t0 = time.perf_counter()
        run_cv(d, models, n_splits=N_SPLITS, n_repeats=N_REPEATS, protocol=protocol,
               log_csv=LOGS[group], tag="rq1", verbose=False)
        print(f"[{group}] {d} done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def _load_logs() -> pd.DataFrame:
    return pd.concat([pd.read_csv(p) for p in LOGS.values() if p.exists()], ignore_index=True)


def analyze():
    setup()
    logs = _load_logs()
    paper = pd.read_csv(ROOT / "configs" / "paper_table2.csv")
    # mean/std over folds (the way the paper seems to report "± std"), and std between repeats
    g = logs.groupby(["dataset", "model", "protocol"])
    summ = g.f1_weighted.agg(["mean", "std", "count"]).reset_index()
    rep = (logs.groupby(["dataset", "model", "protocol", "repeat"]).f1_weighted.mean()
           .groupby(["dataset", "model", "protocol"]).std().rename("std_between_repeats").reset_index())
    summ = summ.merge(rep, on=["dataset", "model", "protocol"])
    summ["paper_model"] = summ.model.map(lambda m: PAPER_NAME.get(m, m))
    summ = summ.merge(paper.rename(columns={"model": "paper_model", "f1_mean": "paper_f1", "f1_std": "paper_std"}),
                      on=["dataset", "paper_model"], how="left")
    summ["diff_vs_paper"] = summ["mean"] - summ["paper_f1"]
    # is the paper's value within ±1.96·SE of ours (SE over folds)?
    se = summ["std"] / np.sqrt(summ["count"])
    summ["paper_within_95ci"] = (summ["paper_f1"] - summ["mean"]).abs() <= 1.96 * se
    summ = summ.drop(columns="paper_model").round(4)
    summ.to_csv(RES / "rq1_summary.csv", index=False)

    clean = summ[summ.protocol == "clean"]
    # rank within each dataset (1 = best), ours vs paper
    clean = clean.assign(rank_ours=clean.groupby("dataset")["mean"].rank(ascending=False),
                         rank_paper=clean.groupby("dataset")["paper_f1"].rank(ascending=False))
    clean.to_csv(RES / "rq1_summary_clean.csv", index=False)
    print(clean[["dataset", "model", "mean", "std", "paper_f1", "diff_vs_paper", "paper_within_95ci",
                 "rank_ours", "rank_paper"]].to_string(index=False))

    # effect of the protocol (leakage): paper - clean, same model, same fold
    piv = summ.pivot_table(index=["dataset", "model"], columns="protocol", values="mean").dropna()
    if not piv.empty:
        piv["paper_minus_clean"] = piv["paper"] - piv["clean"]
        piv.round(4).to_csv(RES / "rq1_protocol_effect.csv")
        print("\nProtocol effect (paper - clean):\n", piv.round(4).to_string())

    _plot(clean)
    return summ


def _plot(clean: pd.DataFrame):
    order = AMA_NAMES + [b for b in BASELINES]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(15, 4.6), sharey=True)
    for ax, d in zip(axes, DATASETS):
        sub = clean[clean.dataset == d].set_index("model").reindex(order)
        y = np.arange(len(order))[::-1]
        ax.errorbar(sub["mean"], y, xerr=sub["std"], fmt="o", color=SERIES[0], ms=5,
                    elinewidth=1, capsize=0, label="our implementation (10-fold×3, clean)")
        has = sub["paper_f1"].notna()
        ax.scatter(sub.loc[has, "paper_f1"], y[has.to_numpy()], marker="D", s=26,
                   facecolor="white", edgecolor=SERIES[1], linewidth=1.6, zorder=3, label="paper, Table II")
        ax.set_title(d.replace("_", " "), loc="left")
        ax.set_yticks(y, order)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("F1-weighted")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=2)
    fig.suptitle("RQ1: weighted F1, reproduction vs paper (bars = ±1 std over folds)",
                 x=0.01, ha="left", y=1.06, fontsize=12, fontweight="bold", color="#191919")
    fig.text(0.01, -0.02, "LightGBM and LogReg are not in Table II. Hadamard ↔ 'Mul' in the paper.",
             fontsize=8, color=INK2)
    fig.tight_layout()
    print(save(fig, "rq1_reproduction.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--group", choices=list(LOGS), default="ama")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    a = ap.parse_args()
    run(a.group, a.datasets) if a.cmd == "run" else analyze()
