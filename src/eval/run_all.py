"""Run all RQ1, RQ2, RQ4 experiments in priority order, in parallel on the CPU.

    python -m src.eval.run_all [--stages rq1_ama rq2 ...] [--workers 8] [--hours 6]

* Each fold is written to a CSV in results/ as soon as it finishes. Rerunning skips finished folds.
* AMA on Arrhythmia (f=261) is limited by RAM bandwidth when run in parallel on the CPU (53 s/fit), so it
  runs separately with `--gpu --workers 3`, writing to <log>_gpu.csv. Both commands can run at once.
* After --hours hours no new configuration is started (running folds still finish).
"""
import argparse
import time

from src.data.loaders import ROOT
from src.eval.pipeline import run_cv
from src.models.registry import ABLATIONS, AMA_NAMES, BASELINES

RES = ROOT / "results"
CLS = ["breast_cancer", "heart_disease", "diabetic_retinopathy", "arrhythmia"]
ALL = CLS + ["california_housing"]
TUNED = [m for m in BASELINES if m != "DT"] + ["AMA"]
TRIAL_TIMEOUT = 2400  # seconds for tuning one outer fold; the number of trials actually run is stored in column n_trials

# stage -> (datasets, models, run_cv arguments)
STAGES = {
    # RQ1: 10-fold x 10 repeats as in the paper (the earlier 3-repeat GPU run is kept in rq1_*_log.csv)
    "rq1_ama": (CLS, AMA_NAMES, dict(n_splits=10, n_repeats=10, log_csv=RES / "rq1x10_ama_log.csv")),
    "rq1_paper": (CLS, ["AMA-add", "AMA-hadamard", "XGBoost", "RF"],
                  dict(n_splits=10, n_repeats=10, protocol="paper", log_csv=RES / "rq1x10_paper_log.csv")),
    # RQ4: ablation, 5-fold x 3
    "rq4": (ALL, AMA_NAMES + list(ABLATIONS), dict(n_splits=5, n_repeats=3, log_csv=RES / "rq4_log.csv")),
    # RQ2: nested CV with 5 outer folds, 3 inner folds, 20 trials; plus untuned versions on the same folds
    "rq2_default": (ALL, BASELINES + ["AMA-add"], dict(n_splits=5, log_csv=RES / "rq2_log.csv")),
    "rq2": (ALL, TUNED, dict(n_splits=5, tune_models=True, n_trials=20, n_inner=3,
                             timeout=TRIAL_TIMEOUT, log_csv=RES / "rq2_log.csv")),
    "rq1_baselines": (CLS, BASELINES, dict(n_splits=10, n_repeats=10, log_csv=RES / "rq1x10_baselines_log.csv")),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--gpu", action="store_true", help="run only AMA on Arrhythmia, on the GPU")
    a = ap.parse_args()
    start = time.time()
    for stage in a.stages:
        datasets, models, kw = STAGES[stage]
        kw = dict(kw, device="cuda" if a.gpu else "cpu")
        if a.gpu:
            kw["log_csv"] = kw["log_csv"].with_name(kw["log_csv"].stem + "_gpu.csv")
        for d in datasets:
            if time.time() - start > a.hours * 3600:
                print(f"SKIP {stage}/{d}: over the {a.hours} h limit", flush=True)
                continue
            on_gpu = [m for m in models if d == "arrhythmia" and m.startswith("AMA")]
            todo = on_gpu if a.gpu else [m for m in models if m not in on_gpu]
            if not todo:
                continue
            t0 = time.time()
            run_cv(d, todo, n_workers=a.workers, tag=stage, verbose=False, **kw)
            print(f"DONE {stage}/{d} in {(time.time() - t0) / 60:.1f} min "
                  f"(total {(time.time() - start) / 60:.0f} min)", flush=True)
    print("ALL FINISHED", flush=True)
