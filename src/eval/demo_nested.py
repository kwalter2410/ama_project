"""Short live demo of the RQ2 pipeline: nested cross-validation with Optuna tuning on Breast Cancer.

Same code as RQ2, with a smaller budget so it finishes in about a minute:
5 outer folds, 3 inner folds, 3 Optuna trials per outer fold (RQ2 uses 20). Nothing is written to results/.
Run: python -m src.eval.demo_nested            (add --models LogReg XGBoost AMA to choose models)
"""
import argparse
import time

from src.eval.pipeline import run_cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="breast_cancer")
    ap.add_argument("--models", nargs="+", default=["LogReg", "AMA"])
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    t = time.time()
    df = run_cv(a.dataset, a.models, n_splits=5, tune_models=True, n_inner=3, n_trials=a.trials,
                n_workers=a.workers, verbose=True)
    print("\nMean over the 5 outer folds (each score comes from a fold never used for tuning):")
    print(df.groupby("model")["f1_weighted"].agg(["mean", "std"]).round(3).to_string())
    print(f"\n{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
