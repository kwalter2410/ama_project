"""Evaluation pipeline: (nested) cross-validation, preprocessing fitted INSIDE each fold, CSV logging.

    run_cv(dataset, models, ...) -> DataFrame, one row per (repeat, outer fold, model)

* Outer loop: (Repeated)StratifiedKFold (classification) / KFold (regression), shuffled, fixed seed.
* Inner loop (tune=True): Optuna TPE, `n_trials` trials, each scored by `n_inner`-fold CV
  on the training part of the outer fold ONLY -> the test fold is never seen.
* Preprocessing (impute/scale/one-hot) lives in the sklearn Pipeline -> refitted in every fold.
* protocol="paper": mimics the paper's procedure in order to measure leakage:
  impute+scale+one-hot fitted on the FULL data before splitting, and Breast Cancer keeps its ID column.
* Log: each fold appends one row to the CSV as soon as it finishes (reruns skip rows already there).
"""
from __future__ import annotations

import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import (KFold, RepeatedKFold, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.data.loaders import load_breast_cancer, load_dataset
from src.data.preprocess import make_preprocessor
from src.models.registry import SEARCH_SPACES, make_model

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", message="The least populated class")  # a 2-sample class in Arrhythmia
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.metrics")
# The paper's MLP stops at 150 iterations (kept on purpose) -> the convergence warning is expected
warnings.filterwarnings("ignore", message="Stochastic Optimizer: Maximum iterations")


def scores(task, y_true, y_pred) -> dict:
    if task == "classification":
        return {"f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
                "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
                "accuracy": accuracy_score(y_true, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred)}
    return {"mae": mean_absolute_error(y_true, y_pred),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": r2_score(y_true, y_pred)}


def outer_splitter(task, n_splits, n_repeats, seed):
    if task == "classification":
        if n_repeats > 1:
            return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if n_repeats > 1:
        return RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def prepare(dataset: str, protocol: str):
    """Return (ds, X, prep). With protocol 'paper', X is already preprocessed on the full data (leaky)."""
    if protocol == "clean":
        ds = load_dataset(dataset)
        return ds, ds.X, make_preprocessor(ds)
    if protocol == "paper":
        ds = load_breast_cancer(keep_id=True) if dataset == "breast_cancer" else load_dataset(dataset)
        X_all = make_preprocessor(ds).fit_transform(ds.X)  # fitted on the FULL data: leakage
        return ds, np.asarray(X_all), FunctionTransformer()  # inside the fold: nothing left to do
    raise ValueError(protocol)


def tune(pipe, X, y, task, model_name, n_inner, n_trials, seed, timeout=None):
    """Inner loop: Optuna maximises the CV score on the training part of the outer fold."""
    space = SEARCH_SPACES[model_name]
    cv = (StratifiedKFold if task == "classification" else KFold)(n_inner, shuffle=True, random_state=seed)
    scoring = "f1_weighted" if task == "classification" else "neg_mean_absolute_error"

    def objective(trial):
        params = {f"model__{k}": v for k, v in space(trial, task).items()}
        p = clone(pipe).set_params(**params)
        return cross_val_score(p, X, y, cv=cv, scoring=scoring, error_score=np.nan).mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    best = {f"model__{k}": v for k, v in space(optuna.trial.FixedTrial(study.best_params), task).items()}
    return best, study.best_value, len(study.trials)


# Fixed columns for every log. Classification and regression have different metrics but share a file;
# appending raw dicts would silently misalign the regression rows.
LOG_COLUMNS = ["dataset", "model", "protocol", "tuned", "repeat", "fold", "n_train", "n_test",
               "f1_weighted", "f1_macro", "accuracy", "balanced_accuracy", "mae", "rmse", "r2",
               "inner_best", "n_trials", "fit_seconds", "seconds", "params", "tag", "seed", "time"]


def append_row(log_csv: Path, row: dict):
    """Append one row following the file's header; if an old file lacks columns, extend its header first."""
    if not log_csv.exists():
        cols = LOG_COLUMNS
        pd.DataFrame(columns=cols).to_csv(log_csv, index=False)
    else:
        cols = list(pd.read_csv(log_csv, nrows=0).columns)
        if any(pd.notna(v) and k not in cols for k, v in row.items()):
            pd.read_csv(log_csv).reindex(columns=LOG_COLUMNS).to_csv(log_csv, index=False)
            cols = LOG_COLUMNS
    pd.DataFrame([row]).reindex(columns=cols).to_csv(log_csv, mode="a", header=False, index=False)


def _done_keys(log_csv: Path) -> set:
    if not log_csv.exists():
        return set()
    d = pd.read_csv(log_csv)
    return set(zip(d.dataset, d.model, d.protocol, d.tuned, d.repeat, d.fold))


def _run_fold(dataset, name, k, n_splits, n_repeats, tuned, n_inner, n_trials, timeout,
              protocol, seed, tag, n_jobs, kwargs) -> dict:
    """One (outer fold, model): tune (if asked) -> fit on train -> score on test. Returns one log row."""
    ds, X, prep = prepare(dataset, protocol)
    y = ds.y
    tr, te = list(outer_splitter(ds.task, n_splits, n_repeats, seed).split(X, y))[k]
    take = (lambda idx: X.iloc[idx]) if isinstance(X, pd.DataFrame) else (lambda idx: X[idx])
    rep, fold = divmod(k, n_splits)
    est = make_model(name, ds.task, seed=seed + rep, n_jobs=n_jobs)
    if kwargs:
        est.set_params(**kwargs)
    pipe = Pipeline([("prep", clone(prep)), ("model", est)])
    t0 = time.perf_counter()
    best, inner, n_done = {}, np.nan, 0
    if tuned:
        best, inner, n_done = tune(pipe, take(tr), y[tr], ds.task, name, n_inner, n_trials, seed + k, timeout)
        pipe.set_params(**best)
    t1 = time.perf_counter()
    pipe.fit(take(tr), y[tr])
    fit_s = time.perf_counter() - t1
    pred = pipe.predict(take(te))
    return {"dataset": dataset, "model": name, "protocol": protocol, "tuned": tuned,
            "repeat": rep, "fold": fold, "n_train": len(tr), "n_test": len(te),
            **scores(ds.task, y[te], pred), "inner_best": inner, "n_trials": n_done,
            "fit_seconds": round(fit_s, 3), "seconds": round(time.perf_counter() - t0, 3),
            "params": json.dumps({p.replace("model__", ""): v for p, v in best.items()}, default=str),
            "tag": tag, "seed": seed, "time": datetime.now().isoformat(timespec="seconds")}


def run_cv(dataset: str, models: list[str], n_splits: int = 5, n_repeats: int = 1,
           tune_models: bool = False, n_inner: int = 3, n_trials: int = 20,
           protocol: str = "clean", seed: int = 42, log_csv: str | Path | None = None,
           model_kwargs: dict | None = None, tag: str = "", verbose: bool = True,
           n_workers: int = 1, timeout: float | None = None, device: str = "cpu") -> pd.DataFrame:
    """n_workers > 1: run folds in parallel (one CPU thread per process, AMA on `device`);
    only the parent process writes the CSV."""
    log_csv = Path(log_csv) if log_csv else None
    done = _done_keys(log_csv) if log_csv else set()
    task = prepare(dataset, "clean")[0].task
    jobs = []
    for name in models:
        tuned = bool(tune_models and name in SEARCH_SPACES)
        for k in range(n_splits * n_repeats):
            if (dataset, name, protocol, tuned, *divmod(k, n_splits)) not in done:
                jobs.append((dataset, name, k, n_splits, n_repeats, tuned, n_inner, n_trials, timeout,
                             protocol, seed, tag, 1 if n_workers > 1 else -1, (model_kwargs or {}).get(name)))
    rows = []

    def record(row):
        rows.append(row)
        if log_csv:  # write immediately, so an interruption loses nothing
            append_row(log_csv, row)
        if verbose:
            m = "f1_weighted" if task == "classification" else "mae"
            print(f"[{dataset}|{row['model']}|{protocol}{'|tuned' if row['tuned'] else ''}] rep {row['repeat']} "
                  f"fold {row['fold']}: {m}={row[m]:.4f} ({row['seconds']:.1f}s)", flush=True)

    if n_workers <= 1:
        for j in jobs:
            record(_run_fold(*j))
    elif jobs:
        env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "AMA_DEVICE": device}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            with ProcessPoolExecutor(n_workers) as ex:
                for fu in as_completed([ex.submit(_run_fold, *j) for j in jobs]):
                    try:
                        record(fu.result())
                    except Exception as e:  # one failing fold must not stop the others; a rerun retries it
                        print(f"ERROR [{dataset}] {type(e).__name__}: {e}", flush=True)
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return pd.DataFrame(rows)
