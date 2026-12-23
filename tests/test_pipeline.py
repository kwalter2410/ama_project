import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.data.loaders import load_dataset
from src.data.preprocess import make_preprocessor
from src.eval.pipeline import append_row, outer_splitter, prepare, run_cv
from src.models.registry import BASELINES, make_model


def test_scaler_is_fit_on_train_fold_only():
    """Leakage guard: the scaler's mean_ must equal the training-fold mean, not the full-data mean."""
    ds = load_dataset("breast_cancer")
    tr, te = next(outer_splitter(ds.task, 5, 1, 42).split(ds.X, ds.y))
    pipe = Pipeline([("prep", make_preprocessor(ds)), ("model", make_model("LogReg"))])
    pipe.fit(ds.X.iloc[tr], ds.y[tr])
    scaler = pipe.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_, ds.X.iloc[tr].mean().to_numpy())
    assert not np.allclose(scaler.mean_, ds.X.mean().to_numpy())


def test_heart_onehot_and_impute_inside_fold():
    ds = load_dataset("heart_disease")
    Xt = make_preprocessor(ds).fit_transform(ds.X)
    assert not np.isnan(Xt).any() and Xt.shape[1] > ds.X.shape[1]


def test_paper_protocol_keeps_id_and_prescales():
    ds, X, _ = prepare("breast_cancer", "paper")
    assert X.shape[1] == 31  # 30 feature + ID
    np.testing.assert_allclose(X.mean(0), 0, atol=1e-8)  # scaled on the full data


def test_all_baselines_fit(tmp_path):
    df = run_cv("heart_disease", BASELINES, n_splits=2, log_csv=tmp_path / "log.csv", verbose=False)
    assert len(df) == 2 * len(BASELINES) and df.f1_weighted.between(0, 1).all()


def test_nested_tuning_and_resume(tmp_path):
    log = tmp_path / "log.csv"
    run_cv("synth_cls", ["LogReg", "XGBoost"], n_splits=2, tune_models=True, n_trials=2,
           log_csv=log, verbose=False)
    d = pd.read_csv(log)
    assert d.tuned.all() and d.params.str.contains("C|n_estimators").all()
    again = run_cv("synth_cls", ["LogReg", "XGBoost"], n_splits=2, tune_models=True, n_trials=2,
                   log_csv=log, verbose=False)
    assert again.empty  # already in the log -> skipped


def test_arrhythmia_rare_classes_ok(tmp_path):
    df = run_cv("arrhythmia", ["XGBoost"], n_splits=3, log_csv=tmp_path / "l.csv", verbose=False)
    assert len(df) == 3


def test_regression_cv(tmp_path):
    df = run_cv("synth_friedman_reg", ["LogReg", "AMA-add"], n_splits=2, verbose=False,
                model_kwargs={"AMA-add": {"epochs": 3, "device": "cpu"}})
    assert {"mae", "rmse", "r2"} <= set(df.columns)


def test_parallel_equals_serial(tmp_path):
    """Parallel runs must give exactly the same results as sequential runs."""
    kw = dict(n_splits=2, verbose=False, model_kwargs={"AMA-add": {"epochs": 3, "device": "cpu"}})
    key = ["model", "fold"]
    a = run_cv("heart_disease", ["LogReg", "AMA-add"], **kw).sort_values(key)
    b = run_cv("heart_disease", ["LogReg", "AMA-add"], n_workers=2, log_csv=tmp_path / "p.csv", **kw).sort_values(key)
    np.testing.assert_allclose(a.f1_weighted, b.f1_weighted, atol=1e-9)


def test_mixed_tasks_share_one_log(tmp_path):
    """Classification and regression share one file: every metric must land in its own column (a past bug)."""
    log = tmp_path / "log.csv"
    run_cv("heart_disease", ["LogReg"], n_splits=2, log_csv=log, verbose=False)
    r = run_cv("california_housing", ["LogReg"], n_splits=2, log_csv=log, verbose=False)
    d = pd.read_csv(log).set_index("dataset")
    assert d.loc["california_housing", "mae"].tolist() == pytest.approx(r.mae.tolist())
    assert d.loc["california_housing", "f1_weighted"].isna().all() and d.loc["heart_disease", "mae"].isna().all()
    assert d.loc["california_housing", "seed"].eq(42).all()
    # an old file with classification columns only -> extended, not misaligned
    old = tmp_path / "old.csv"
    d.loc[["heart_disease"]].reset_index().drop(columns=["mae", "rmse", "r2"]).to_csv(old, index=False)
    append_row(old, r.iloc[0].to_dict())
    o = pd.read_csv(old)
    assert o.mae.iloc[-1] == pytest.approx(r.mae.iloc[0]) and o.tag.notna().sum() == 0
