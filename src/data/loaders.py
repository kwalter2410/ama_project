"""Load the 5 real datasets and cache them as CSV in data/raw/.

Each loader returns a `Dataset`:
    X          : pandas.DataFrame without ID columns, NOT scaled or imputed
                              (data-dependent preprocessing happens inside the folds, see src/eval/pipeline.py)
    y          : np.ndarray, labels encoded 0..K-1 (classification) or float (regression)
    task       : "classification" | "regression"
    cat_cols   : nominal categorical columns -> one-hot inside the fold (as in the paper)
    class_names: original class names, in encoding order

The steps done here do NOT depend on the train/test split (dropping IDs, dropping constant
columns, type conversion), so they do not leak information.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
TARGET = "__target__"


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    task: str
    cat_cols: list[str] = field(default_factory=list)
    class_names: list[str] = field(default_factory=list)
    notes: str = ""
    # synthetic data only: names of the features that really affect y, and their "true" weights
    informative: list[str] = field(default_factory=list)
    true_importance: dict[str, float] = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.class_names) if self.task == "classification" else 0


# ---------------------------------------------------------------- cache helpers
def _cached(name: str, fetch_fn) -> pd.DataFrame:
    """Read data/raw/<name>.csv if present, otherwise call fetch_fn() and cache the result."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{name}.csv"
    if path.exists():
        return pd.read_csv(path)
    df = fetch_fn()
    df.to_csv(path, index=False)
    return df


def _fetch_uci(uci_id: int) -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo

    d = fetch_ucirepo(id=uci_id)
    df = d.data.features.copy()
    if d.data.ids is not None:  # keep the ID in the cache (used only by protocol "paper"); the loader drops it
        for c in d.data.ids.columns:
            df[c] = d.data.ids[c].values
    df[TARGET] = d.data.targets.iloc[:, 0].values
    return df


def _encode_labels(y_raw: pd.Series, order=None) -> tuple[np.ndarray, list[str]]:
    """Encode labels as 0..K-1 following `order` (default: ascending)."""
    classes = list(order) if order is not None else sorted(y_raw.unique())
    mapping = {c: i for i, c in enumerate(classes)}
    return y_raw.map(mapping).to_numpy(dtype=np.int64), [str(c) for c in classes]


# ---------------------------------------------------------------- 5 datasets
def load_breast_cancer(keep_id: bool = False) -> Dataset:
    """keep_id=True only reproduces the paper's mistake (patient ID kept as a feature)."""
    df = _cached("breast_cancer", lambda: _fetch_uci(17))
    if "ID" not in df.columns:  # old cache without the ID -> download again
        (RAW / "breast_cancer.csv").unlink()
        df = _cached("breast_cancer", lambda: _fetch_uci(17))
    ids = df.pop("ID")
    if keep_id:
        df.insert(0, "ID", ids)
    y, names = _encode_labels(df.pop(TARGET), order=["B", "M"])  # M (malignant) = 1
    return Dataset("breast_cancer", df.astype(float), y, "classification", class_names=names,
                   notes="ID KEPT (paper protocol)" if keep_id else "ID removed (paper kept it as a feature)")


def load_heart_disease() -> Dataset:
    df = _cached("heart_disease", lambda: _fetch_uci(45))
    y, names = _encode_labels(df.pop(TARGET))  # keep the 5 classes 0..4, as in the paper
    cat = ["cp", "restecg", "slope", "thal"]  # nominal -> one-hot; 'ca' is a count 0-3
    return Dataset("heart_disease", df.astype(float), y, "classification",
                   cat_cols=cat, class_names=names,
                   notes="Cleveland, 5 classes; 6 missing values in ca/thal")


def load_diabetic_retinopathy() -> Dataset:
    df = _cached("diabetic_retinopathy", lambda: _fetch_uci(329))
    y, names = _encode_labels(df.pop(TARGET))
    return Dataset("diabetic_retinopathy", df.astype(float), y, "classification",
                   class_names=names)


def _fetch_arrhythmia() -> pd.DataFrame:
    # ucimlrepo cannot import this dataset (id=5) -> use the OpenML copy through sklearn
    from sklearn.datasets import fetch_openml

    d = fetch_openml(name="arrhythmia", version=1, as_frame=True,
                     data_home=str(RAW / "sklearn"), parser="auto")
    df = d.data.apply(pd.to_numeric, errors="coerce")  # category columns '0'/'1' -> numeric
    df[TARGET] = d.target.astype(int).values
    return df


def load_arrhythmia(max_missing: float = 0.5) -> Dataset:
    df = _cached("arrhythmia", _fetch_arrhythmia)
    y_raw = df.pop(TARGET)
    miss = df.isna().mean()
    dropped_missing = list(miss[miss > max_missing].index)  # column 'J' has 83% missing values
    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    df = df.drop(columns=dropped_missing + const)
    y, names = _encode_labels(y_raw)
    return Dataset("arrhythmia", df.astype(float), y, "classification", class_names=names,
                   notes=f"dropped >{max_missing:.0%} missing: {dropped_missing}; "
                         f"dropped {len(const)} constant cols")


def load_california_housing() -> Dataset:
    def fetch():
        from sklearn.datasets import fetch_california_housing

        f = fetch_california_housing(as_frame=True, data_home=str(RAW / "sklearn")).frame
        return f.rename(columns={"MedHouseVal": TARGET})

    df = _cached("california_housing", fetch)
    y = df.pop(TARGET).to_numpy(dtype=np.float64)
    return Dataset("california_housing", df.astype(float), y, "regression")


LOADERS = {
    "breast_cancer": load_breast_cancer,
    "heart_disease": load_heart_disease,
    "diabetic_retinopathy": load_diabetic_retinopathy,
    "arrhythmia": load_arrhythmia,
    "california_housing": load_california_housing,
}


def load_dataset(name: str) -> Dataset:
    if name.startswith("synth_"):
        from src.data.synthetic import load_synthetic

        return load_synthetic(name)
    return LOADERS[name]()


if __name__ == "__main__":  # python -m src.data.loaders  -> download and print a summary
    for n in LOADERS:
        ds = load_dataset(n)
        extra = f"classes={ds.n_classes}" if ds.task == "classification" else "regression"
        print(f"{n:<22} X={ds.X.shape}  {extra}  NaN={int(ds.X.isna().sum().sum())}  {ds.notes}")
