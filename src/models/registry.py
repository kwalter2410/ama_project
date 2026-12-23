"""Model registry: configurations "as in the paper" (Section V) + Optuna search spaces (used in RQ2).

    make_model(name, task, seed)       -> unfitted sklearn estimator
    SEARCH_SPACES[name](trial, task)   -> parameter dict (names follow the estimator's get_params)

Paper configuration (Section V): SVM RBF gamma=1/f; RF 100 gini trees; XGBoost max_depth 6, lr 0.3;
CatBoost defaults; MLP with 1 hidden layer of f*0.8 neurons, ReLU, Adam, 150 epochs.
The paper's TabNet is not included (out of scope, heavy dependency). LightGBM and LogReg are added.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# torch is imported only when AMA is needed: on Windows every process that loads CUDA torch commits
# several GB of memory, so baseline-only processes should not load it.
MERGES = ("add", "avg", "concat", "hadamard")  # same as src.models.ama.MERGES


class LabelEncoded(ClassifierMixin, BaseEstimator):
    """Encode labels as 0..K-1 inside fit (XGBoost needs consecutive labels; a fold may miss a class)."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self.estimator_ = clone(self.estimator).fit(X, y_enc)
        return self

    def predict(self, X):
        return self.classes_[np.asarray(self.estimator_.predict(X)).astype(int).ravel()]

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


class PaperMLP(BaseEstimator):
    """The paper's MLP: 1 hidden layer with round(0.8*f) neurons (f is known after preprocessing).

    `width` (absolute number of neurons), `n_layers`, `alpha`, `lr` are used only when tuning (RQ2)."""

    def __init__(self, task="classification", ratio=0.8, max_iter=150, seed=42,
                 width=None, n_layers=1, alpha=1e-4, lr=1e-3):
        self.task, self.ratio, self.max_iter, self.seed = task, ratio, max_iter, seed
        self.width, self.n_layers, self.alpha, self.lr = width, n_layers, alpha, lr

    def fit(self, X, y):
        h = self.width or max(1, round(self.ratio * X.shape[1]))
        cls = MLPClassifier if self.task == "classification" else MLPRegressor
        self.model_ = cls(hidden_layer_sizes=(h,) * self.n_layers, activation="relu", solver="adam",
                          alpha=self.alpha, learning_rate_init=self.lr,
                          max_iter=self.max_iter, random_state=self.seed).fit(X, y)
        if self.task == "classification":
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)


class PaperMLPClassifier(ClassifierMixin, PaperMLP):
    pass


class PaperMLPRegressor(RegressorMixin, PaperMLP):
    def __init__(self, task="regression", ratio=0.8, max_iter=150, seed=42,
                 width=None, n_layers=1, alpha=1e-4, lr=1e-3):
        super().__init__(task, ratio, max_iter, seed, width, n_layers, alpha, lr)


AMA_NAMES = [f"AMA-{m}" for m in MERGES]
BASELINES = ["LogReg", "SVM-RBF", "DT", "MLP", "RF", "XGBoost", "LightGBM", "CatBoost"]


# Ablation variants (RQ4): name -> parameters that differ from the default AMA-add
ABLATIONS = {
    "AMA-noExc": {"use_excitation": False},
    "AMA-noTrA": {"use_tra": False},
    "AMA-noExc-noTrA": {"use_excitation": False, "use_tra": False},
    "AMA-W0zeros": {"tra_init": "zeros"},
    "AMA-TrAelem": {"tra_mode": "elementwise"},            # alternative reading of Eq.(6)
    "AMA-hadamard-eps1e-3": {"merge": "hadamard", "ln_eps": 1e-3},  # Keras default eps
}


def make_model(name: str, task: str = "classification", seed: int = 42, n_jobs: int = -1):
    clf = task == "classification"
    if name == "AMA" or name.startswith("AMA-"):  # "AMA" = the tuned version (RQ2)
        from src.models.train import AMAClassifier, AMARegressor

        kw = {} if name == "AMA" else ABLATIONS.get(name, {"merge": name[4:]})
        return (AMAClassifier if clf else AMARegressor)(seed=seed, **kw)
    if name == "LogReg":
        return LogisticRegression(max_iter=5000) if clf else Ridge()
    if name == "SVM-RBF":
        return SVC(kernel="rbf", gamma="auto") if clf else SVR(kernel="rbf", gamma="auto")
    if name == "DT":
        return (DecisionTreeClassifier if clf else DecisionTreeRegressor)(random_state=seed)
    if name == "MLP":
        return PaperMLPClassifier(seed=seed) if clf else PaperMLPRegressor(seed=seed)
    if name == "RF":
        return (RandomForestClassifier if clf else RandomForestRegressor)(
            n_estimators=100, random_state=seed, n_jobs=n_jobs)
    if name == "XGBoost":
        from xgboost import XGBClassifier, XGBRegressor

        kw = dict(max_depth=6, learning_rate=0.3, random_state=seed, n_jobs=n_jobs, verbosity=0)
        return LabelEncoded(XGBClassifier(**kw)) if clf else XGBRegressor(**kw)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier, LGBMRegressor

        return (LGBMClassifier if clf else LGBMRegressor)(random_state=seed, verbose=-1, n_jobs=n_jobs)
    if name == "CatBoost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        return (CatBoostClassifier if clf else CatBoostRegressor)(
            random_seed=seed, verbose=0, thread_count=n_jobs, allow_writing_files=False)
    raise KeyError(name)


# ---------------------------------------------------------------- Optuna search spaces (RQ2)
def _xgb(trial, task):
    p = {"n_estimators": trial.suggest_int("n_estimators", 50, 600, log=True),
         "max_depth": trial.suggest_int("max_depth", 2, 8),
         "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
         "subsample": trial.suggest_float("subsample", 0.5, 1.0),
         "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
         "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
         "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    return {f"estimator__{k}": v for k, v in p.items()} if task == "classification" else p


SEARCH_SPACES = {
    "LogReg": lambda t, task: ({"C": t.suggest_float("C", 1e-3, 100, log=True)} if task == "classification"
                               else {"alpha": t.suggest_float("alpha", 1e-3, 100, log=True)}),
    "SVM-RBF": lambda t, task: {"C": t.suggest_float("C", 1e-2, 100, log=True),
                                "gamma": t.suggest_float("gamma", 1e-4, 1, log=True)},
    "RF": lambda t, task: {"n_estimators": t.suggest_int("n_estimators", 100, 500, log=True),
                           "max_depth": t.suggest_categorical("max_depth", [None, 4, 8, 16]),
                           "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
                           "max_features": t.suggest_categorical("max_features", ["sqrt", 0.3, 0.6, 1.0])},
    "XGBoost": _xgb,
    "LightGBM": lambda t, task: {
        "n_estimators": t.suggest_int("n_estimators", 50, 600, log=True),
        "num_leaves": t.suggest_int("num_leaves", 4, 64, log=True),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_samples": t.suggest_int("min_child_samples", 3, 50, log=True),
        "subsample": t.suggest_float("subsample", 0.5, 1.0), "subsample_freq": 1,
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)},
    "CatBoost": lambda t, task: {"iterations": t.suggest_int("iterations", 100, 800, log=True),
                                 "depth": t.suggest_int("depth", 3, 8),
                                 "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                                 "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 10, log=True)},
    "MLP": lambda t, task: {"width": t.suggest_int("width", 8, 256, log=True),
                            "n_layers": t.suggest_int("n_layers", 1, 3),
                            "alpha": t.suggest_float("alpha", 1e-5, 1.0, log=True),
                            "lr": t.suggest_float("lr", 1e-4, 1e-2, log=True),
                            "max_iter": t.suggest_int("max_iter", 50, 300, log=True)},
    # AMA is tuned too, so the comparison is fair both ways. "avg" is left out: it equals "add".
    "AMA": lambda t, task: {"merge": t.suggest_categorical("merge", ["add", "concat", "hadamard"]),
                            "lr": t.suggest_float("lr", 1e-4, 3e-2, log=True),
                            "weight_decay": t.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                            "epochs": t.suggest_int("epochs", 20, 200, log=True)},
}
