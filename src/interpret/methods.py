"""Feature-importance methods (each returns a non-negative vector of length f).

Convention: X is already preprocessed (z-score), so "removing" a feature = setting it to 0 = the training mean.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import f1_score, r2_score

from src.models.registry import LabelEncoded


def performance(task, y, pred) -> float:
    """F1-weighted (classification) or R² (regression): higher is better."""
    return f1_score(y, pred, average="weighted", zero_division=0) if task == "classification" else r2_score(y, pred)


def ama_attention(model, X) -> np.ndarray:
    """Eq.(10) of the paper: mean |W_lz| over samples (W_lz = output of the Hadamard layer)."""
    return np.abs(model.attention(X)["Wlz"]).mean(0)


def ama_grad_input(model, X) -> np.ndarray:
    """|gradient × input| of the model output (predicted class / regression value), averaged."""
    net = model.model_
    x = torch.as_tensor(np.asarray(X, np.float32), device=next(net.parameters()).device).requires_grad_(True)
    g, = torch.autograd.grad(net(x).max(1).values.sum(), x)
    return (g * x).abs().mean(0).detach().cpu().numpy()


def permutation(model, X, y, task, n_repeats=10, seed=0) -> np.ndarray:
    """Permutation importance: drop in performance when one column is shuffled (negative -> 0)."""
    rng = np.random.default_rng(seed)
    base, out = performance(task, y, model.predict(X)), np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            out[j] += (base - performance(task, y, model.predict(Xp))) / n_repeats
    return np.clip(out, 0, None)


def unwrap(model):
    """Unwrap LabelEncoded (sklearn's RandomForest also has .estimator_, so check the type)."""
    return model.estimator_ if isinstance(model, LabelEncoded) else model


def tree_shap(model, X) -> np.ndarray:
    """Mean |SHAP| of XGBoost, summed over classes.

    Uses the exact TreeSHAP built into XGBoost (pred_contribs=True), because shap 0.49 cannot read
    XGBoost 3.x models. The last column is the bias and is dropped."""
    import xgboost as xgb

    est = unwrap(model)
    v = np.abs(est.get_booster().predict(xgb.DMatrix(X), pred_contribs=True))[..., :-1]
    return v.mean(0) if v.ndim == 2 else v.sum(1).mean(0)  # multiclass: (sample, class, feature)


def linear_coef(model) -> np.ndarray:
    return np.abs(np.atleast_2d(model.coef_)).mean(0)


def deletion_curve(model, X, y, task, ranking) -> np.ndarray:
    """Performance after removing 0..f features in the order of `ranking` (most important first)."""
    Xd, curve = X.copy(), [performance(task, y, model.predict(X))]
    for j in ranking:
        Xd[:, j] = 0.0
        curve.append(performance(task, y, model.predict(Xd)))
    return np.array(curve)


def curve_auc(curve) -> float:
    """Area under the deletion curve, x axis normalised to [0, 1]. LOWER means more faithful."""
    return float(np.trapezoid(curve, dx=1 / (len(curve) - 1)))
