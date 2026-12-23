"""Statistical tests used in RQ1, RQ2, RQ4.

* nadeau_bengio: corrected t-test for cross-validation. Folds share training data, so they are not
  independent; the plain t-test underestimates the variance. Correction: Var = (1/J + n_test/n_train)·s².
* friedman_nemenyi: compare many models over many datasets through ranks (Demšar, 2006).
"""
import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats


def nb_se(x, test_train_ratio: float) -> float:
    x = np.asarray(x, float)
    return float(np.sqrt((1 / len(x) + test_train_ratio) * x.var(ddof=1)))


def nb_ci(x, test_train_ratio: float, level: float = 0.95) -> tuple[float, float]:
    h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * nb_se(x, test_train_ratio)
    return float(np.mean(x) - h), float(np.mean(x) + h)


def nadeau_bengio(a, b, test_train_ratio: float) -> tuple[float, float]:
    """Compare a and b on the same folds. Returns (mean difference a - b, two-sided p-value)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 0.0, 1.0
    return float(d.mean()), float(2 * stats.t.sf(abs(d.mean() / nb_se(d, test_train_ratio)), len(d) - 1))


def holm(p) -> np.ndarray:
    """Holm correction for multiple tests."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    out = np.empty_like(p)
    out[o] = np.minimum(adj, 1)
    return out


def friedman_nemenyi(scores: pd.DataFrame) -> dict:
    """scores: rows = datasets, columns = models, HIGHER values are better."""
    N, k = scores.shape
    ranks = scores.rank(axis=1, ascending=False)
    chi2, p = stats.friedmanchisquare(*[scores[c] for c in scores])
    ff = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) > chi2 else np.inf  # Iman-Davenport
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    return {"N": N, "k": k, "ranks": ranks, "avg_rank": ranks.mean().sort_values(), "chi2": float(chi2), "p": float(p),
            "iman_davenport_F": float(ff), "iman_davenport_p": float(stats.f.sf(ff, k - 1, (k - 1) * (N - 1))),
            "cd": float(q * np.sqrt(k * (k + 1) / (6 * N))),
            "nemenyi_p": sp.posthoc_nemenyi_friedman(scores.reset_index(drop=True))}
