import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, r2_score

from src.data.synthetic import make_synthetic
from src.models.train import AMAClassifier, AMARegressor


def _std(X):
    X = X.to_numpy()
    return (X - X.mean(0)) / X.std(0)


def test_classifier_learns_and_is_reproducible():
    d = make_synthetic("synth_cls", n=600)
    X = _std(d.X)
    a = AMAClassifier(epochs=15, device="cpu").fit(X[:400], d.y[:400])
    b = clone(a).fit(X[:400], d.y[:400])  # clone() uses get_params -> sklearn-compatible
    assert accuracy_score(d.y[400:], a.predict(X[400:])) > 0.65  # Bayes-optimal ~0.83, chance 0.5
    np.testing.assert_allclose(a.predict_proba(X[400:]), b.predict_proba(X[400:]), atol=1e-5)


def test_classifier_handles_non_contiguous_labels():
    X = np.random.default_rng(0).standard_normal((60, 4))
    y = np.array([3, 7, 9] * 20)
    m = AMAClassifier(epochs=2, device="cpu").fit(X, y)
    assert set(m.predict(X)) <= {3, 7, 9} and m.predict_proba(X).shape == (60, 3)


def test_regressor_learns():
    d = make_synthetic("synth_friedman_reg", n=800)
    X = _std(d.X)
    m = AMARegressor(epochs=30, device="cpu").fit(X[:600], d.y[:600])
    assert r2_score(d.y[600:], m.predict(X[600:])) > 0.5
