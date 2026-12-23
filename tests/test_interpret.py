import numpy as np

from src.data.synthetic import make_synthetic
from src.interpret import methods as M
from src.interpret.rq3 import split
from src.models.registry import make_model


def _fitted_linear():
    d = make_synthetic("synth_cls", n=1500)
    X = ((d.X - d.X.mean()) / d.X.std()).to_numpy()
    return d, X, make_model("LogReg").fit(X, d.y)


def test_permutation_recovers_truth_on_linear_model():
    d, X, m = _fitted_linear()
    top = [d.X.columns[i] for i in np.argsort(-M.permutation(m, X, d.y, d.task))[:3]]
    assert set(top) == {"inf0", "inf1", "inf2"}


def test_deletion_curve_true_order_beats_reverse():
    d, X, m = _fitted_linear()
    order = np.argsort(-M.linear_coef(m))
    good, bad = (M.curve_auc(M.deletion_curve(m, X, d.y, d.task, o)) for o in (order, order[::-1]))
    assert good < bad


def test_splits_disjoint_with_rare_classes():
    from src.data.loaders import load_dataset

    ds = load_dataset("arrhythmia")
    parts = split(ds, 0)
    assert sorted(np.concatenate(parts)) == list(range(len(ds.y)))


def test_ama_importance_shapes():
    d = make_synthetic("synth_friedman_reg", n=200)
    X = d.X.to_numpy()
    m = make_model("AMA-add", "regression").set_params(epochs=2, device="cpu").fit(X, d.y)
    for v in (M.ama_attention(m, X), M.ama_grad_input(m, X)):
        assert v.shape == (20,) and (v >= 0).all()


def test_tree_shap_is_additive():
    """Defining property of SHAP: sum of contributions + bias = output margin of the model."""
    import xgboost as xgb

    d = make_synthetic("synth_friedman_reg", n=300)
    X = d.X.to_numpy()
    m = make_model("XGBoost", "regression", n_jobs=1).fit(X, d.y)
    c = m.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    np.testing.assert_allclose(c.sum(1), m.predict(X), rtol=1e-3, atol=1e-3)
    assert M.tree_shap(m, X).shape == (20,)
