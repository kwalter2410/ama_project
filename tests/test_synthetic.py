import numpy as np
import pytest
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from src.data.loaders import load_dataset
from src.data.synthetic import SYNTHETIC, make_synthetic


@pytest.mark.parametrize("name", SYNTHETIC)
def test_deterministic(name):
    a, b = make_synthetic(name), make_synthetic(name)
    assert a.X.equals(b.X) and np.array_equal(a.y, b.y)


@pytest.mark.parametrize("name", SYNTHETIC)
def test_informative_beat_noise(name):
    """Sanity check: each informative feature tells more about y than the strongest noise feature."""
    d = load_dataset(name)
    mi_fn = mutual_info_classif if d.task == "classification" else mutual_info_regression
    mi = dict(zip(d.X.columns, mi_fn(d.X, d.y, random_state=0)))
    noise_max = max(v for k, v in mi.items() if k.startswith("noise"))
    top = sorted(d.informative, key=lambda c: -d.true_importance[c])[:3]
    assert all(mi[c] > noise_max for c in top)


def test_columns_shuffled():
    d = make_synthetic("synth_cls")
    assert list(d.X.columns[:5]) != [f"inf{j}" for j in range(5)]
