import numpy as np
import pytest

from src.data.loaders import LOADERS, load_dataset


@pytest.mark.parametrize("name", list(LOADERS))
def test_loader_basic(name):
    ds = load_dataset(name)
    assert len(ds.X) == len(ds.y)
    assert not any(c.lower() == "id" for c in ds.X.columns), "ID column must be dropped"
    assert all(np.issubdtype(t, np.number) for t in ds.X.dtypes)
    if ds.task == "classification":
        assert set(np.unique(ds.y)) == set(range(ds.n_classes))  # labels 0..K-1


def test_expected_shapes():
    assert load_dataset("breast_cancer").X.shape == (569, 30)
    assert load_dataset("heart_disease").n_classes == 5
    assert load_dataset("diabetic_retinopathy").X.shape == (1151, 19)
    assert load_dataset("arrhythmia").X.shape[0] == 452
