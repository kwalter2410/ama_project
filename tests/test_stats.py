import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from src.eval.stats import friedman_nemenyi, holm, nadeau_bengio


def test_nadeau_bengio_more_conservative_than_ttest():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.02, 0.05, 30), np.zeros(30)
    assert nadeau_bengio(a, b, 1 / 9)[1] > st.ttest_rel(a, b).pvalue
    assert nadeau_bengio(a, b, 0.0)[1] == pytest.approx(st.ttest_rel(a, b).pvalue)
    assert nadeau_bengio(a, a, 1 / 9) == (0.0, 1.0)


def test_holm():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_critical_difference_matches_demsar():
    # Demšar (2006), table 5a: k=5 -> q=2.728; with N=30: CD = 2.728·sqrt(5·6/(6·30)) = 1.114
    s = pd.DataFrame(np.random.default_rng(0).random((30, 5)), columns=list("abcde"))
    r = friedman_nemenyi(s)
    assert r["cd"] == pytest.approx(1.114, abs=2e-3) and r["avg_rank"].sum() == pytest.approx(15)
