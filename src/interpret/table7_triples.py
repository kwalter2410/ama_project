"""Cross-check of Table VII: can any 3 features reach 0.9756, and could feature names have been misread?

    python -m src.interpret.table7_triples

10-fold weighted F1 (one repeat) of a linear SVM for every triple of the 30 features (4060 triples)."""
from itertools import combinations, product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.loaders import ROOT, load_dataset

if __name__ == "__main__":
    ds = load_dataset("breast_cancer")
    cols, y = list(ds.X.columns), ds.y
    folds = []
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=42).split(ds.X, y):
        s = StandardScaler().fit(ds.X.iloc[tr])
        folds.append((s.transform(ds.X.iloc[tr]), y[tr], s.transform(ds.X.iloc[te]), y[te]))

    def score(t):
        t = list(t)
        return np.mean([f1_score(b, SVC(kernel="linear").fit(A[:, t], a).predict(B[:, t]), average="weighted") for A, a, B, b in folds])

    trip = list(combinations(range(30), 3))
    f = Parallel(n_jobs=3, batch_size=64)(delayed(score)(t) for t in trip)
    d = pd.DataFrame({"features": ["|".join(cols[i] for i in t) for t in trip], "f1": f}).sort_values("f1", ascending=False)
    d.round(5).to_csv(ROOT / "results" / "rq3_table7_triples.csv", index=False)
    print(d.head(5).to_string(), "\ntriples >= 0.9755:", (d.f1 >= .9755).sum(), "/", len(d), " median:", d.f1.median())
    key = {frozenset(x.split("|")): (v, r) for x, v, r in zip(d.features, d.f1, d.f1.rank(ascending=False))}
    print("symmetry × area × texture with every suffix (1=mean, 2=se, 3=worst):")
    for a, b, c in product("123", repeat=3):
        v, r = key[frozenset([f"symmetry{a}", f"area{b}", f"texture{c}"])]
        print(f"  symmetry{a} area{b} texture{c}: {v:.4f} (rank {r:.0f})")

    # the paper's AMA list under other settings: with/without scaling, kernel, C, F1 averaging
    from src.interpret.rq3 import PAPER_TOP3
    rows = []
    for m, scale, kernel, C in product(["AMA-add", "XGBoost"], [True, False], ["linear", "rbf"], [1, 100]):
        X, p = ds.X[PAPER_TOP3[m]].to_numpy(), np.empty(len(y))
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=42).split(X, y):
            s = StandardScaler().fit(X[tr]) if scale else None
            T = s.transform if scale else (lambda z: z)
            p[te] = SVC(kernel=kernel, C=C, max_iter=200_000).fit(T(X[tr]), y[tr]).predict(T(X[te]))
        rows.append(dict(top3=m, scale=scale, kernel=kernel, C=C, f1_weighted=f1_score(y, p, average="weighted"),
                         f1_class0=f1_score(y, p, pos_label=0), f1_class1=f1_score(y, p, pos_label=1)))
    r = pd.DataFrame(rows).round(4)
    r.to_csv(ROOT / "results" / "rq3_table7_configs.csv", index=False)
    print(r.to_string())
