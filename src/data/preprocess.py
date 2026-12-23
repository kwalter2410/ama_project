"""sklearn-style preprocessing: always placed INSIDE a Pipeline, so it is fitted on the training fold only.

numeric     : impute median -> StandardScaler (z-score)
categorical : impute mode   -> one-hot (categories unseen in training -> all zeros)
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(ds, scale: bool = True) -> ColumnTransformer:
    cat = [c for c in ds.cat_cols if c in ds.X.columns]
    num = [c for c in ds.X.columns if c not in cat]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), num)]
    if cat:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)
