"""Reusable, leak-free preprocessing pieces for the Home Credit Default Risk project.

Everything that is *learned from data* (Winsorizer caps, FrequencyEncoder maps, imputers, scalers) lives in
scikit-learn estimators and is therefore fit on training folds only. `clean` and `engineer` are row-wise.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise, parameter-free cleaning (no statistics learned from data)."""
    d = df.copy()
    # 1) sentinel -> flag + NaN
    d["DAYS_EMPLOYED_ANOM"] = (d["DAYS_EMPLOYED"] == 365243).astype(int)
    d["DAYS_EMPLOYED"] = d["DAYS_EMPLOYED"].replace(365243, np.nan)
    # 2) negative day counts -> positive years
    conv = {"DAYS_BIRTH": "AGE_YEARS", "DAYS_EMPLOYED": "YEARS_EMPLOYED", "DAYS_ID_PUBLISH": "YEARS_ID_PUBLISH",
            "DAYS_REGISTRATION": "YEARS_REGISTRATION", "DAYS_LAST_PHONE_CHANGE": "YEARS_LAST_PHONE_CHANGE"}
    for old, new in conv.items():
        d[new] = -d[old] / 365.25
    d = d.drop(columns=list(conv))
    # 3) placeholder categories -> NaN
    d["CODE_GENDER"] = d["CODE_GENDER"].replace("XNA", np.nan)
    d["NAME_FAMILY_STATUS"] = d["NAME_FAMILY_STATUS"].replace("Unknown", np.nan)
    d["ORGANIZATION_TYPE"] = d["ORGANIZATION_TYPE"].replace("XNA", np.nan)
    return d


def engineer(df: pd.DataFrame, occ_median: dict | None = None) -> pd.DataFrame:
    d = df.copy()
    inc = d["AMT_INCOME_TOTAL"].replace(0, np.nan)
    d["CREDIT_INCOME_RATIO"] = d["AMT_CREDIT"] / inc
    d["ANNUITY_INCOME_RATIO"] = d["AMT_ANNUITY"] / inc
    d["CREDIT_TERM_MONTHS"] = d["AMT_CREDIT"] / d["AMT_ANNUITY"].replace(0, np.nan)
    d["CREDIT_GOODS_RATIO"] = d["AMT_CREDIT"] / d["AMT_GOODS_PRICE"].replace(0, np.nan)
    d["EMPLOYED_AGE_RATIO"] = d["YEARS_EMPLOYED"] / d["AGE_YEARS"]
    d["INCOME_PER_PERSON"] = d["AMT_INCOME_TOTAL"] / d["CNT_FAM_MEMBERS"].replace(0, np.nan)
    d["CHILDREN_RATIO"] = d["CNT_CHILDREN"] / d["CNT_FAM_MEMBERS"].replace(0, np.nan)
    ext = d[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    d["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    d["EXT_SOURCE_PROD"] = ext.prod(axis=1, skipna=False)
    d["DOCUMENT_COUNT"] = d[[c for c in d.columns if c.startswith("FLAG_DOCUMENT_")]].sum(axis=1)
    d["BUREAU_ENQUIRY_TOTAL"] = d[[c for c in d.columns if c.startswith("AMT_REQ_CREDIT_BUREAU_")]].sum(axis=1, min_count=1)
    d["BUILDING_MISSING_COUNT"] = d[[c for c in d.columns if c.endswith(("_AVG", "_MODE", "_MEDI"))]].isna().sum(axis=1)
    if occ_median is not None:
        d["INCOME_TO_OCC_MEDIAN"] = d["AMT_INCOME_TOTAL"] / d["OCCUPATION_TYPE"].map(occ_median)
    return d.replace([np.inf, -np.inf], np.nan)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column at train-fit quantiles (optionally log1p)."""
    def __init__(self, lower=0.01, upper=0.99, log1p=False):
        self.lower, self.upper, self.log1p = lower, upper, log1p
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self
    def transform(self, X):
        X = np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)
        return np.log1p(np.maximum(X, 0)) if self.log1p else X
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Category -> relative frequency observed in the fitting (training) fold."""
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.maps_ = [X[c].value_counts(normalize=True).to_dict() for c in X.columns]
        return self
    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([X.iloc[:, j].map(self.maps_[j]).fillna(0.0).to_numpy(dtype=float) for j in range(X.shape[1])])
    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_FREQ" for c in input_features], dtype=object)

def build_prep(amt_cols, num_cont, num_bin, cat_low, cat_high) -> ColumnTransformer:
    num_pipe = lambda log: Pipeline([("clip", Winsorizer(0.01, 0.99, log1p=log)),
                                     ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                     ("scale", RobustScaler())])
    cat_imp = SimpleImputer(strategy="constant", fill_value="Missing")
    return ColumnTransformer([
        ("amt", num_pipe(True), amt_cols),
        ("num", num_pipe(False), num_cont),
        ("bin", SimpleImputer(strategy="most_frequent"), num_bin),
        ("ohe", Pipeline([("imp", clone(cat_imp)), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_low),
        ("freq", Pipeline([("imp", clone(cat_imp)), ("fe", FrequencyEncoder())]), cat_high),
    ], remainder="drop", verbose_feature_names_out=False, sparse_threshold=0)

def make_pipe(clf, prep) -> Pipeline:
    """Preprocessing + estimator in ONE pipeline => every CV fold re-fits the imputer/scaler/encoder on its own training part."""
    return Pipeline([("prep", clone(prep)), ("clf", clf)])
