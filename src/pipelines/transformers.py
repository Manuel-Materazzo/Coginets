"""
Reusable transformers for pipelines. They take and return DataFrames.
"""
from typing import Any

import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from sklearn.base import BaseEstimator, TransformerMixin


def to_object(X: DataFrame) -> DataFrame:
    """
    Casts category, string and bool columns to object with NaN for missing values, as SimpleImputer expects.
    """
    return X.astype(object).where(X.notna(), np.nan)


class ToCategory(TransformerMixin, BaseEstimator):
    """
    Turns columns into pandas category columns, for models that split on categories natively (XGBoost, LightGBM,
    CatBoost, histogram gradient boosting). Fit records each column's categories; values unseen at fit become missing.
    """

    def fit(self, X: DataFrame, y: Series | None = None) -> 'ToCategory':
        X = DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.categories_ = {column: pd.Index(sorted(X[column].dropna().unique(), key=str)) for column in X.columns}
        return self

    def transform(self, X: DataFrame) -> DataFrame:
        X = DataFrame(X)
        return DataFrame({column: pd.Categorical(X[column], categories=categories)
                          for column, categories in self.categories_.items()}, index=X.index)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return self.feature_names_in_
