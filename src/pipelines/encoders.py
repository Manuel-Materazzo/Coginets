"""
Encoders that learn statistics across rows. In a pipeline they are fitted on each fold's training rows only, so the
validation rows never inform them. Each outputs only its new columns: use it as a branch of a ColumnTransformer (or a
FeatureUnion) next to the usual steps.
"""
from typing import Any

import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from sklearn.base import BaseEstimator, TransformerMixin


class _ValueCountEncoder(TransformerMixin, BaseEstimator):
    _suffix = ''
    _normalize = False

    def __init__(self, columns: list[str] | None = None):
        """
        :param columns: the columns to encode, all the input columns if None.
        """
        self.columns = columns

    def fit(self, X: DataFrame, y: Series | None = None) -> '_ValueCountEncoder':
        X = DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.columns_ = list(self.columns) if self.columns is not None else list(X.columns)
        self.counts_ = {column: X[column].value_counts(normalize=self._normalize, dropna=True)
                        for column in self.columns_}
        return self

    def transform(self, X: DataFrame) -> DataFrame:
        X = DataFrame(X)
        return DataFrame({f"{column}_{self._suffix}": X[column].map(self.counts_[column]).fillna(0).to_numpy()
                          for column in self.columns_}, index=X.index)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray([f"{column}_{self._suffix}" for column in self.columns_], dtype=object)


class CountEncoder(_ValueCountEncoder):
    """
    Replaces each value with the number of fitting rows that have it: `<column>_count`. Unseen and missing values
    get 0.
    """
    _suffix = 'count'


class FrequencyEncoder(_ValueCountEncoder):
    """
    Replaces each value with its share of the fitting rows that have a value: `<column>_frequency`. Unseen and
    missing values get 0.
    """
    _suffix = 'frequency'
    _normalize = True


class GroupAggregates(TransformerMixin, BaseEstimator):
    """
    Statistics of value columns per group of the fitting rows: `<value>_<stat>_by_<group1>_<group2>...`, and with
    zscore how far each row's value is from its group's mean, in group standard deviations:
    `<value>_zscore_by_...`. Unseen groups get missing statistics; a zero or undefined standard deviation (a group
    of one row) gives a missing z-score.
    """

    def __init__(self, group_columns: list[str], value_columns: list[str], stats: tuple[str, ...] = ('mean', 'std'),
                 zscore: bool = True):
        """
        :param stats: pandas aggregation names, e.g. 'mean', 'std', 'min', 'max', 'median', 'count'.
        """
        self.group_columns = group_columns
        self.value_columns = value_columns
        self.stats = stats
        self.zscore = zscore

    def _suffix(self) -> str:
        return 'by_' + '_'.join(map(str, self.group_columns))

    def fit(self, X: DataFrame, y: Series | None = None) -> 'GroupAggregates':
        X = DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        needed = list(dict.fromkeys([*self.stats, *(('mean', 'std') if self.zscore else ())]))
        self.table_ = X.groupby(list(self.group_columns), dropna=False)[list(self.value_columns)].agg(needed)
        return self

    def transform(self, X: DataFrame) -> DataFrame:
        X = DataFrame(X)
        if len(self.group_columns) == 1:
            keys = pd.Index(X[self.group_columns[0]])
        else:
            keys = pd.MultiIndex.from_frame(X[list(self.group_columns)])
        table = self.table_.reindex(keys)
        suffix = self._suffix()
        out = {}
        for value in self.value_columns:
            for stat in self.stats:
                out[f"{value}_{stat}_{suffix}"] = table[(value, stat)].to_numpy(dtype=float)
            if self.zscore:
                mean = table[(value, 'mean')].to_numpy(dtype=float)
                std = table[(value, 'std')].to_numpy(dtype=float)
                with np.errstate(divide='ignore', invalid='ignore'):
                    zscore = (X[value].to_numpy(dtype=float) - mean) / std
                out[f"{value}_zscore_{suffix}"] = np.where(std > 0, zscore, np.nan)
        return DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        suffix = self._suffix()
        names = []
        for value in self.value_columns:
            names += [f"{value}_{stat}_{suffix}" for stat in self.stats]
            if self.zscore:
                names.append(f"{value}_zscore_{suffix}")
        return np.asarray(names, dtype=object)
