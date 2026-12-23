from pandas import DataFrame, Series
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.pipelines.dt_pipeline import DTPipeline


class Transform(TransformerMixin, BaseEstimator, auto_wrap_output_keys=None):
    """Passes the data through unchanged, so pandas input stays pandas output."""

    def fit(self, X: DataFrame, y: Series | None = None) -> 'Transform':
        return self

    def transform(self, X: DataFrame) -> DataFrame:
        return X

    def set_output(self, *, transform: str | None = None) -> 'Transform':
        return self


class EmptyDTPipeline(DTPipeline):
    def __init__(self, X: DataFrame):
        super().__init__(X)

    def build_pipeline(self) -> Pipeline | ColumnTransformer:
        return Pipeline(steps=[('do nothing', Transform())], memory=None)
