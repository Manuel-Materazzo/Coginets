import numpy as np
from pandas import DataFrame, Series
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder
from sklearn.base import BaseEstimator, TransformerMixin

from src.pipelines.dt_pipeline import DTPipeline
from src.utils.logger import log


def to_object(X: DataFrame) -> DataFrame:
    """
    Casts category, string and bool columns to object with NaN for missing values, as SimpleImputer expects.
    """
    return X.astype(object).where(X.notna(), np.nan)


class FunctionalImputer(TransformerMixin, BaseEstimator, auto_wrap_output_keys=None):
    _warned_missing_column = False

    def fit(self, X: DataFrame, y: Series | None = None) -> 'FunctionalImputer':
        return self

    def transform(self, X: DataFrame) -> DataFrame:
        X = X.copy()

        try:
            X['Functional'] = X['Functional'].fillna('Typ')  # Assume typical unless deductions are warranted
        except KeyError:
            if not self._warned_missing_column:
                log.warning("KeyError: 'Functional' column not found")
                self._warned_missing_column = True

        return X

    def set_output(self, *, transform: str | None = None) -> 'FunctionalImputer':
        return self


class HousingPricesCompetitionDTPipeline(DTPipeline):
    def __init__(self, X: DataFrame):
        super().__init__(X)

    def build_pipeline(self) -> Pipeline | ColumnTransformer:

        # Encoding for categorical data
        categorical_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        # categorical_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

        # Preprocessing for numerical data
        numerical_transformer = SimpleImputer(strategy='median')

        # Preprocessing for categorical data
        categorical_transformer = Pipeline(steps=[
            ('to_object', FunctionTransformer(to_object, feature_names_out='one-to-one')),
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ordinal', categorical_encoder)
        ], memory=None)

        preprocessor = ColumnTransformer(transformers=[
                ('num', numerical_transformer, self.numerical_cols),
                ('cat', categorical_transformer, self.categorical_cols)
        ])

        # Bundle preprocessing
        return Pipeline(steps=[
            ('functional_imputer', FunctionalImputer()),
            ('preprocessor', preprocessor)
        ], memory=None)