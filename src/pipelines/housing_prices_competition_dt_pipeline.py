from pandas import DataFrame, Series
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder
from sklearn.base import BaseEstimator, TransformerMixin

from src.pipelines.dt_pipeline import DTPipeline
from src.pipelines.transformers import ToCategory, to_object
from src.utils.logger import log


# In these columns a missing value means the house has no such thing, see resources/data_description.txt.
# (MasVnrType spells it "None", which pandas reads as missing.)
ABSENT_CATEGORY_COLUMNS = ['Alley', 'MasVnrType', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
                           'BsmtFinType2', 'FireplaceQu', 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
                           'PoolQC', 'Fence', 'MiscFeature']
# numeric columns whose median is a poor stand-in: e.g. a house without a garage has no GarageYrBlt
FLAGGED_NUMERICAL_COLUMNS = ['LotFrontage', 'MasVnrArea', 'GarageYrBlt']


def fill_absent(X: DataFrame) -> DataFrame:
    """
    Gives missing values of the columns where they mean "absent" their own category.
    """
    return X.fillna({column: 'None' for column in ABSENT_CATEGORY_COLUMNS if column in X.columns})


def missing_flag(X: DataFrame) -> DataFrame:
    """
    1.0 where the value is missing, else 0.0.
    """
    return X.isna().astype(float)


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
    def __init__(self, X: DataFrame, native_categorical: bool = False):
        """
        :param native_categorical: give the categories to the model as category columns (missing values stay
            missing) instead of imputed ordinal codes. Not for TabNet.
        """
        self.native_categorical = native_categorical
        super().__init__(X)

    def build_pipeline(self) -> Pipeline | ColumnTransformer:

        # Encoding for categorical data
        categorical_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        # categorical_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

        # Preprocessing for numerical data. Imputed rather than kept as NaN because TabNet, which shares this
        # pipeline, can't take NaN; the 'missing' flags below keep the information
        numerical_transformer = SimpleImputer(strategy='median')

        # Preprocessing for categorical data
        if getattr(self, 'native_categorical', False):
            encoding_steps = [('category', ToCategory())]
        else:
            encoding_steps = [('imputer', SimpleImputer(strategy='most_frequent')), ('ordinal', categorical_encoder)]
        categorical_transformer = Pipeline(steps=[
            ('to_object', FunctionTransformer(to_object, feature_names_out='one-to-one')),
            ('absent', FunctionTransformer(fill_absent, feature_names_out='one-to-one')),
            *encoding_steps
        ], memory=None)

        preprocessor = ColumnTransformer(transformers=[
                ('num', numerical_transformer, self.numerical_cols),
                ('cat', categorical_transformer, self.categorical_cols),
                ('missing', FunctionTransformer(missing_flag, feature_names_out='one-to-one'),
                 [column for column in FLAGGED_NUMERICAL_COLUMNS if column in self.numerical_cols])
        ])

        # Bundle preprocessing
        return Pipeline(steps=[
            ('functional_imputer', FunctionalImputer()),
            ('preprocessor', preprocessor)
        ], memory=None)