from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from pandas import DataFrame

from src.pipelines.dt_pipeline import DTPipeline
from src.pipelines.transformers import ToCategory, to_object

CATEGORICAL_MODES = ('ordinal', 'onehot', 'native')


class GenericDTPipeline(DTPipeline):
    """
    A pipeline for any table: numbers are imputed with the median and optionally standardized; categories get the
    constant 'missing' for missing values, then are encoded as ordinal codes (unseen values become -1), one-hot columns
    (unseen values become all zeros) or native category columns (unseen values become missing).
    Native category columns suit XGBoost, LightGBM, CatBoost and histogram gradient boosting, not TabNet.
    """

    def __init__(self, X: DataFrame, categorical: str = 'ordinal', scale: bool = False, impute: bool = True):
        """
        :param categorical: 'ordinal', 'onehot' or 'native'.
        :param scale: standardize the numbers, e.g. for linear models, neural networks or nearest neighbours.
        :param impute: impute missing values; without it they stay missing, for models that handle them.
        :raises ValueError: for another categorical mode.
        """
        if categorical not in CATEGORICAL_MODES:
            raise ValueError(f"categorical must be one of {', '.join(CATEGORICAL_MODES)}, got {categorical!r}")
        self.categorical = categorical
        self.scale = scale
        self.impute = impute
        super().__init__(X)

    def build_pipeline(self) -> ColumnTransformer:
        numerical_steps = []
        if self.impute:
            numerical_steps.append(('imputer', SimpleImputer(strategy='median')))
        if self.scale:
            numerical_steps.append(('scaler', StandardScaler()))

        categorical_steps = [('to_object', FunctionTransformer(to_object, feature_names_out='one-to-one'))]
        if self.impute:
            categorical_steps.append(('imputer', SimpleImputer(strategy='constant', fill_value='missing')))
        categorical_steps.append(('encoder', {
            'ordinal': lambda: OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1),
            'onehot': lambda: OneHotEncoder(handle_unknown='ignore', sparse_output=False),
            'native': ToCategory,
        }[self.categorical]()))

        return ColumnTransformer(transformers=[
            ('num', Pipeline(numerical_steps) if numerical_steps else 'passthrough', self.numerical_cols),
            ('cat', Pipeline(categorical_steps), self.categorical_cols),
        ])
