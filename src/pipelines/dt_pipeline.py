import os
import pickle
import pandas as pd
import json
from abc import ABC, abstractmethod
from itertools import chain
from typing import Any
from pandas import DataFrame, Series
from sklearn.base import TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.utils.json_utils import map_column
from src.utils.logger import log
from src.utils.paths import get_target_dir


def load_pipeline() -> 'DTPipeline':
    with open(get_target_dir() / 'pipeline.pkl', 'rb') as file:
        return pickle.load(file)


def save_data_model(X: DataFrame):
    config = {
        "fields": {col: map_column(X[col]) for col in X.columns}
    }

    target_dir = get_target_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    # Save config dictionary as JSON file
    with open(target_dir / 'data-model.json', 'w', encoding='utf-8', newline='\n') as f:
        json.dump(config, f, indent=4)


def _set_pandas_output_where_supported(estimator: Any, name: str) -> list[str]:
    """
    Like estimator.set_output(transform="pandas"), but skips the transformers without set_output instead of raising.
    :return: the names of the skipped transformers.
    """
    if isinstance(estimator, Pipeline):
        children = estimator.steps
    elif isinstance(estimator, (ColumnTransformer, FeatureUnion)):
        # configures the container only: its own set_output also configures the children, and raises
        TransformerMixin.set_output(estimator, transform="pandas")
        if isinstance(estimator, FeatureUnion):
            children = estimator.transformer_list
        else:
            fitted = getattr(estimator, 'transformers_', [])
            children = [(child_name, child) for child_name, child, _ in chain(estimator.transformers, fitted)]
            children.append(('remainder', estimator.remainder))
    else:
        # 'drop', 'passthrough' and models have nothing to configure
        if not (hasattr(estimator, 'transform') or hasattr(estimator, 'fit_transform')):
            return []
        if not hasattr(estimator, 'set_output'):
            return [name]
        estimator.set_output(transform="pandas")
        return []

    skipped = [skipped_name for child_name, child in children
               for skipped_name in _set_pandas_output_where_supported(child, child_name)]
    return list(dict.fromkeys(skipped))


class DTPipeline(ABC):

    _warned_no_set_output = False

    def __init__(self, X: DataFrame):
        self.categorical_cols = X.select_dtypes(include=['object', 'category', 'string', 'bool']).columns.tolist()
        # numpy treats timedelta as a number, the imputers and models don't
        self.numerical_cols = X.select_dtypes(include='number', exclude='timedelta').columns.tolist()

        handled = set(self.categorical_cols + self.numerical_cols)
        unhandled = [f"{col} ({X[col].dtype})" for col in X.columns if col not in handled]
        if unhandled:
            log.warning(f"Columns that are neither categorical nor numerical, and are dropped by pipelines that "
                        f"select columns by type: {', '.join(unhandled)}")

        self.pipeline = self.build_pipeline()
        self._set_pandas_output()

    def __setstate__(self, state: dict):
        """
        Restores a pickled pipeline and configures its output again: pipelines pickled without the output
        configuration would otherwise return unnamed columns.
        """
        self.__dict__.update(state)
        self._set_pandas_output()

    def _set_pandas_output(self) -> None:
        try:
            self.pipeline.set_output(transform="pandas")
        except ValueError:
            skipped = _set_pandas_output_where_supported(self.pipeline, 'pipeline')
            if not skipped:
                raise
            if not self._warned_no_set_output:
                log.warning(f"Transformers without set_output: {', '.join(skipped)}. Their output is passed on as "
                            f"it is, so column names may be lost. Define get_feature_names_out on them, or wrap "
                            f"them with FunctionTransformer(..., feature_names_out=\"one-to-one\")")
                self._warned_no_set_output = True

    @abstractmethod
    def build_pipeline(self) -> Pipeline | ColumnTransformer:
        """
        Builds the pipeline. Its output is set to pandas. Custom transformers get set_output from sklearn
        if they define get_feature_names_out; ones that already return DataFrames can define it as a method
        returning self. The output of transformers without set_output is passed on as it is, with a warning.
        :return:
        """

    def fit_transform(self, dataframe: DataFrame, y: Series | None = None) -> DataFrame:
        """
        Wrapping function to fit and transform the dataframe.
        :param dataframe:
        :param y: target of the same rows, for supervised transformers such as TargetEncoder.
        :return:
        """
        imputed_dataframe = pd.DataFrame(self.pipeline.fit_transform(dataframe, y))
        return imputed_dataframe

    def transform(self, dataframe: DataFrame) -> DataFrame:
        """
        Wrapping function to transform the dataframe.
        :param dataframe:
        :return:
        """
        imputed_dataframe = pd.DataFrame(self.pipeline.transform(dataframe))
        return imputed_dataframe

    def get_pipeline_with_training(self, model: Any) -> Pipeline:
        """
        Gets the pipeline with the added model training step
        :param model:
        :return:
        """
        return Pipeline(steps=[
            ('preprocessor', self.pipeline),
            ('model', model)
        ])

    def find_one_hot_encoder(self, transformer):
        """
        Checks if the pipeline contains one hot encoder and returns the instance.
        :param transformer:
        :return:
        """
        if isinstance(transformer, Pipeline):
            for name, step in transformer.steps:
                result = self.find_one_hot_encoder(step)
                if result is not None:
                    return result
        elif isinstance(transformer, ColumnTransformer):
            for name, trans, columns in transformer.transformers:
                result = self.find_one_hot_encoder(trans)
                if result is not None:
                    return result
        elif isinstance(transformer, OneHotEncoder):
            return transformer
        return None

    def save_pipeline(self):
        target_dir = get_target_dir()
        target_dir.mkdir(parents=True, exist_ok=True)

        with open(target_dir / 'pipeline.pkl', 'wb') as file:
            pickle.dump(self, file)
