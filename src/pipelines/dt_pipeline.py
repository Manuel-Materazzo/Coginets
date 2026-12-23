import os
import pickle
import pandas as pd
import json
from abc import ABC, abstractmethod
from typing import Any
from pandas import DataFrame
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.utils.json_utils import map_dtype
from src.utils.logger import log
from src.utils.paths import get_target_dir


def load_pipeline() -> 'DTPipeline':
    with open(get_target_dir() / 'pipeline.pkl', 'rb') as file:
        return pickle.load(file)


def save_data_model(X: DataFrame):
    config = {
        "fields": {col: map_dtype(dtype) for col, dtype in X.dtypes.items()}
    }

    target_dir = get_target_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    # Save config dictionary as JSON file
    with open(target_dir / 'data-model.json', 'w+') as f:
        json.dump(config, f, indent=4)


class DTPipeline(ABC):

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
        self.pipeline.set_output(transform="pandas")

    @abstractmethod
    def build_pipeline(self) -> Pipeline | ColumnTransformer:
        """
        Builds the pipeline. Its output is set to pandas, so custom transformers in it need set_output:
        sklearn provides it to those defining get_feature_names_out; ones that already return
        DataFrames can define it as a method returning self.
        :return:
        """

    def fit_transform(self, dataframe: DataFrame) -> DataFrame:
        """
        Wrapping function to fit and transform the dataframe.
        :param dataframe:
        :return:
        """
        imputed_dataframe = pd.DataFrame(self.pipeline.fit_transform(dataframe))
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
