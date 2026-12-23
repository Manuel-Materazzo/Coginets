import copy
import io
import pickle
import unittest
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone

from src.pipelines.dt_pipeline import load_pipeline, save_data_model
from src.pipelines.empty_dt_pipeline import EmptyDTPipeline
from src.pipelines.housing_prices_competition_dt_pipeline import HousingPricesCompetitionDTPipeline
from src.utils.paths import get_target_dir
from tests.data_load import load_regression_data


class TestPipelinesUtils(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_regression_data()

    def test_pipeline_find_ohe(self):
        pipeline = HousingPricesCompetitionDTPipeline(self.X)
        ohe = pipeline.find_one_hot_encoder(pipeline.pipeline)
        self.assertIsNone(ohe)

    def test_pipeline_save(self):
        pipeline = HousingPricesCompetitionDTPipeline(self.X)
        pipeline.save_pipeline()
        file_path = get_target_dir() / 'pipeline.pkl'
        self.assertTrue(file_path.exists())

    def test_data_model_save(self):
        save_data_model(self.X)
        file_path = get_target_dir() / 'data-model.json'
        self.assertTrue(file_path.exists())

    def test_pipeline_load(self):
        HousingPricesCompetitionDTPipeline(self.X).save_pipeline()
        pipeline = load_pipeline()
        self.assertIsInstance(pipeline, HousingPricesCompetitionDTPipeline)


def mixed_frame() -> pd.DataFrame:
    return pd.DataFrame({
        'object': ['a', np.nan, 'b'],
        'category': pd.Categorical(['x', None, 'y']),
        'string': pd.array(['u', None, 'v'], dtype='string'),
        'bool': [True, False, True],
        'boolean': pd.array([True, None, False], dtype='boolean'),
        'int': pd.array([1, None, 3], dtype='Int64'),
        'float': [1.0, np.nan, 3.0],
        'date': pd.to_datetime(['2024-01-01'] * 3),
        'delta': pd.to_timedelta([1, 2, 3]),
    })


class TestColumnTypes(unittest.TestCase):
    categorical = ['object', 'category', 'string', 'bool', 'boolean']

    def build(self, pipeline_class: type, X: pd.DataFrame) -> tuple:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            pipeline = pipeline_class(X)
        return pipeline, buffer.getvalue()

    def test_columns_are_split_by_type_and_unhandled_ones_are_reported(self):
        pipeline, output = self.build(HousingPricesCompetitionDTPipeline, mixed_frame())
        self.assertEqual(pipeline.categorical_cols, self.categorical)
        self.assertEqual(pipeline.numerical_cols, ['int', 'float'])
        self.assertIn('date (datetime64[ns])', output)
        self.assertIn('delta (timedelta64[ns])', output)

    def test_every_categorical_and_numerical_column_is_transformed(self):
        X = mixed_frame()
        pipeline, _ = self.build(HousingPricesCompetitionDTPipeline, X)
        with redirect_stdout(io.StringIO()):
            result = pipeline.fit_transform(X)
        expected = ['num__int', 'num__float'] + [f'cat__{column}' for column in self.categorical]
        self.assertEqual(list(result.columns), expected)
        self.assertFalse(result.isna().any().any())

    def test_missing_functional_column_warns_once_per_instance(self):
        X = pd.DataFrame({'a': [1.0, 2.0]})
        pipeline, _ = self.build(HousingPricesCompetitionDTPipeline, X)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            pipeline.fit_transform(X)
            pipeline.transform(X)
            copy.deepcopy(pipeline).transform(X)
        self.assertEqual(buffer.getvalue().count('Functional'), 1)

    def test_output_stays_pandas_after_copying_without_global_config(self):
        self.assertEqual(sklearn.get_config()['transform_output'], 'default')
        X = pd.DataFrame({'a': [1.0, np.nan], 'b': ['x', 'y']})
        for pipeline_class in (HousingPricesCompetitionDTPipeline, EmptyDTPipeline):
            pipeline, _ = self.build(pipeline_class, X)
            for candidate in (pipeline, copy.deepcopy(pipeline), pickle.loads(pickle.dumps(pipeline))):
                with redirect_stdout(io.StringIO()):
                    fitted = clone(candidate.pipeline).fit(X)
                    result = fitted.transform(X)
                self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(sklearn.get_config()['transform_output'], 'default')
