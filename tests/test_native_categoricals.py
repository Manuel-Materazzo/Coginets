import unittest

import numpy as np
import pandas as pd
from pandas import DataFrame

from src.models.catboost_regressor import CatBoostRegressorWrapper
from src.models.hgb_regressor import HGBRegressorWrapper
from src.models.knn_regressor import KNNRegressorWrapper
from src.models.lgbm_regressor import LGBMRegressorWrapper
from src.models.linear_regressor import LinearRegressorWrapper
from src.models.mlp_regressor import MLPRegressorWrapper
from src.models.random_forest_regressor import RandomForestRegressorWrapper
from src.models.tabnet_regressor import TabNetRegressorWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from src.pipelines.generic_dt_pipeline import GenericDTPipeline
from src.pipelines.housing_prices_competition_dt_pipeline import HousingPricesCompetitionDTPipeline
from src.pipelines.transformers import ToCategory
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from tests.data_load import load_regression_data
from tests.ensembles.test_ensemble_behaviour import make_data

COLORS = ['red', 'green', 'blue']


def colored_data(rows: int = 150) -> tuple[DataFrame, pd.Series]:
    X, y = make_data(rows=rows)
    rng = np.random.default_rng(3)
    color = rng.choice(COLORS, size=rows).astype(object)
    color[rng.uniform(size=rows) < 0.1] = np.nan
    X['color'] = color
    y = y + np.where(X['color'] == 'red', 2.0, 0.0)
    return X, y


def unseen_rows(X: DataFrame) -> DataFrame:
    rows = X.head(4).copy()
    rows['color'] = ['purple', 'red', np.nan, 'purple']
    return rows


class TestNativeCategoricals(unittest.TestCase):

    def test_to_category_unseen_is_missing(self):
        train = DataFrame({'color': ['red', 'blue', 'red'], 'size': ['s', 'm', 'l']})
        encoder = ToCategory().fit(train)

        out = encoder.transform(DataFrame({'color': ['blue', 'purple'], 'size': ['m', None]}))

        self.assertIsInstance(out['color'].dtype, pd.CategoricalDtype)
        self.assertEqual(list(out['color'].cat.categories), ['blue', 'red'])
        self.assertEqual(out['color'].iloc[0], 'blue')
        self.assertTrue(pd.isna(out['color'].iloc[1]))
        self.assertTrue(pd.isna(out['size'].iloc[1]))
        self.assertEqual(list(encoder.get_feature_names_out()), ['color', 'size'])

    def test_native_pipeline_keeps_category_dtype(self):
        X, y = colored_data()
        pipeline = GenericDTPipeline(X, categorical='native')

        out = pipeline.fit_transform(X, y)

        self.assertIsInstance(out.filter(like='color').iloc[:, 0].dtype, pd.CategoricalDtype)
        self.assertEqual(out.filter(like='f0').iloc[:, 0].dtype, np.float64)
        self.assertFalse(out.filter(like='f0').isna().any().any())

    def test_native_categorical_wrappers(self):
        X, y = colored_data()
        for model_class in (XGBRegressorWrapper, LGBMRegressorWrapper, CatBoostRegressorWrapper, HGBRegressorWrapper):
            with self.subTest(model_class.__name__):
                trainer = AccurateCrossTrainer(GenericDTPipeline(X, categorical='native'),
                                               model_class(early_stopping_rounds=3), n_splits=3)
                params = {'learning_rate': 0.3}
                if model_class is CatBoostRegressorWrapper:
                    # CatBoost's default category statistics cost about 0.4 s per tree here, one-hot is fast
                    params['one_hot_max_size'] = 10

                score, _, _ = trainer.validate_model(X, y, log_level=0, params=params)
                predictions = trainer.final_model(X, y, params=params).predict(unseen_rows(X))

                self.assertTrue(np.isfinite(score))
                self.assertEqual(predictions.shape, (4,))
                self.assertTrue(np.isfinite(predictions).all())

    def test_tabnet_rejects_category_columns(self):
        X, y = colored_data()
        processed = GenericDTPipeline(X, categorical='native').fit_transform(X, y)

        with self.assertRaisesRegex(ValueError, 'color'):
            TabNetRegressorWrapper(early_stopping_rounds=1).fit(processed, y, iterations=1)

    def test_numeric_only_sklearn_wrappers_reject_category_columns(self):
        X, y = colored_data()
        processed = GenericDTPipeline(X, categorical='native').fit_transform(X, y)
        # integer categories would otherwise pass silently as numbers
        color = next(column for column in processed.columns if 'color' in column)
        integers = processed.assign(**{color: pd.Categorical(processed[color].cat.codes)})
        half = len(processed) // 2
        for wrapper in (LinearRegressorWrapper, KNNRegressorWrapper, RandomForestRegressorWrapper,
                        MLPRegressorWrapper):
            for data in (processed, integers):
                model = wrapper(early_stopping_rounds=1, max_rounds=5)
                with self.subTest(wrapper=wrapper.__name__, categories=str(data[color].dtype.categories.dtype)):
                    with self.assertRaisesRegex(ValueError, 'color'):
                        model.fit(data, y, iterations=1)
                    with self.assertRaisesRegex(ValueError, 'color'):
                        model.train_until_optimal(data[:half], data[half:], y[:half], y[half:])

    def test_onehot_pipeline_columns(self):
        X, y = colored_data()

        out = GenericDTPipeline(X, categorical='onehot').fit_transform(X, y)

        self.assertFalse((out.dtypes == object).any())
        color_columns = [column for column in out.columns if 'color' in column]
        self.assertEqual(len(color_columns), len(COLORS) + 1)  # the imputed 'missing' is a category too

    def test_ordinal_pipeline_unseen_category(self):
        X, y = colored_data()
        pipeline = GenericDTPipeline(X)
        pipeline.fit_transform(X, y)

        out = pipeline.transform(unseen_rows(X))

        self.assertEqual(out.filter(like='color').iloc[0, 0], -1)

    def test_scaled_numbers(self):
        X, y = colored_data()

        out = GenericDTPipeline(X, scale=True).fit_transform(X, y)

        self.assertAlmostEqual(out.filter(like='f0').iloc[:, 0].mean(), 0.0, places=6)

    def test_unknown_categorical_mode_raises(self):
        X, _ = colored_data()
        with self.assertRaises(ValueError):
            GenericDTPipeline(X, categorical='target')

    def test_housing_native_categorical(self):
        X, y = load_regression_data()

        out = HousingPricesCompetitionDTPipeline(X, native_categorical=True).fit_transform(X, y)

        self.assertTrue(any(isinstance(dtype, pd.CategoricalDtype) for dtype in out.dtypes))
