import unittest
from unittest import mock

import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import TargetEncoder

from src.models.xgb_regressor import XGBRegressorWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.pipelines.encoders import CountEncoder, FrequencyEncoder, GroupAggregates
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from tests.ensembles.test_ensemble_behaviour import make_data


class TargetEncodedPipeline(DTPipeline):

    def build_pipeline(self) -> ColumnTransformer:
        return ColumnTransformer([('num', SimpleImputer(), self.numerical_cols),
                                  ('target', TargetEncoder(target_type='continuous', random_state=0),
                                   self.categorical_cols)])


class TestEncoders(unittest.TestCase):

    def test_count_encoder_unseen_zero(self):
        encoder = CountEncoder().fit(DataFrame({'city': ['a', 'a', 'b'], 'size': ['s', 's', 's']}))

        out = encoder.transform(DataFrame({'city': ['a', 'z'], 'size': ['s', None]}))

        self.assertEqual(list(out.columns), ['city_count', 'size_count'])
        self.assertEqual(list(out['city_count']), [2, 0])
        self.assertEqual(list(out['size_count']), [3, 0])
        self.assertEqual(list(encoder.get_feature_names_out()), ['city_count', 'size_count'])

    def test_encoder_columns_option(self):
        out = CountEncoder(columns=['city']).fit_transform(DataFrame({'city': ['a', 'b'], 'size': ['s', 's']}))

        self.assertEqual(list(out.columns), ['city_count'])

    def test_frequency_sums_to_one_on_fit_data(self):
        X = DataFrame({'city': ['a', 'a', 'b', 'c']})
        encoder = FrequencyEncoder().fit(X)

        frequencies = encoder.transform(X)['city_frequency']

        self.assertAlmostEqual(frequencies.groupby(X['city']).first().sum(), 1.0)
        self.assertEqual(encoder.transform(DataFrame({'city': ['z']}))['city_frequency'].iloc[0], 0.0)

    def test_group_aggregates_use_fit_rows_only(self):
        fit = DataFrame({'store': ['a', 'a', 'b', 'b'], 'sales': [1.0, 3.0, 10.0, 30.0]})
        encoder = GroupAggregates(['store'], ['sales']).fit(fit)

        out = encoder.transform(DataFrame({'store': ['a', 'b', 'c'], 'sales': [100.0, 100.0, 100.0]}))

        self.assertEqual(list(out.columns), ['sales_mean_by_store', 'sales_std_by_store', 'sales_zscore_by_store'])
        self.assertEqual(list(out['sales_mean_by_store'][:2]), [2.0, 20.0])
        self.assertTrue(np.isnan(out['sales_mean_by_store'].iloc[2]))
        self.assertTrue(np.isnan(out['sales_zscore_by_store'].iloc[2]))

    def test_zscore_formula(self):
        fit = DataFrame({'store': ['a', 'a', 'a', 'b', 'b'], 'region': ['n'] * 5, 'sales': [1.0, 2.0, 6.0, 5.0, 5.0]})
        encoder = GroupAggregates(['store', 'region'], ['sales'], stats=('mean',)).fit(fit)

        out = encoder.transform(fit)

        expected = (6.0 - 3.0) / np.std([1.0, 2.0, 6.0], ddof=1)
        self.assertAlmostEqual(out['sales_zscore_by_store_region'].iloc[2], expected)
        self.assertTrue(np.isnan(out['sales_zscore_by_store_region'].iloc[3]))  # zero std
        self.assertEqual(list(out.columns), ['sales_mean_by_store_region', 'sales_zscore_by_store_region'])

    def test_target_encoder_fits_per_fold(self):
        X, y = make_data()
        X['city'] = np.random.default_rng(0).choice(['a', 'b', 'c', 'd'], size=len(X))
        trainer = AccurateCrossTrainer(TargetEncodedPipeline(X), XGBRegressorWrapper(early_stopping_rounds=3),
                                       n_splits=3)
        fold_targets = [train_y.index for _, _, train_y, _ in trainer._get_splits(X, y)]

        with mock.patch.object(DTPipeline, 'fit_transform', autospec=True,
                               side_effect=DTPipeline.fit_transform) as fit_transform:
            score, _, _ = trainer.validate_model(X, y, log_level=0, params={'learning_rate': 0.3})

        self.assertTrue(np.isfinite(score))
        received = [call.args[2].index for call in fit_transform.call_args_list]
        self.assertEqual([list(index) for index in received], [list(index) for index in fold_targets])

    def test_encoders_in_a_pipeline(self):
        X, y = make_data()
        X['city'] = np.random.default_rng(0).choice(['a', 'b', 'c'], size=len(X))

        class EncodedPipeline(DTPipeline):
            def build_pipeline(self) -> ColumnTransformer:
                return ColumnTransformer([('num', SimpleImputer(), self.numerical_cols),
                                          ('count', CountEncoder(), ['city']),
                                          ('group', GroupAggregates(['city'], ['f0']), ['city', 'f0'])])

        out = EncodedPipeline(X).fit_transform(X, y)

        self.assertIn('count__city_count', out.columns)
        self.assertIn('group__f0_zscore_by_city', out.columns)
        self.assertFalse((out.dtypes == object).any())
