import unittest
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
from pandas import DataFrame, Series
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.utils.validation import check_is_fitted

from src.enums.accuracy_metric import AccuracyMetric
from src.models.xgb_classifier import XGBClassifierWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.trainers.cached_accurate_cross_trainer import CachedAccurateCrossTrainer
from src.trainers.simple_trainer import SimpleTrainer


class NumericPipeline(DTPipeline):

    def build_pipeline(self) -> ColumnTransformer:
        return ColumnTransformer([('num', SimpleImputer(), self.numerical_cols)])


def make_data(rows: int = 120, features: int = 4, classes: int | None = None) -> tuple[DataFrame, Series]:
    rng = np.random.default_rng(0)
    X = DataFrame(rng.normal(size=(rows, features)), columns=[f'f{i}' for i in range(features)])
    if classes is None:
        return X, Series(X.sum(axis=1) + rng.normal(scale=0.1, size=rows), name='target')
    return X, Series(np.arange(rows) % classes, name='target')


def with_group_columns(X: DataFrame) -> DataFrame:
    X = X.copy()
    X['a'] = np.arange(len(X)) % 6
    X['b'] = np.where(np.arange(len(X)) % 4 < 2, 'x', 'y')
    return X


def make_trainer(trainer_class: type, X: DataFrame, y: Series, model=None, **kwargs):
    model = model or XGBRegressorWrapper(early_stopping_rounds=2)
    if trainer_class is CachedAccurateCrossTrainer:
        kwargs.update(X=X, y=y)
    return trainer_class(pipeline=NumericPipeline(X), model_wrapper=model, **kwargs)


ALL_TRAINERS = [SimpleTrainer, AccurateCrossTrainer, CachedAccurateCrossTrainer]


class TestGroupingColumnName(unittest.TestCase):

    def test_a_single_name_is_one_column(self):
        X, y = make_data()
        X['id'] = np.arange(len(X)) // 4

        trainer = make_trainer(SimpleTrainer, X, y, grouping_columns='id')

        self.assertEqual(['id'], trainer.grouping_columns)
        np.testing.assert_array_equal(X['id'].to_numpy(), trainer.get_groups(X))


class TestTrainerBehaviour(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        plt.switch_backend('Agg')

    def setUp(self):
        # the Agg backend cannot show figures; leaving them open lets the tests inspect them
        show = mock.patch.object(plt, 'show')
        show.start()
        self.addCleanup(show.stop)

    def tearDown(self):
        plt.close('all')

    def test_evals_do_not_accumulate_across_validations(self):
        X, y = make_data()
        for trainer_class in (AccurateCrossTrainer, CachedAccurateCrossTrainer):
            trainer = make_trainer(trainer_class, X, y, n_splits=3)
            trainer.validate_model(X, y, log_level=0)
            trainer.validate_model(X, y, log_level=0)
            self.assertEqual(len(trainer.evals), 3, trainer_class.__name__)

    def test_groups_are_one_key_per_combination_of_columns(self):
        X = DataFrame({'a': ['p|q', 'p', 'p|q', np.nan, np.nan], 'b': ['r', 'q|r', 'r', 's', 's']})
        X_numeric, y = make_data(rows=5)
        trainer = make_trainer(SimpleTrainer, X_numeric, y, grouping_columns=['a', 'b'])

        groups = trainer.get_groups(X)

        self.assertEqual(groups.shape, (5,))
        self.assertEqual(groups[0], groups[2])
        self.assertEqual(groups[3], groups[4])
        self.assertEqual(len(set(groups)), 3)
        self.assertIsNone(make_trainer(SimpleTrainer, X_numeric, y).get_groups(X))

    def test_multi_column_groups_are_never_split(self):
        for classes, model in ((None, XGBRegressorWrapper), (2, XGBClassifierWrapper)):
            X, y = make_data(classes=classes)
            X = with_group_columns(X)
            keys = X['a'].astype(str) + X['b']
            for trainer_class in ALL_TRAINERS:
                trainer = make_trainer(trainer_class, X, y, model=model(early_stopping_rounds=2),
                                       grouping_columns=['a', 'b'], n_splits=3)
                _, _, comparison = trainer.validate_model(X, y, log_level=0, output_prediction_comparison=True)

                if trainer_class is SimpleTrainer:
                    folds = [comparison.index]
                else:
                    folds = [val_X.index for _, val_X, _, _ in trainer._get_splits(X, y)]
                for fold in folds:
                    self.assertFalse(set(keys[fold]) & set(keys.drop(fold)), trainer_class.__name__)

    def test_simple_trainer_stratifies_classification(self):
        X, y = make_data(rows=100, classes=2)
        y = Series(([0] * 9 + [1]) * 10)
        trainer = make_trainer(SimpleTrainer, X, y, model=XGBClassifierWrapper(early_stopping_rounds=2))

        _, _, comparison = trainer.validate_model(X, y, log_level=0, output_prediction_comparison=True)

        self.assertEqual(len(comparison), 25)
        self.assertIn(comparison['real_values'].sum(), (2, 3))

    def test_cached_trainer_detects_modified_data(self):
        def scale_value(X, y):
            X.loc[0, 'f0'] += 1

        def rename_column(X, y):
            X.rename(columns={'f0': 'other'}, inplace=True)

        def shuffle_rows(X, y):
            X.sort_values('f1', inplace=True)

        def change_target(X, y):
            y.iloc[0] += 1

        for mutate in (scale_value, rename_column, shuffle_rows, change_target):
            X, y = make_data()
            trainer = make_trainer(CachedAccurateCrossTrainer, X, y, n_splits=2)
            trainer.validate_model(X.copy(), y.copy(), log_level=0)

            mutate(X, y)

            with self.assertRaises(ValueError, msg=mutate.__name__):
                trainer.validate_model(X, y, log_level=0)

    def test_metric_defaults_follow_the_objective(self):
        X, y = make_data()
        X_class, y_class = make_data(classes=2)
        for trainer_class in ALL_TRAINERS:
            regression = make_trainer(trainer_class, X, y)
            classification = make_trainer(trainer_class, X_class, y_class, model=XGBClassifierWrapper())
            self.assertEqual(regression.metric, AccuracyMetric.MAE)
            self.assertEqual(classification.metric, AccuracyMetric.AUC)

    def test_multiclass_auc(self):
        X, y = make_data(classes=3)
        for trainer_class in ALL_TRAINERS:
            trainer = make_trainer(trainer_class, X, y, model=XGBClassifierWrapper(early_stopping_rounds=2),
                                   n_splits=2)
            accuracy, _, _ = trainer.validate_model(X, y, log_level=0)
            self.assertTrue(0 <= accuracy <= 1)

    def test_pipeline_after_cross_validation_is_the_fitted_original(self):
        X, y = make_data()
        for trainer_class in (AccurateCrossTrainer, CachedAccurateCrossTrainer):
            trainer = make_trainer(trainer_class, X, y, n_splits=3)
            pipeline = trainer.pipeline

            trainer.validate_model(X, y, log_level=0)

            self.assertIs(trainer.pipeline, pipeline)
            check_is_fitted(pipeline.pipeline)
            *_, (train_X, _, _, _) = trainer._get_splits(X, y)
            imputer = pipeline.pipeline.named_transformers_['num']
            np.testing.assert_allclose(imputer.statistics_, train_X.mean().to_numpy())

    def test_pipeline_is_restored_when_a_fold_fails(self):
        X, y = make_data()
        trainer = make_trainer(AccurateCrossTrainer, X, y, n_splits=2)
        pipeline = trainer.pipeline

        with self.assertRaises(Exception):
            trainer.validate_model(X, y, log_level=0, params={'max_depth': -5})

        self.assertIs(trainer.pipeline, pipeline)

    def test_loss_plot_is_labelled_with_the_early_stopping_metric(self):
        X, y = make_data()
        trainer = make_trainer(AccurateCrossTrainer, X, y, metric=AccuracyMetric.MAE, n_splits=2)
        trainer.validate_model(X, y, log_level=0)

        trainer.show_loss()

        axes = plt.gcf().axes[0]

        self.assertEqual(axes.get_ylabel(), 'mae')
        self.assertEqual(len(axes.get_lines()), 2)

    def test_importance_plot_keeps_percentages_over_all_features(self):
        X, y = make_data(rows=300, features=60)
        trainer = make_trainer(SimpleTrainer, X, y)
        trainer.train_model(X, y, iterations=30)

        trainer.show_feature_importance(X)

        widths = [bar.get_width() for bar in plt.gcf().axes[0].patches]
        features = list(trainer.pipeline.transform(X).columns)
        expected = trainer.model_wrapper.get_feature_importance(features)['importance']
        np.testing.assert_allclose(widths, expected)
        self.assertLess(sum(widths), 99.9)


if __name__ == '__main__':
    unittest.main()
