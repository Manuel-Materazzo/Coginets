import unittest
from unittest import mock

import numpy as np
from pandas import DataFrame, Series
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneGroupOut, TimeSeriesSplit
from sklearn.preprocessing import TargetEncoder

from src.enums.accuracy_metric import AccuracyMetric
from src.hyperparameter_optimizers.default_grid_optimizer import DefaultGridOptimizer
from src.models.model_wrapper import ModelWrapper
from src.models.xgb_classifier import XGBClassifierWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.trainers.cached_accurate_cross_trainer import CachedAccurateCrossTrainer
from src.trainers.simple_trainer import SimpleTrainer
from src.utils.split_utils import time_block_ids
from tests.trainers.test_trainer_behaviour import ALL_TRAINERS, make_data

fitted_indexes: list[list] = []


class FitSpy(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Records the rows of every fit. The list is global, so clones and copies report to it too."""

    def fit(self, X, y=None):
        fitted_indexes.append(list(X.index))
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return X


class SpyPipeline(DTPipeline):

    def build_pipeline(self) -> ColumnTransformer:
        return ColumnTransformer([('spy', FitSpy(), self.numerical_cols)])


class TargetEncodingPipeline(DTPipeline):

    def build_pipeline(self) -> ColumnTransformer:
        return ColumnTransformer([('te', TargetEncoder(), self.categorical_cols),
                                  ('num', SimpleImputer(), self.numerical_cols)])


class SmallGridWrapper(XGBRegressorWrapper):

    def get_grid_space(self) -> list[dict]:
        return [{'recalibrate_iterations': False, 'max_depth': [2, 3]},
                {'recalibrate_iterations': True, 'subsample': [0.8, 1.0]}]


def make(trainer_class: type, X: DataFrame, y: Series, pipeline_class: type = SpyPipeline, model=None, **kwargs):
    model = model or XGBRegressorWrapper(early_stopping_rounds=2)
    if trainer_class is CachedAccurateCrossTrainer:
        kwargs.update(X=X, y=y)
    return trainer_class(pipeline=pipeline_class(X), model_wrapper=model, **kwargs)


def make_labelled_data() -> tuple[DataFrame, Series]:
    X, y = make_data(rows=80)
    # labels that differ from positions
    X.index = y.index = np.arange(1000, 1080)
    return X, y


def expected_folds(trainer_class: type, trainer, X: DataFrame, y: Series) -> list[tuple[list, list]]:
    """(train labels, validation labels) of every split the trainer validates on."""
    if trainer_class is SimpleTrainer:
        train_X, val_X, _, _ = trainer._split(X, y)
        return [(list(train_X.index), list(val_X.index))]
    splits = trainer.get_kfold_type().split(X, y, trainer.get_groups(X))
    return [(list(X.index[train]), list(X.index[val])) for train, val in splits]


class TestPipelineNeverSeesValidationRows(unittest.TestCase):

    def setUp(self):
        fitted_indexes.clear()

    def test_every_fit_gets_only_the_training_rows_of_its_fold(self):
        X, y = make_labelled_data()
        for trainer_class in ALL_TRAINERS:
            for iterations in (None, 3):
                trainer = make(trainer_class, X, y, n_splits=3)
                folds = expected_folds(trainer_class, trainer, X, y)
                fitted_indexes.clear()

                trainer.validate_model(X, y, log_level=0, iterations=iterations)

                self.assertEqual(len(folds), len(fitted_indexes), trainer_class.__name__)
                for fitted, (train, validation) in zip(fitted_indexes, folds):
                    self.assertFalse(set(fitted) & set(validation), trainer_class.__name__)
                    self.assertEqual(train, fitted, trainer_class.__name__)

    def test_default_grid_search_fits_on_training_rows_and_refits_on_all(self):
        X, y = make_labelled_data()
        for trainer_class in ALL_TRAINERS:
            trainer = make(trainer_class, X, y, model=SmallGridWrapper(early_stopping_rounds=2), n_splits=3)
            allowed = [train for train, _ in expected_folds(trainer_class, trainer, X, y)]
            allowed += [list(X.index[train]) for train, _ in trainer.get_kfold_type().split(X, y)]
            fitted_indexes.clear()

            DefaultGridOptimizer(trainer, trainer.model_wrapper).tune(X, y, 0.1)

            full = list(X.index)
            # GridSearchCV refits the best candidate of each of the two steps on all rows
            self.assertEqual(2, fitted_indexes.count(full), trainer_class.__name__)
            for fitted in fitted_indexes:
                self.assertTrue(fitted == full or fitted in allowed, trainer_class.__name__)


class TestSupervisedPipeline(unittest.TestCase):

    def test_target_encoder_validates_and_trains_in_every_trainer(self):
        for classes, model in ((None, XGBRegressorWrapper), (2, XGBClassifierWrapper)):
            X, y = make_data(classes=classes)
            X['city'] = np.array(['a', 'b', 'c', 'd'])[np.arange(len(X)) % 4]
            for trainer_class in ALL_TRAINERS:
                trainer = make(trainer_class, X, y, TargetEncodingPipeline,
                               model=model(early_stopping_rounds=2), n_splits=3)

                trainer.validate_model(X, y, log_level=0)
                trainer.validate_model(X, y, log_level=0, iterations=3)
                trained, _ = trainer.train_model(X, y, iterations=3)

                self.assertEqual(len(trained.predict(trainer.pipeline.transform(X))), len(X))


class TestCustomSplitter(unittest.TestCase):

    def setUp(self):
        fitted_indexes.clear()

    def test_every_trainer_validates_on_the_given_splits(self):
        X, y = make_data()
        cv = TimeSeriesSplit(n_splits=3)
        splits = [(list(train), list(val)) for train, val in cv.split(X)]
        for trainer_class in ALL_TRAINERS:
            expected = splits[:1] if trainer_class is SimpleTrainer else splits
            trainer = make(trainer_class, X, y, cv=cv)
            pipeline = trainer.pipeline
            fitted_indexes.clear()

            _, _, comparison = trainer.validate_model(X, y, log_level=0, output_prediction_comparison=True)

            self.assertIs(trainer.get_kfold_type(), cv)
            self.assertEqual(3, trainer.n_splits)
            self.assertEqual([train for train, _ in expected], fitted_indexes, trainer_class.__name__)
            self.assertEqual([row for _, val in expected for row in val], list(comparison.index))
            self.assertIs(trainer.pipeline, pipeline)

    def test_last_fold_fits_the_trainer_pipeline_when_the_fold_count_is_unknown(self):
        X, y = make_data()
        X['patient'] = np.arange(len(X)) % 4
        trainer = make(AccurateCrossTrainer, X, y, cv=LeaveOneGroupOut(), grouping_columns='patient')
        original = trainer.pipeline
        used = []
        train_and_score = trainer._train_and_score

        def record(*args, **kwargs):
            used.append(trainer.pipeline)
            return train_and_score(*args, **kwargs)

        with mock.patch.object(trainer, '_train_and_score', side_effect=record):
            trainer.validate_model(X, y, log_level=0, iterations=2)

        self.assertIsNone(trainer.n_splits)
        self.assertEqual(4, len(used))
        self.assertIs(used[-1], original)
        self.assertNotIn(original, used[:-1])

    def test_default_grid_optimizer_searches_on_the_given_splits(self):
        X, y = make_data()
        cv = TimeSeriesSplit(n_splits=3)
        trainer = make(CachedAccurateCrossTrainer, X, y, model=SmallGridWrapper(early_stopping_rounds=2), cv=cv)

        with mock.patch('src.hyperparameter_optimizers.default_grid_optimizer.GridSearchCV',
                        wraps=GridSearchCV) as search:
            DefaultGridOptimizer(trainer, trainer.model_wrapper).tune(X, y, 0.1)

        self.assertEqual(2, search.call_count)
        for call in search.call_args_list:
            self.assertEqual([list(val) for _, val in cv.split(X)], [list(val) for _, val in call.kwargs['cv']])

    def test_an_object_without_split_is_refused(self):
        X, y = make_data()
        for cv in (5, 'kfold'):
            with self.assertRaises(TypeError):
                make(SimpleTrainer, X, y, cv=cv)


class TestSeed(unittest.TestCase):

    def test_seed_changes_the_folds(self):
        for classes, model, grouping in ((None, XGBRegressorWrapper, None), (2, XGBClassifierWrapper, None),
                                         (2, XGBClassifierWrapper, 'id')):
            X, y = make_data(classes=classes)
            X['id'] = np.arange(len(X)) // 4
            if grouping:
                # groups with different class counts: sklearn 1.5 can't reorder identical ones
                y = Series(np.random.default_rng(1).integers(0, 2, len(X)), name='target')
            for trainer_class in ALL_TRAINERS:
                def validation_rows(**kwargs):
                    trainer = make(trainer_class, X, y, model=model(), grouping_columns=grouping, **kwargs)
                    return [val for _, val in expected_folds(trainer_class, trainer, X, y)]

                self.assertEqual(validation_rows(), validation_rows(seed=0))
                self.assertEqual(validation_rows(seed=1), validation_rows(seed=1))
                self.assertNotEqual(validation_rows(seed=0), validation_rows(seed=1), trainer_class.__name__)

    def test_seed_changes_the_grouped_holdout(self):
        X, y = make_data()
        X['id'] = np.arange(len(X)) // 4
        holdouts = [list(make(SimpleTrainer, X, y, grouping_columns='id', seed=seed)._split(X, y)[1].index)
                    for seed in (0, 1)]

        self.assertNotEqual(*holdouts)

    def test_seed_is_ignored_with_a_splitter(self):
        X, y = make_data()
        trainer = make(AccurateCrossTrainer, X, y, cv=KFold(n_splits=3), seed=7)

        self.assertIs(trainer.get_kfold_type(), trainer.cv)


class TestEvalMetricHook(unittest.TestCase):

    def test_training_uses_the_parameters_returned_by_the_hook(self):
        X, y = make_data()
        model = mock.Mock(wraps=XGBRegressorWrapper(early_stopping_rounds=2))
        model.with_eval_metric.side_effect = lambda params, metric: {**(params or {}), 'max_depth': 2}
        trainer = SimpleTrainer(SpyPipeline(X), model, metric=AccuracyMetric.RMSE)

        trainer.train_model(X, y, iterations=2, params={'eta': 0.1})
        trainer.train_model(X, y, X, y)

        self.assertEqual([mock.call({'eta': 0.1}, AccuracyMetric.RMSE), mock.call(None, AccuracyMetric.RMSE)],
                         model.with_eval_metric.call_args_list)
        self.assertEqual({'eta': 0.1, 'max_depth': 2}, model.fit.call_args.args[3])
        self.assertEqual({'max_depth': 2}, model.train_until_optimal.call_args.args[4])

    def test_default_hook_returns_an_unchanged_copy(self):
        wrapper = XGBRegressorWrapper()
        params = {'max_depth': 3}
        base_hook = ModelWrapper.with_eval_metric

        result = base_hook(wrapper, params, AccuracyMetric.MAE)

        self.assertEqual(params, result)
        self.assertIsNot(params, result)
        self.assertEqual({}, base_hook(wrapper, None, AccuracyMetric.MAE))


class TestTimeBlockIds(unittest.TestCase):

    def test_blocks_are_contiguous_in_time_within_each_group(self):
        index = list('abcdefg')
        order = Series([3, 1, 2, 1, 2, 4, 3], index=index)
        groups = Series(['p', 'p', 'p', 'q', 'q', 'q', 'q'], index=index)

        ids = time_block_ids(order, 2, groups)

        self.assertEqual(index, list(ids.index))
        blocks = {frozenset(members.index) for _, members in ids.groupby(ids)}
        self.assertEqual({frozenset('bc'), frozenset('a'), frozenset('de'), frozenset('fg')}, blocks)
        self.assertEqual([0, 0, 1, 1], list(time_block_ids(Series([1, 2, 3, 4]), 2)))

    def test_block_size_must_be_positive(self):
        with self.assertRaises(ValueError):
            time_block_ids(Series([1, 2]), 0)


if __name__ == '__main__':
    unittest.main()
