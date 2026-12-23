import pickle
import unittest
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
from pandas import DataFrame, Series
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.ensembles.stacked_ensemble import StackedEnsemble
from src.ensembles.weighted_ensemble import WeightedEnsemble
from src.enums.accuracy_metric import AccuracyMetric
from src.enums.optimization_direction import OptimizationDirection
from src.models.fitted_models import EnsembleModel, FoldModel
from src.models.xgb_classifier import XGBClassifierWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.trainers.cached_accurate_cross_trainer import CachedAccurateCrossTrainer
from src.trainers.simple_trainer import SimpleTrainer

ENSEMBLES = [WeightedEnsemble, StackedEnsemble]


class NumericPipeline(DTPipeline):

    def build_pipeline(self) -> ColumnTransformer:
        return ColumnTransformer([('num', SimpleImputer(), self.numerical_cols)])


class ScalingPipeline(DTPipeline):

    def build_pipeline(self) -> ColumnTransformer:
        return ColumnTransformer([('num', make_pipeline(SimpleImputer(), StandardScaler()), self.numerical_cols)])


def make_data(rows: int = 120, classes: int | None = None) -> tuple[DataFrame, Series]:
    rng = np.random.default_rng(0)
    X = DataFrame(rng.normal(size=(rows, 3)), columns=['f0', 'f1', 'f2'])
    signal = X.sum(axis=1) + rng.normal(scale=1.0, size=rows)
    if classes is None:
        return X, Series(signal, name='target')
    ranks = signal.rank(method='first').astype(int) - 1
    return X, Series(ranks * classes // rows, name='target')


class NoiseTrainer(AccurateCrossTrainer):
    """
    Its out of fold predictions are pure noise, unrelated to the target.
    """

    def validate_model(self, X, y, *args, **kwargs):
        accuracy, iterations, comparisons = super().validate_model(X, y, *args, **kwargs)
        column = 'probabilities' if 'probabilities' in comparisons else 'predictions'
        comparisons[column] = np.random.default_rng(1).uniform(size=len(comparisons))
        return accuracy, iterations, comparisons


class RecordingCombiner:
    """
    Wraps a combiner; its fresh copies record the rows they were fitted on and the rows they combine.
    """

    def __init__(self, inner, calls: list):
        self.inner = inner
        self.calls = calls
        self.fit_rows = None

    def fresh(self):
        return RecordingCombiner(self.inner.fresh(), self.calls)

    def fit(self, predictions, y, *args):
        self.fit_rows = y.index
        self.inner.fit(predictions, y, *args)
        return self

    def combine(self, predictions):
        self.calls.append((self.fit_rows, predictions.index))
        return self.inner.combine(predictions)

    def is_fitted(self):
        return self.inner.is_fitted()


def make_ensemble(ensemble_class: type, X: DataFrame, model_class: type = XGBRegressorWrapper,
                  depths: tuple = (1, 4), trainer_class: type = AccurateCrossTrainer, **kwargs):
    pipeline = NumericPipeline(X)
    members = []
    for depth in depths:
        model = model_class(early_stopping_rounds=3)
        members.append({'trainer': trainer_class(pipeline, model, n_splits=3, **kwargs),
                        'params': {'max_depth': depth, 'learning_rate': 0.3}, 'optimizer': None})
    ensemble = ensemble_class(members=members)
    if ensemble_class is WeightedEnsemble:
        ensemble.trials = 20
    return ensemble, pipeline


class TestEnsembleBehaviour(unittest.TestCase):

    def setUp(self):
        plt.switch_backend('Agg')
        show = mock.patch.object(plt, 'show')
        show.start()
        self.addCleanup(show.stop)

    def tearDown(self):
        plt.close('all')

    def test_binary_classification_with_auc_returns_probabilities(self):
        X, y = make_data(classes=2)
        for ensemble_class in ENSEMBLES:
            ensemble, pipeline = make_ensemble(ensemble_class, X, XGBClassifierWrapper)
            ensemble.train(X, y)
            predictions = ensemble.predict(X)

            self.assertEqual(ensemble.get_direction(), OptimizationDirection.MAXIMIZE)
            np.testing.assert_array_equal(predictions, ensemble.predict_proba(X))
            self.assertTrue(((predictions > 0) & (predictions < 1)).all())
            self.assertGreater(len(np.unique(predictions)), 2)
            ensemble.show_weights()

    def test_binary_classification_with_accuracy_returns_labels(self):
        X, y = make_data(classes=2)
        for ensemble_class in ENSEMBLES:
            ensemble, pipeline = make_ensemble(ensemble_class, X, XGBClassifierWrapper,
                                               metric=AccuracyMetric.Accuracy)
            ensemble.train(X, y)
            predictions = ensemble.predict(X)

            np.testing.assert_array_equal(predictions, (ensemble.predict_proba(X) > 0.5).astype(int))
            self.assertTrue(((ensemble.oof_predictions > 0) & (ensemble.oof_predictions < 1)).all().all())
            self.assertGreater((predictions == y).mean(), 0.6)

    def test_stacked_classification_uses_a_logistic_regression(self):
        X, y = make_data(classes=2)
        ensemble, _ = make_ensemble(StackedEnsemble, X, XGBClassifierWrapper)
        ensemble.validate_models_and_show_leaderboard(X, y)

        self.assertIsInstance(ensemble.meta_learner, LogisticRegression)

    def test_weights_are_optimized_in_the_direction_of_the_metric(self):
        for metric in (AccuracyMetric.AUC, AccuracyMetric.Accuracy):
            X, y = make_data(classes=2)
            ensemble, _ = make_ensemble(WeightedEnsemble, X, XGBClassifierWrapper, metric=metric)
            scores = []
            ensemble.validate_models_and_show_leaderboard(X, y)
            combiner = ensemble.combiner
            objective = combiner._objective

            def recording_objective(*args, **kwargs):
                scores.append(objective(*args, **kwargs))
                return scores[-1]

            # records the final search only, not the per fold ones
            combiner._objective = recording_objective
            combiner.fit(ensemble.oof_predictions, y, metric, ensemble.objective, ensemble.classes)
            combined = ensemble._combine(ensemble.oof_predictions)
            score = ensemble.members[0]['trainer'].calculate_accuracy(ensemble._to_metric_output(combined), y)

            self.assertEqual(score, max(scores), metric)

    def test_leaderboard_is_sorted_best_first(self):
        for model_class, classes, ascending in ((XGBRegressorWrapper, None, True),
                                                (XGBClassifierWrapper, 2, False)):
            X, y = make_data(classes=classes)
            ensemble, _ = make_ensemble(WeightedEnsemble, X, model_class, depths=(1, 2, 6))
            ensemble.validate_models_and_show_leaderboard(X, y)

            self.assertEqual(list(ensemble.leaderboard['accuracy']),
                             sorted(ensemble.leaderboard['accuracy'], reverse=not ascending))
            self.assertEqual(sorted(ensemble.leaderboard['member']), [0, 1, 2])

    def test_shuffled_y_index_gives_the_same_weights(self):
        X, y = make_data()
        labels = np.random.default_rng(1).permutation(len(y))
        for ensemble_class in ENSEMBLES:
            combined = []
            for index in (np.arange(len(y)), labels):
                indexed_X, indexed_y = X.set_axis(index), y.set_axis(index)
                ensemble, _ = make_ensemble(ensemble_class, indexed_X)
                ensemble.validate_models_and_show_leaderboard(indexed_X, indexed_y)
                self.assertEqual(list(ensemble.oof_predictions.index), list(index))
                combined.append(ensemble._combine(ensemble.oof_predictions))

            np.testing.assert_allclose(combined[0], combined[1])

    def test_duplicated_y_index_is_rejected(self):
        X, y = make_data()
        ensemble, _ = make_ensemble(WeightedEnsemble, X)

        with self.assertRaisesRegex(ValueError, 'unique'):
            ensemble.validate_models_and_show_leaderboard(X, y.set_axis(np.arange(len(y)) // 2))

    def test_multiclass_is_not_supported(self):
        X, y = make_data(classes=3)
        ensemble, _ = make_ensemble(WeightedEnsemble, X, XGBClassifierWrapper)

        with self.assertRaisesRegex(NotImplementedError, 'Multiclass'):
            ensemble.validate_models_and_show_leaderboard(X, y)

    def test_members_without_predictions_for_every_row_are_rejected(self):
        X, y = make_data()
        ensemble, _ = make_ensemble(WeightedEnsemble, X, trainer_class=SimpleTrainer)

        with self.assertRaisesRegex(ValueError, 'cross-validation'):
            ensemble.validate_models_and_show_leaderboard(X, y)

    def test_train_folds_does_not_retrain(self):
        X, y = make_data()
        for strategy, calls in (('folds', 0), ('refit', 1)):
            with self.subTest(strategy=strategy):
                ensemble, _ = make_ensemble(WeightedEnsemble, X)
                ensemble.validate_models_and_show_leaderboard(X, y)
                spies = [mock.patch.object(member['trainer'], 'train_model', wraps=member['trainer'].train_model)
                         for member in ensemble.members]
                trains = [spy.start() for spy in spies]
                for spy in spies:
                    self.addCleanup(spy.stop)

                model = ensemble.train(X, y, strategy=strategy)

                self.assertEqual([train.call_count for train in trains], [calls, calls])
                self.assertIsInstance(model, EnsembleModel)
                self.assertEqual(model.predict(X).shape, (len(X),))

    def test_members_with_different_pipelines(self):
        X, y = make_data()
        for ensemble_class in ENSEMBLES:
            with self.subTest(ensemble_class.__name__):
                ensemble, _ = make_ensemble(ensemble_class, X)
                ensemble.members[1]['trainer'] = AccurateCrossTrainer(
                    ScalingPipeline(X), XGBRegressorWrapper(early_stopping_rounds=3), n_splits=3)

                ensemble.train(X, y)

                self.assertEqual(ensemble.predict(X).shape, (len(X),))

    def test_ensemble_model_carries_no_training_rows(self):
        X, y = make_data()
        X['note'] = 'SENTINEL-1234'
        pipeline = NumericPipeline(X)
        trainers = [CachedAccurateCrossTrainer(pipeline, XGBRegressorWrapper(early_stopping_rounds=3), X, y, n_splits=3)
                    for _ in range(2)]
        ensemble = WeightedEnsemble([{'trainer': trainer, 'params': {'max_depth': depth, 'learning_rate': 0.3},
                                      'optimizer': None} for trainer, depth in zip(trainers, (1, 4))])
        ensemble.trials = 20

        model = ensemble.train(X, y)

        self.assertIn(b'SENTINEL-1234', pickle.dumps(ensemble))
        self.assertNotIn(b'SENTINEL-1234', pickle.dumps(model))

    def test_ensemble_model_pickle_round_trip(self):
        X, y = make_data(classes=2)
        for ensemble_class in ENSEMBLES:
            with self.subTest(ensemble_class.__name__):
                ensemble, _ = make_ensemble(ensemble_class, X, XGBClassifierWrapper)
                model = ensemble.train(X, y)

                restored = pickle.loads(pickle.dumps(model))

                np.testing.assert_array_equal(restored.predict(X), model.predict(X))
                np.testing.assert_array_equal(restored.predict_proba(X), model.predict_proba(X))
                self.assertTrue(restored.takes_raw_rows)

    def test_equal_fold_pipelines_transform_once(self):
        X, y = make_data()
        ensemble, _ = make_ensemble(WeightedEnsemble, X)
        model = ensemble.train(X, y)

        with mock.patch.object(FoldModel, 'transform', autospec=True, side_effect=FoldModel.transform) as transform:
            model.predict(X)

        # both members share the pipeline object, so each fold's pipelines are fitted on the same rows
        self.assertEqual(transform.call_count, 3)

    def test_iterations_are_stored_in_member_order(self):
        X, y = make_data()
        ensemble, _ = make_ensemble(WeightedEnsemble, X)
        ensemble.validate_models_and_show_leaderboard(X, y)

        by_member = ensemble.leaderboard.sort_values('member')['iterations']
        self.assertEqual(ensemble.iterations, list(by_member))
        self.assertNotEqual(*ensemble.iterations)

    def test_training_twice_replaces_the_models(self):
        X, y = make_data()
        for ensemble_class in ENSEMBLES:
            ensemble, _ = make_ensemble(ensemble_class, X)
            ensemble.train(X, y)
            first = ensemble.predict(X)
            ensemble.train(X, y)

            self.assertEqual(len(ensemble.model.members), 2)
            np.testing.assert_allclose(ensemble.predict(X), first)

    def test_later_trainer_use_does_not_change_the_ensemble(self):
        X, y = make_data()
        ensemble, _ = make_ensemble(WeightedEnsemble, X)
        ensemble.train(X, y)
        first = ensemble.predict(X)
        ensemble.members[0]['trainer'].train_model(X, -y, iterations=2)
        ensemble.members[0]['trainer'].validate_model(X, -y, log_level=0, keep_models=True)

        np.testing.assert_array_equal(ensemble.predict(X), first)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(ensemble)).predict(X), first)

    def test_predict_before_training_raises(self):
        X, y = make_data()
        for ensemble_class in ENSEMBLES:
            ensemble, _ = make_ensemble(ensemble_class, X)
            with self.assertRaisesRegex(RuntimeError, 'train'):
                ensemble.predict(X)

    def test_validation_is_redone_only_for_different_data(self):
        X, y = make_data()
        ensemble, _ = make_ensemble(WeightedEnsemble, X)
        ensemble.validate_models_and_show_leaderboard(X, y)
        leaderboard = ensemble.leaderboard
        ensemble.validate_models_and_show_leaderboard(X.copy(), y.copy())
        self.assertIs(ensemble.leaderboard, leaderboard)

        ensemble.validate_models_and_show_leaderboard(X.iloc[:90], y.iloc[:90])
        self.assertIsNot(ensemble.leaderboard, leaderboard)
        self.assertEqual(len(ensemble.oof_predictions), 90)

    def test_weight_trials_run_in_parallel_only_when_distributed(self):
        X, y = make_data()
        for distributed, n_jobs in ((False, 1), (True, -1)):
            ensemble, _ = make_ensemble(WeightedEnsemble, X)
            ensemble.distributed = distributed
            study = mock.MagicMock()
            study.best_params = {'weight0': 0.5, 'weight1': 0.5}

            with mock.patch('optuna.create_study', return_value=study), \
                    mock.patch('optuna_distributed.from_study', return_value=study) as from_study:
                ensemble.validate_models_and_show_leaderboard(X, y)

            self.assertEqual(from_study.called, distributed)
            self.assertEqual(study.optimize.call_args.kwargs['n_jobs'], n_jobs)

    def test_returns_the_cross_fitted_ensemble_score(self):
        for model_class, classes, metric in ((XGBRegressorWrapper, None, AccuracyMetric.MAE),
                                             (XGBClassifierWrapper, 2, AccuracyMetric.AUC),
                                             (XGBClassifierWrapper, 2, AccuracyMetric.Accuracy)):
            X, y = make_data(classes=classes)
            for ensemble_class in ENSEMBLES:
                ensemble, _ = make_ensemble(ensemble_class, X, model_class, metric=metric)
                score = ensemble.validate_models_and_show_leaderboard(X, y)

                trainer = ensemble.members[0]['trainer']
                expected = []
                for _, val_X, _, val_y in trainer._get_splits(X, y):
                    held_out = X.index.isin(val_X.index)
                    combined = ensemble._fit_and_combine(ensemble.oof_predictions[~held_out], y[~held_out],
                                                         ensemble.oof_predictions[held_out])
                    expected.append(trainer.calculate_accuracy(ensemble._to_metric_output(combined), y[held_out]))

                self.assertEqual(len(expected), 3)
                self.assertAlmostEqual(score, np.mean(expected))
                self.assertEqual(score, ensemble.score)
                self.assertNotAlmostEqual(score, ensemble.leaderboard['accuracy'].mean(), places=6)

    def test_each_fold_is_scored_by_a_combiner_that_did_not_see_it(self):
        X, y = make_data()
        for ensemble_class in ENSEMBLES:
            ensemble, _ = make_ensemble(ensemble_class, X)
            calls = []
            ensemble.combiner = RecordingCombiner(ensemble.combiner, calls)
            ensemble.validate_models_and_show_leaderboard(X, y)

            for fitted_rows, scored_rows in calls:
                self.assertEqual(len(fitted_rows.intersection(scored_rows)), 0)
                self.assertEqual(len(fitted_rows) + len(scored_rows), len(y))
            self.assertEqual(sorted(row for _, scored in calls for row in scored), list(y.index))

    def test_weights_sum_to_one(self):
        X, y = make_data()
        ensemble, _ = make_ensemble(WeightedEnsemble, X, depths=(1, 2, 4))
        ensemble.validate_models_and_show_leaderboard(X, y)

        self.assertAlmostEqual(ensemble.weights.sum(), 1.0)

    def test_a_meaningless_member_barely_counts(self):
        for model_class, classes in ((XGBRegressorWrapper, None), (XGBClassifierWrapper, 2)):
            X, y = make_data(rows=300, classes=classes)
            for ensemble_class in ENSEMBLES:
                pipeline = NumericPipeline(X)
                members = [{'trainer': trainer_class(pipeline, model_class(early_stopping_rounds=3), n_splits=3),
                            'params': {'max_depth': 2, 'learning_rate': 0.3}, 'optimizer': None}
                           for trainer_class in (AccurateCrossTrainer, NoiseTrainer)]
                ensemble = ensemble_class(members=members)
                if ensemble_class is WeightedEnsemble:
                    ensemble.trials = 100
                ensemble.validate_models_and_show_leaderboard(X, y)

                if ensemble_class is WeightedEnsemble:
                    self.assertLess(ensemble.weights.iloc[1], 0.05)
                else:
                    real, noise = np.abs(np.ravel(ensemble.meta_learner.coef_))
                    self.assertLess(noise, 0.2 * real)

    def test_members_with_different_folds_are_rejected(self):
        X, y = make_data()
        X['group'] = np.arange(len(X)) % 10
        for other in ({'n_splits': 2}, {'n_splits': 3, 'grouping_columns': ['group']}):
            ensemble, pipeline = make_ensemble(WeightedEnsemble, X)
            ensemble.members[1]['trainer'] = AccurateCrossTrainer(pipeline, XGBRegressorWrapper(), **other)

            with mock.patch.object(AccurateCrossTrainer, 'validate_model') as validate_model, \
                    self.assertRaisesRegex(ValueError, 'same validation folds'):
                ensemble.validate_models_and_show_leaderboard(X, y)
            validate_model.assert_not_called()

    def test_cached_and_plain_trainers_with_the_same_folds_can_be_mixed(self):
        X, y = make_data()
        ensemble, pipeline = make_ensemble(WeightedEnsemble, X)
        ensemble.members[1]['trainer'] = CachedAccurateCrossTrainer(pipeline, XGBRegressorWrapper(), X, y,
                                                                    n_splits=3)

        self.assertGreater(ensemble.validate_models_and_show_leaderboard(X, y), 0)

    def test_members_with_different_objectives_are_rejected(self):
        X, _ = make_data()
        first, _ = make_ensemble(WeightedEnsemble, X)
        second, _ = make_ensemble(WeightedEnsemble, X, XGBClassifierWrapper)

        with self.assertRaisesRegex(ValueError, 'objective'):
            WeightedEnsemble([first.members[0], second.members[0]])
