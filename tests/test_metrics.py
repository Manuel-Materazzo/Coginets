import math
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, log_loss, mean_absolute_error, \
    mean_absolute_percentage_error, mean_squared_error, mean_squared_log_error, r2_score, roc_auc_score

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.enums.optimization_direction import OptimizationDirection, get_metric_direction
from src.hyperparameter_optimizers.optuna_optimizer import OptunaOptimizer
from src.models.catboost_classifier import CatBoostClassifierWrapper
from src.models.hgb_regressor import HGBRegressorWrapper
from src.models.lgbm_classifier import LGBMClassifierWrapper
from src.models.lgbm_regressor import LGBMRegressorWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.utils.metrics import CLASSIFICATION_METRICS, REGRESSION_METRICS, CustomMetric, needs_probabilities, score, \
    to_metric_output
from tests.ensembles.test_ensemble_behaviour import NumericPipeline, make_data

Y_TRUE = np.array([3.0, 1.5, 4.0, 2.0])
Y_PRED = np.array([2.5, 1.0, 4.5, 2.5])
LABELS = np.array([0, 1, 1, 0, 1])
PROBABILITIES = np.array([0.2, 0.7, 0.6, 0.4, 0.9])


class TestMetrics(unittest.TestCase):

    def test_metric_sets(self):
        self.assertEqual(REGRESSION_METRICS, {AccuracyMetric.MAE, AccuracyMetric.MSE, AccuracyMetric.RMSE,
                                              AccuracyMetric.RMSLE, AccuracyMetric.MAPE, AccuracyMetric.R2})
        self.assertEqual(CLASSIFICATION_METRICS, {AccuracyMetric.AUC, AccuracyMetric.Accuracy, AccuracyMetric.QWK,
                                                  AccuracyMetric.LogLoss, AccuracyMetric.F1})

    def test_scores_match_sklearn(self):
        cases = [
            (AccuracyMetric.MAE, Y_TRUE, Y_PRED, mean_absolute_error(Y_TRUE, Y_PRED)),
            (AccuracyMetric.MSE, Y_TRUE, Y_PRED, mean_squared_error(Y_TRUE, Y_PRED)),
            (AccuracyMetric.RMSE, Y_TRUE, Y_PRED, math.sqrt(mean_squared_error(Y_TRUE, Y_PRED))),
            (AccuracyMetric.RMSLE, Y_TRUE, Y_PRED, math.sqrt(mean_squared_log_error(Y_TRUE, Y_PRED))),
            (AccuracyMetric.MAPE, Y_TRUE, Y_PRED, mean_absolute_percentage_error(Y_TRUE, Y_PRED)),
            (AccuracyMetric.R2, Y_TRUE, Y_PRED, r2_score(Y_TRUE, Y_PRED)),
            (AccuracyMetric.AUC, LABELS, PROBABILITIES, roc_auc_score(LABELS, PROBABILITIES)),
            (AccuracyMetric.LogLoss, LABELS, PROBABILITIES, log_loss(LABELS, PROBABILITIES)),
            (AccuracyMetric.Accuracy, LABELS, [0, 1, 0, 0, 1], accuracy_score(LABELS, [0, 1, 0, 0, 1])),
            (AccuracyMetric.QWK, [0, 1, 2, 2], [0, 2, 2, 1], cohen_kappa_score([0, 1, 2, 2], [0, 2, 2, 1],
                                                                                weights='quadratic')),
            (AccuracyMetric.F1, LABELS, [0, 1, 0, 0, 1], f1_score(LABELS, [0, 1, 0, 0, 1])),
            (AccuracyMetric.F1, [0, 1, 2, 2], [0, 2, 2, 1], f1_score([0, 1, 2, 2], [0, 2, 2, 1], average='macro')),
        ]
        for metric, y_true, y_pred, expected in cases:
            with self.subTest(metric=metric.value):
                self.assertAlmostEqual(score(metric, y_true, y_pred), expected)

    def test_rmsle_clips_negative_predictions(self):
        self.assertEqual(score(AccuracyMetric.RMSLE, [1, 2], [-5, 2]), score(AccuracyMetric.RMSLE, [1, 2], [0, 2]))

    def test_f1_positive_label_is_largest(self):
        self.assertAlmostEqual(score(AccuracyMetric.F1, [3, 7, 7], [7, 7, 3]),
                               f1_score([3, 7, 7], [7, 7, 3], pos_label=7))

    def test_needs_probabilities(self):
        for metric in AccuracyMetric:
            with self.subTest(metric=metric.value):
                self.assertEqual(needs_probabilities(metric), metric in (AccuracyMetric.AUC, AccuracyMetric.LogLoss))

    def test_directions(self):
        self.assertEqual(get_metric_direction(AccuracyMetric.LogLoss), OptimizationDirection.MINIMIZE)
        self.assertEqual(get_metric_direction(AccuracyMetric.RMSLE), OptimizationDirection.MINIMIZE)
        self.assertEqual(get_metric_direction(AccuracyMetric.MAPE), OptimizationDirection.MINIMIZE)
        self.assertEqual(get_metric_direction(AccuracyMetric.R2), OptimizationDirection.MAXIMIZE)
        self.assertEqual(get_metric_direction(AccuracyMetric.F1), OptimizationDirection.MAXIMIZE)

    def test_to_metric_output(self):
        classes = np.array([3, 7])
        np.testing.assert_array_equal(
            to_metric_output(np.array([0.2, 0.9]), AccuracyMetric.Accuracy, Objective.CLASSIFICATION, classes), [3, 7])
        np.testing.assert_array_equal(
            to_metric_output(np.array([0.2, 0.9]), AccuracyMetric.AUC, Objective.CLASSIFICATION, classes), [0.2, 0.9])
        matrix = np.array([[0.1, 0.7, 0.2], [0.5, 0.2, 0.3]])
        np.testing.assert_array_equal(
            to_metric_output(matrix, AccuracyMetric.QWK, Objective.CLASSIFICATION, np.array(['a', 'b', 'c'])),
            ['b', 'a'])
        np.testing.assert_array_equal(
            to_metric_output(np.array([1.5, 2.5]), AccuracyMetric.MAE, Objective.REGRESSION, None), [1.5, 2.5])

    def test_trainer_logloss_oof_are_probabilities(self):
        X, y = make_data(classes=2)
        trainer = AccurateCrossTrainer(NumericPipeline(X), LGBMClassifierWrapper(early_stopping_rounds=3),
                                       metric=AccuracyMetric.LogLoss, n_splits=3)

        accuracy, _, comparisons = trainer.validate_model(X, y, log_level=0, output_prediction_comparison=True)

        predictions = comparisons['predictions'].astype(float)
        self.assertTrue(((predictions > 0) & (predictions < 1)).all())
        self.assertGreater(accuracy, 0)

    def test_eval_metric_names(self):
        regression_y = pd.Series([1.0, 2.0, 3.0])
        three_classes = pd.Series([0, 1, 2])
        self.assertEqual(XGBRegressorWrapper._eval_metric_name(AccuracyMetric.RMSLE, regression_y), 'rmsle')
        self.assertIsNone(LGBMRegressorWrapper._eval_metric_name(AccuracyMetric.RMSLE, regression_y))
        self.assertEqual(CatBoostClassifierWrapper._eval_metric_name(AccuracyMetric.LogLoss, three_classes),
                         'MultiClass')
        self.assertEqual(CatBoostClassifierWrapper._eval_metric_name(AccuracyMetric.F1, three_classes),
                         'TotalF1:average=Macro')


def median_error(y_true, y_pred):
    return float(np.median(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


MEDIAN_ERROR = CustomMetric('MedAE', median_error, OptimizationDirection.MINIMIZE, Objective.REGRESSION,
                            eval_metrics={'xgboost': 'mae'})


class TestCustomMetric(unittest.TestCase):

    def test_custom_metric_scores_oof(self):
        X, y = make_data()
        trainer = AccurateCrossTrainer(NumericPipeline(X), XGBRegressorWrapper(early_stopping_rounds=3),
                                       metric=MEDIAN_ERROR, n_splits=3)

        accuracy, _, comparisons = trainer.validate_model(X, y, log_level=0, output_prediction_comparison=True,
                                                          params={'learning_rate': 0.3})

        folds = np.array_split(np.arange(len(comparisons)), 3)
        expected = np.mean([median_error(comparisons['real_values'].iloc[fold], comparisons['predictions'].iloc[fold])
                            for fold in folds])
        self.assertAlmostEqual(accuracy, expected)
        self.assertEqual(MEDIAN_ERROR.value, 'MedAE')

    def test_custom_metric_direction(self):
        X, y = make_data()
        trainer = AccurateCrossTrainer(NumericPipeline(X), XGBRegressorWrapper(), metric=MEDIAN_ERROR)

        self.assertIs(get_metric_direction(MEDIAN_ERROR), OptimizationDirection.MINIMIZE)
        self.assertIs(OptunaOptimizer(trainer, trainer.model_wrapper).direction, OptimizationDirection.MINIMIZE)

    def test_custom_metric_watched_by_early_stopping(self):
        X, y = make_data()
        model = XGBRegressorWrapper(early_stopping_rounds=3)

        model.train_until_optimal(X.iloc[:90], X.iloc[90:], y.iloc[:90], y.iloc[90:],
                                  model.with_eval_metric({}, MEDIAN_ERROR))

        self.assertEqual(next(iter(model.get_loss()['validation_0'])), 'mae')

    def test_custom_metric_without_library_name_keeps_default(self):
        self.assertIsNone(LGBMRegressorWrapper._eval_metric_name(MEDIAN_ERROR, pd.Series([1.0, 2.0])))

    def test_custom_metric_objective_mismatch_raises(self):
        X, _ = make_data()
        classification_metric = CustomMetric('odd', median_error, OptimizationDirection.MAXIMIZE,
                                             Objective.CLASSIFICATION)
        with self.assertRaises(ValueError):
            AccurateCrossTrainer(NumericPipeline(X), XGBRegressorWrapper(), metric=classification_metric)

    def test_hgb_watches_custom_metric(self):
        X, y = make_data()
        model = HGBRegressorWrapper(early_stopping_rounds=3)

        model.train_until_optimal(X.iloc[:90], X.iloc[90:], y.iloc[:90], y.iloc[90:],
                                  model.with_eval_metric({}, MEDIAN_ERROR))

        self.assertEqual(next(iter(model.get_loss()['validation_0'])), 'MedAE')
