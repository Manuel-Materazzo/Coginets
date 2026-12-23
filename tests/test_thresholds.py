import pickle
import unittest

import numpy as np
from pandas import Series

from src.enums.accuracy_metric import AccuracyMetric
from src.models.xgb_regressor import XGBRegressorWrapper
from src.postprocessing.thresholds import BinaryThreshold, OrdinalThresholds, ThresholdedModel, fit_thresholds
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.utils.metrics import score
from tests.ensembles.test_ensemble_behaviour import NumericPipeline, make_data


def ordinal_scores(rows: int = 400, seed: int = 0) -> tuple[np.ndarray, Series]:
    rng = np.random.default_rng(seed)
    labels = Series(rng.choice([0, 1, 2, 3], size=rows, p=[0.4, 0.3, 0.2, 0.1]))
    return 1.3 * labels.to_numpy() + 0.4 + rng.normal(scale=0.5, size=rows), labels


def folds_of(rows: int, k: int = 5) -> Series:
    return Series(np.arange(rows) % k)


class TestOrdinalThresholds(unittest.TestCase):

    def test_ordinal_beats_rounding(self):
        scores, y = ordinal_scores()

        fitted = OrdinalThresholds().fit(scores, y)

        rounded = np.clip(np.round(scores), 0, 3)
        self.assertGreater(score(AccuracyMetric.QWK, y, fitted.apply(scores)), score(AccuracyMetric.QWK, y, rounded))

    def test_cutpoints_sorted_and_counted(self):
        scores, y = ordinal_scores()

        fitted = OrdinalThresholds().fit(scores, y)

        self.assertEqual(list(fitted.classes_), [0, 1, 2, 3])
        self.assertEqual(len(fitted.cutpoints_), 3)
        self.assertEqual(list(fitted.cutpoints_), sorted(fitted.cutpoints_))

    def test_scale_invariant(self):
        scores, y = ordinal_scores()

        np.testing.assert_array_equal(OrdinalThresholds().fit(scores, y).apply(scores),
                                      OrdinalThresholds().fit(scores * 100, y).apply(scores * 100))

    def test_probability_matrix_input(self):
        _, y = ordinal_scores()
        rng = np.random.default_rng(1)
        logits = np.eye(4)[y] * 2 + rng.normal(size=(len(y), 4))
        probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

        labels = OrdinalThresholds().fit(probabilities, y).apply(probabilities)

        self.assertEqual(labels.shape, (len(y),))
        self.assertTrue(set(labels) <= {0, 1, 2, 3})

    def test_labels_keep_the_original_classes(self):
        scores, y = ordinal_scores()

        labels = OrdinalThresholds().fit(scores, y * 10 + 5).apply(scores)

        self.assertTrue(set(labels) <= {5, 15, 25, 35})

    def test_initial_cutpoints_are_used(self):
        scores, y = ordinal_scores()

        fitted = OrdinalThresholds(initial_cutpoints=[0.9, 2.2, 3.5]).fit(scores, y)

        self.assertEqual(len(fitted.cutpoints_), 3)

    def test_apply_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            OrdinalThresholds().apply(np.zeros(3))


class TestBinaryThreshold(unittest.TestCase):

    def test_binary_threshold_imbalanced(self):
        rng = np.random.default_rng(0)
        y = Series((rng.uniform(size=2000) < 0.1).astype(int))
        # a model trained on 10% positives gives them low probabilities: positives 0.15 to 0.55, negatives below 0.35
        probabilities = np.where(y == 1, rng.uniform(0.15, 0.55, size=2000), rng.uniform(0, 0.35, size=2000))

        fitted = BinaryThreshold().fit(probabilities, y)

        self.assertLess(fitted.threshold_, 0.5)
        self.assertGreaterEqual(score(AccuracyMetric.F1, y, fitted.apply(probabilities)),
                                score(AccuracyMetric.F1, y, (probabilities > 0.5).astype(int)))
        self.assertEqual(list(fitted.classes_), [0, 1])

    def test_binary_labels_are_original(self):
        rng = np.random.default_rng(0)
        y = Series(np.where(rng.uniform(size=300) < 0.3, 'yes', 'no'))
        probabilities = np.clip((y == 'yes').to_numpy() * 0.4 + rng.uniform(0, 0.6, size=300), 0, 1)

        labels = BinaryThreshold().fit(probabilities, y).apply(probabilities)

        self.assertTrue(set(labels) <= {'no', 'yes'})


class TestFitThresholds(unittest.TestCase):

    def test_cross_fitted_not_above_in_sample(self):
        scores, y = ordinal_scores()

        fitted, cross_fitted = fit_thresholds(OrdinalThresholds(), scores, y, folds_of(len(y)))

        in_sample = score(AccuracyMetric.QWK, y, fitted.apply(scores))
        self.assertLessEqual(cross_fitted, in_sample + 1e-9)
        self.assertGreater(cross_fitted, 0.5)

    def test_class_missing_from_a_fold(self):
        scores, y = ordinal_scores(rows=200)
        y.iloc[:3] = 4
        scores[:3] = 6.0
        folds = Series(np.where(np.arange(200) < 3, 0, 1 + np.arange(200) % 4))

        fitted, cross_fitted = fit_thresholds(OrdinalThresholds(), scores, y, folds)

        self.assertTrue(np.isfinite(cross_fitted))
        self.assertEqual(list(fitted.classes_), [0, 1, 2, 3, 4])

    def test_thresholded_model_labels(self):
        X, y = make_data()
        labels = Series(np.digitize(y, np.quantile(y, [0.3, 0.6, 0.85])), index=y.index)
        trainer = AccurateCrossTrainer(NumericPipeline(X), XGBRegressorWrapper(early_stopping_rounds=3), n_splits=3)
        _, _, comparisons = trainer.validate_model(X, labels, log_level=0, params={'learning_rate': 0.3},
                                                   output_prediction_comparison=True, keep_models=True)
        thresholds, _ = fit_thresholds(OrdinalThresholds(), comparisons['predictions'], labels.loc[comparisons.index],
                                       comparisons['fold'])

        model = ThresholdedModel(trainer.final_model(X, labels, params={'learning_rate': 0.3}), thresholds)

        predictions = model.predict(X)
        self.assertTrue(set(predictions) <= {0, 1, 2, 3})
        self.assertTrue(model.takes_raw_rows)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(X), predictions)
