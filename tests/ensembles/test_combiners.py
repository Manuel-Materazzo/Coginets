import unittest

import numpy as np
from pandas import DataFrame, Series

from src.ensembles.combiners import HillClimbingCombiner, RankAverageCombiner, StackingCombiner, WeightedCombiner, \
    cross_fitted_score
from src.ensembles.ensemble import Ensemble
from src.ensembles.stacked_ensemble import StackedEnsemble
from src.ensembles.weighted_ensemble import WeightedEnsemble
from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.utils.metrics import score
from src.models.xgb_classifier import XGBClassifierWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from tests.ensembles.test_ensemble_behaviour import make_data, make_ensemble


def member_predictions(rows: int = 100) -> tuple[DataFrame, Series]:
    rng = np.random.default_rng(0)
    y = Series(rng.normal(size=rows))
    predictions = DataFrame({'good': y + rng.normal(scale=0.3, size=rows),
                             'ok': y + rng.normal(scale=1.0, size=rows),
                             'bad': rng.normal(size=rows)})
    return predictions, y


class TestCombiners(unittest.TestCase):

    def test_weighted_weights_sum_to_one(self):
        predictions, y = member_predictions()

        combiner = WeightedCombiner(trials=30).fit(predictions, y, AccuracyMetric.MAE, Objective.REGRESSION, None)

        self.assertAlmostEqual(combiner.weights_.sum(), 1.0)
        self.assertEqual(list(combiner.weights_.index), list(predictions.columns))
        self.assertGreater(combiner.weights_['good'], combiner.weights_['bad'])

    def test_fresh_is_unfitted_with_same_settings(self):
        predictions, y = member_predictions()
        weighted = WeightedCombiner(trials=30, seed=4).fit(predictions, y, AccuracyMetric.MAE, Objective.REGRESSION,
                                                           None)
        stacking = StackingCombiner(max_iter=50).fit(predictions, y, AccuracyMetric.MAE, Objective.REGRESSION, None)

        fresh_weighted, fresh_stacking = weighted.fresh(), stacking.fresh()

        self.assertEqual((fresh_weighted.trials, fresh_weighted.seed), (30, 4))
        self.assertFalse(hasattr(fresh_weighted, 'weights_'))
        self.assertFalse(fresh_weighted.is_fitted())
        self.assertEqual(fresh_stacking.max_iter, 50)
        self.assertFalse(hasattr(fresh_stacking, 'meta_learner_'))

    def test_combine_before_fit_raises(self):
        predictions, _ = member_predictions()
        for combiner in (WeightedCombiner(), StackingCombiner()):
            with self.subTest(type(combiner).__name__), self.assertRaises(RuntimeError):
                combiner.combine(predictions)

    def test_stacking_classification_combines_probabilities(self):
        predictions, y = member_predictions()
        labels = (y > 0).astype(int)
        probabilities = 1 / (1 + np.exp(-predictions))

        combined = StackingCombiner().fit(probabilities, labels, AccuracyMetric.AUC, Objective.CLASSIFICATION,
                                          np.array([0, 1])).combine(probabilities)

        self.assertTrue(((combined > 0) & (combined < 1)).all())

    def test_cross_fitted_score_matches_ensemble(self):
        for model_class, classes, metric in ((XGBRegressorWrapper, None, AccuracyMetric.MAE),
                                             (XGBClassifierWrapper, 2, AccuracyMetric.Accuracy)):
            X, y = make_data(classes=classes)
            for ensemble_class in (WeightedEnsemble, StackedEnsemble):
                with self.subTest(ensemble=ensemble_class.__name__, metric=metric.value):
                    ensemble, _ = make_ensemble(ensemble_class, X, model_class, metric=metric)
                    ensemble.validate_models_and_show_leaderboard(X, y)
                    folds = [val_y.index for _, _, _, val_y in ensemble.members[0]['trainer']._get_splits(X, y)]

                    score = cross_fitted_score(ensemble.combiner, ensemble.oof_predictions, y, folds, metric,
                                               ensemble.objective, ensemble.classes)

                    self.assertAlmostEqual(score, ensemble.score)

    def test_hill_climbing_weights(self):
        predictions, y = member_predictions()
        best_single = min(score(AccuracyMetric.MAE, y, predictions[column]) for column in predictions)

        combiner = HillClimbingCombiner().fit(predictions, y, AccuracyMetric.MAE, Objective.REGRESSION, None)

        self.assertTrue((combiner.weights_ >= 0).all())
        self.assertAlmostEqual(combiner.weights_.sum(), 1.0)
        self.assertEqual(list(combiner.weights_.index), list(predictions.columns))
        self.assertEqual(combiner.weights_['bad'], 0)
        self.assertGreater(combiner.weights_['good'], combiner.weights_['ok'])
        self.assertLessEqual(score(AccuracyMetric.MAE, y, combiner.combine(predictions)), best_single)

    def test_hill_climbing_maximizes(self):
        predictions, y = member_predictions()
        labels = (y > 0).astype(int)
        probabilities = 1 / (1 + np.exp(-predictions))

        combiner = HillClimbingCombiner().fit(probabilities, labels, AccuracyMetric.AUC, Objective.CLASSIFICATION,
                                              np.array([0, 1]))

        self.assertEqual(combiner.weights_['bad'], 0)
        self.assertGreaterEqual(score(AccuracyMetric.AUC, labels, combiner.combine(probabilities)),
                                score(AccuracyMetric.AUC, labels, probabilities['good']))

    def test_rank_average_maps_to_oof_percentiles(self):
        predictions = DataFrame({'a': [0.1, 0.2, 0.3, 0.4], 'b': [10.0, 20.0, 30.0, 40.0]})
        labels = Series([0, 0, 1, 1])

        combiner = RankAverageCombiner(weights=[3, 1]).fit(predictions, labels, AccuracyMetric.AUC,
                                                           Objective.CLASSIFICATION, np.array([0, 1]))

        combined = combiner.combine(DataFrame({'a': [0.25, 0.0], 'b': [45.0, 20.0]}))
        np.testing.assert_allclose(combined, [(3 * 0.5 + 1 * 1.0) / 4, (3 * 0.0 + 1 * 0.5) / 4])

    def test_rank_average_single_row_matches_batch(self):
        X, y = make_data(classes=2)
        ensemble, _ = make_ensemble(WeightedEnsemble, X, XGBClassifierWrapper, metric=AccuracyMetric.AUC)
        ensemble = Ensemble(ensemble.members, RankAverageCombiner())

        model = ensemble.train(X, y)

        batch = model.predict(X)
        for row in (0, 7, 50):
            self.assertAlmostEqual(model.predict(X.iloc[[row]])[0], batch[row])
        self.assertTrue(((batch >= 0) & (batch <= 1)).all())

    def test_rank_average_rejects_label_metric(self):
        predictions, y = member_predictions()
        labels = (y > 0).astype(int)
        for metric, objective, target in ((AccuracyMetric.Accuracy, Objective.CLASSIFICATION, labels),
                                          (AccuracyMetric.MAE, Objective.REGRESSION, y)):
            with self.subTest(metric=metric.value), self.assertRaises(ValueError):
                RankAverageCombiner().fit(predictions, target, metric, objective, np.array([0, 1]))

    def test_new_combiners_fresh_and_unfitted(self):
        predictions, _ = member_predictions()
        for combiner in (HillClimbingCombiner(max_iterations=7), RankAverageCombiner(weights=[1, 2, 3])):
            with self.subTest(type(combiner).__name__):
                with self.assertRaises(RuntimeError):
                    combiner.combine(predictions)
                fresh = combiner.fresh()
                self.assertEqual(vars(fresh), vars(combiner))
                self.assertFalse(fresh.is_fitted())

    def test_ensemble_with_hill_climbing_trains_and_predicts(self):
        X, y = make_data()
        ensemble, _ = make_ensemble(WeightedEnsemble, X)
        ensemble = Ensemble(ensemble.members, HillClimbingCombiner())

        ensemble_score = ensemble.validate_models_and_show_leaderboard(X, y)
        model = ensemble.train(X, y)

        self.assertTrue(np.isfinite(ensemble_score))
        self.assertAlmostEqual(ensemble.combiner.weights_.sum(), 1.0)
        self.assertEqual(model.predict(X).shape, (len(X),))
