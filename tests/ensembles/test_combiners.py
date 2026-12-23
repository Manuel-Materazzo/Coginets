import unittest

import numpy as np
from pandas import DataFrame, Series

from src.ensembles.combiners import StackingCombiner, WeightedCombiner, cross_fitted_score
from src.ensembles.stacked_ensemble import StackedEnsemble
from src.ensembles.weighted_ensemble import WeightedEnsemble
from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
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
