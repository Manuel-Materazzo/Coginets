import unittest

import numpy as np

from src.enums.accuracy_metric import AccuracyMetric
from src.models.catboost_regressor import CatBoostRegressorWrapper
from src.models.hgb_regressor import HGBRegressorWrapper
from src.models.lgbm_classifier import LGBMClassifierWrapper
from src.models.lgbm_regressor import LGBMRegressorWrapper
from src.models.tabnet_regressor import TabNetRegressorWrapper
from src.models.transformed_target_wrapper import TransformedTargetWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from tests.ensembles.test_ensemble_behaviour import NumericPipeline, make_data

PARAMS = {'learning_rate': 0.3, 'max_depth': 3, 'subsample': 0.5}


def oof(trainer, X, y, params=PARAMS, column='predictions'):
    _, _, comparisons = trainer.validate_model(X, y, log_level=0, params=params, output_prediction_comparison=True)
    return comparisons[column].reindex(y.index).to_numpy(dtype=float)


def xgb_trainer(X, **kwargs):
    return AccurateCrossTrainer(NumericPipeline(X), XGBRegressorWrapper(early_stopping_rounds=3), n_splits=3, **kwargs)


class TestSeeds(unittest.TestCase):

    def test_seeds_average_predictions(self):
        X, y = make_data()

        averaged = oof(xgb_trainer(X, seeds=[0, 1]), X, y)
        first, second = oof(xgb_trainer(X, seeds=[0]), X, y), oof(xgb_trainer(X, seeds=[1]), X, y)

        self.assertFalse(np.allclose(first, second))
        np.testing.assert_allclose(averaged, (first + second) / 2, rtol=1e-5)

    def test_no_seeds_behaves_as_before(self):
        X, y = make_data()

        np.testing.assert_allclose(oof(xgb_trainer(X), X, y), oof(xgb_trainer(X, seeds=[0]), X, y), rtol=1e-6)

    def test_fold_model_has_one_model_per_seed(self):
        X, y = make_data()
        trainer = xgb_trainer(X, seeds=[0, 1, 2])

        final = trainer.final_model(X, y, params=PARAMS)
        refit = trainer.final_model(X, y, params=PARAMS, strategy='refit')

        self.assertEqual([len(fold.models) for fold in final.folds], [3, 3, 3])
        self.assertEqual(len(refit.folds[0].models), 3)
        self.assertEqual(len({id(model) for fold in final.folds for model in fold.models}), 9)

    def test_with_seed_uses_library_name(self):
        cases = ((CatBoostRegressorWrapper(), {'random_state': 1, 'depth': 4}, {'random_seed': 5, 'depth': 4}),
                 (XGBRegressorWrapper(), {'seed': 1}, {'random_state': 5}),
                 (LGBMRegressorWrapper(), None, {'random_state': 5}),
                 (HGBRegressorWrapper(), {'random_state': 1}, {'random_state': 5}),
                 (TabNetRegressorWrapper(), {'seed': 1}, {'seed': 5}),
                 (TransformedTargetWrapper(CatBoostRegressorWrapper()), {'random_state': 1}, {'random_seed': 5}))
        for model, params, expected in cases:
            with self.subTest(type(model).__name__):
                self.assertEqual(model.with_seed(params, 5), expected)

    def test_label_metric_averages_probabilities(self):
        X, y = make_data(classes=2)
        y = y * 4 + 3

        def trainer(seeds):
            return AccurateCrossTrainer(NumericPipeline(X), LGBMClassifierWrapper(early_stopping_rounds=3),
                                        metric=AccuracyMetric.Accuracy, n_splits=3, seeds=seeds)

        params = {'learning_rate': 0.3, 'subsample': 0.5, 'subsample_freq': 1, 'colsample_bytree': 0.5}
        _, _, comparisons = trainer([0, 1]).validate_model(X, y, log_level=0, params=params,
                                                           output_prediction_comparison=True)
        probabilities = [oof(trainer([seed]), X, y, params, 'probabilities') for seed in (0, 1)]
        mean = (probabilities[0] + probabilities[1]) / 2

        comparisons = comparisons.reindex(y.index)
        np.testing.assert_allclose(comparisons['probabilities'], mean, rtol=1e-6)
        np.testing.assert_array_equal(comparisons['predictions'].to_numpy(), np.where(mean > 0.5, 7, 3))
