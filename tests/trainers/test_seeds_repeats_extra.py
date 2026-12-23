import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.ensembles.weighted_ensemble import WeightedEnsemble
from src.enums.accuracy_metric import AccuracyMetric
from src.models.catboost_regressor import CatBoostRegressorWrapper
from src.models.hgb_regressor import HGBRegressorWrapper
from src.models.lgbm_classifier import LGBMClassifierWrapper
from src.models.lgbm_regressor import LGBMRegressorWrapper
from src.models.tabnet_regressor import TabNetRegressorWrapper
from src.models.transformed_target_wrapper import TransformedTargetWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.utils.split_utils import ShuffledGroupKFold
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


class TestRepeats(unittest.TestCase):

    def test_grouped_regression_seed_changes_folds(self):
        X, y = make_data()
        X['group'] = np.arange(len(X)) % 12

        def folds(seed):
            trainer = AccurateCrossTrainer(NumericPipeline(X), XGBRegressorWrapper(), grouping_columns=['group'],
                                           n_splits=3, seed=seed)
            return {frozenset(val_y.index) for _, _, _, val_y in trainer._get_splits(X, y)}

        self.assertIsInstance(AccurateCrossTrainer(NumericPipeline(X), XGBRegressorWrapper(),
                                                   grouping_columns=['group']).get_kfold_type(), ShuffledGroupKFold)
        self.assertNotEqual(folds(0), folds(1))
        self.assertEqual(folds(0), folds(0))

    def test_repeats_average_oof(self):
        X, y = make_data()
        trainer = xgb_trainer(X, n_repeats=2)

        score, _, comparisons = trainer.validate_model(X, y, log_level=0, params=PARAMS,
                                                       output_prediction_comparison=True)

        self.assertTrue(comparisons.index.is_unique)
        self.assertEqual(sorted(comparisons.index), sorted(y.index))
        self.assertEqual(len(trainer.last_fold_scores), 6)
        self.assertAlmostEqual(score, np.mean(trainer.last_fold_scores))
        self.assertTrue(set(comparisons['fold']) <= {0, 1, 2})

    def test_repeats_average_each_row(self):
        X, y = make_data()
        captured = []
        trainer = xgb_trainer(X, n_repeats=2)
        original = trainer._train_and_score

        def capture(*args, **kwargs):
            result = original(*args, **kwargs)
            captured.append(result[2])
            return result

        trainer._train_and_score = capture
        _, _, comparisons = trainer.validate_model(X, y, log_level=0, params=PARAMS,
                                                   output_prediction_comparison=True)

        per_row = pd.concat(captured).groupby(level=0)['predictions'].mean()
        np.testing.assert_allclose(comparisons['predictions'].sort_index(), per_row.sort_index())

    def test_repeat_folds_use_the_next_seeds(self):
        X, y = make_data()

        repeated = [frozenset(val_y.index) for _, _, _, val_y in xgb_trainer(X, n_repeats=2)._get_splits(X, y)]
        second = [frozenset(val_y.index) for _, _, _, val_y in xgb_trainer(X, seed=1)._get_splits(X, y)]

        self.assertEqual(repeated[3:], second)

    def test_repeats_with_cv_raise(self):
        X, _ = make_data()
        with self.assertRaises(ValueError):
            AccurateCrossTrainer(NumericPipeline(X), XGBRegressorWrapper(), cv=KFold(3), n_repeats=2)

    def test_final_model_has_all_repeat_folds(self):
        X, y = make_data()

        final = xgb_trainer(X, n_repeats=2).final_model(X, y, params=PARAMS)

        self.assertEqual(len(final.folds), 6)

    def test_binary_repeats_recompute_labels(self):
        X, y = make_data(classes=2)
        trainer = AccurateCrossTrainer(NumericPipeline(X), LGBMClassifierWrapper(early_stopping_rounds=3),
                                       metric=AccuracyMetric.Accuracy, n_splits=3, n_repeats=2)

        _, _, comparisons = trainer.validate_model(X, y, log_level=0, params={'learning_rate': 0.3},
                                                   output_prediction_comparison=True)

        np.testing.assert_array_equal(comparisons['predictions'].to_numpy(),
                                      (comparisons['probabilities'] > 0.5).astype(int).to_numpy())

    def test_ensemble_accepts_repeated_members(self):
        X, y = make_data()
        pipeline = NumericPipeline(X)
        members = [{'trainer': AccurateCrossTrainer(pipeline, XGBRegressorWrapper(early_stopping_rounds=3), n_splits=3,
                                                    n_repeats=2),
                    'params': {**PARAMS, 'max_depth': depth}, 'optimizer': None} for depth in (1, 3)]
        ensemble = WeightedEnsemble(members)
        ensemble.trials = 10

        ensemble.validate_models_and_show_leaderboard(X, y)
        model = ensemble.train(X, y)

        self.assertEqual(len(model.members[0].folds), 6)
        self.assertEqual(model.predict(X).shape, (len(X),))


class TestExtraRows(unittest.TestCase):

    def _extra(self, rows: int = 30):
        extra_X, extra_y = make_data(rows=rows)
        return extra_X.set_axis(range(1000, 1000 + rows)), extra_y.set_axis(range(1000, 1000 + rows))

    def test_extra_rows_train_but_never_validate(self):
        X, y = make_data()
        extra = self._extra()
        trainer = xgb_trainer(X, extra_train=extra)
        fold_sizes = [len(train_y) for _, _, train_y, _ in trainer._get_splits(X, y)]

        with mock.patch.object(DTPipeline, 'fit_transform', autospec=True,
                               side_effect=DTPipeline.fit_transform) as fit_transform:
            _, _, comparisons = trainer.validate_model(X, y, log_level=0, params=PARAMS,
                                                       output_prediction_comparison=True)

        self.assertEqual([len(call.args[1]) for call in fit_transform.call_args_list],
                         [size + len(extra[1]) for size in fold_sizes])
        self.assertEqual(sorted(comparisons.index), sorted(y.index))

    def test_extra_rows_in_refit(self):
        X, y = make_data()
        extra = self._extra()
        trainer = xgb_trainer(X, extra_train=extra)
        trainer.validate_model(X, y, log_level=0, params=PARAMS, keep_models=True)

        with mock.patch.object(DTPipeline, 'fit_transform', autospec=True,
                               side_effect=DTPipeline.fit_transform) as fit_transform:
            trainer.final_model(X, y, params=PARAMS, strategy='refit')

        self.assertEqual([len(call.args[1]) for call in fit_transform.call_args_list], [len(X) + len(extra[1])])

    def test_extra_columns_mismatch_raises(self):
        X, y = make_data()
        extra_X, extra_y = self._extra()
        trainer = xgb_trainer(X, extra_train=(extra_X.drop(columns='f2'), extra_y))

        with self.assertRaisesRegex(ValueError, 'columns'):
            trainer.validate_model(X, y, log_level=0, params=PARAMS)
