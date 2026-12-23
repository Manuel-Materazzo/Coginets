import math
import pickle
import unittest
from unittest import mock

import numpy as np
from pandas import DataFrame
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder

from src.enums.accuracy_metric import AccuracyMetric
from src.models.fitted_models import FoldAveragedModel
from src.models.lgbm_classifier import LGBMClassifierWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.trainers.cached_accurate_cross_trainer import CachedAccurateCrossTrainer
from src.trainers.simple_trainer import SimpleTrainer
from tests.ensembles.test_ensemble_behaviour import NumericPipeline, make_data

PARAMS = {'learning_rate': 0.3, 'max_depth': 3}


class ColorPipeline(DTPipeline):

    def build_pipeline(self) -> ColumnTransformer:
        return ColumnTransformer([
            ('num', SimpleImputer(), self.numerical_cols),
            ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), self.categorical_cols),
        ])


def regression_trainer(X, n_splits=3, trainer_class=AccurateCrossTrainer, **kwargs):
    return trainer_class(NumericPipeline(X), XGBRegressorWrapper(early_stopping_rounds=3), n_splits=n_splits,
                         **kwargs)


class TestFinalModel(unittest.TestCase):

    def test_fold_average_is_mean_of_fold_models(self):
        X, y = make_data()
        trainer = regression_trainer(X)

        final = trainer.final_model(X, y, params=PARAMS)

        self.assertIsInstance(final, FoldAveragedModel)
        self.assertEqual(len(final.folds), 3)
        expected = np.mean([fold.models[0].predict(fold.pipeline.transform(X)) for fold in final.folds], axis=0)
        np.testing.assert_allclose(final.predict(X), expected)

    def test_final_model_reuses_kept_models(self):
        X, y = make_data()
        trainer = regression_trainer(X)
        trainer.validate_model(X, y, log_level=0, params=PARAMS, keep_models=True)

        with mock.patch.object(trainer, 'validate_model', wraps=trainer.validate_model) as validate:
            trainer.final_model(X, y, params=dict(PARAMS))

        validate.assert_not_called()

    def test_final_model_validates_again_for_other_params(self):
        X, y = make_data()
        trainer = regression_trainer(X)
        trainer.validate_model(X, y, log_level=0, params=PARAMS, keep_models=True)

        with mock.patch.object(trainer, 'validate_model', wraps=trainer.validate_model) as validate:
            trainer.final_model(X, y, params={**PARAMS, 'max_depth': 2})

        validate.assert_called_once()

    def test_refit_scales_rounds(self):
        X, y = make_data()
        trainer = regression_trainer(X, n_splits=5)

        refit = trainer.final_model(X, y, params=PARAMS, strategy='refit')

        self.assertEqual(len(refit.folds), 1)
        self.assertEqual(refit.folds[0].models[0].get_best_iteration(), math.ceil(trainer.last_rounds * 5 / 4))
        unscaled = trainer.final_model(X, y, params=PARAMS, strategy='refit', scale_rounds=False)
        self.assertEqual(unscaled.folds[0].models[0].get_best_iteration(), trainer.last_rounds)

    def test_simple_trainer_refit_is_not_scaled(self):
        X, y = make_data()
        trainer = regression_trainer(X, trainer_class=SimpleTrainer)

        refit = trainer.final_model(X, y, params=PARAMS, strategy='refit')

        self.assertEqual(refit.folds[0].models[0].get_best_iteration(), trainer.last_rounds)

    def test_unknown_strategy_raises(self):
        X, y = make_data()
        with self.assertRaises(ValueError):
            regression_trainer(X).final_model(X, y, strategy='average')

    def test_cached_trainer_builds_fold_models(self):
        X, y = make_data()
        trainer = CachedAccurateCrossTrainer(NumericPipeline(X), XGBRegressorWrapper(early_stopping_rounds=3), X, y,
                                             n_splits=3)

        self.assertEqual(len(trainer.final_model(X, y, params=PARAMS).folds), 3)

    def test_transformed_input_raises(self):
        X, y = make_data()
        trainer = regression_trainer(X)
        final = trainer.final_model(X, y, params=PARAMS)

        with self.assertRaisesRegex(ValueError, 'raw rows'):
            final.predict(final.folds[0].pipeline.transform(X))

    def test_unseen_category_predicts(self):
        X, y = make_data()
        X['color'] = np.where(np.arange(len(X)) % 2 == 0, 'red', 'blue')
        trainer = AccurateCrossTrainer(ColorPipeline(X), XGBRegressorWrapper(early_stopping_rounds=3), n_splits=3)
        final = trainer.final_model(X, y, params=PARAMS)

        test_rows = X.head(2).copy()
        test_rows['color'] = 'green'

        self.assertTrue(np.isfinite(final.predict(test_rows)).all())

    def test_binary_labels_follow_metric(self):
        X, y = make_data(classes=2)
        y = y * 4 + 3
        for metric in (AccuracyMetric.Accuracy, AccuracyMetric.AUC):
            with self.subTest(metric=metric.value):
                trainer = AccurateCrossTrainer(NumericPipeline(X), LGBMClassifierWrapper(early_stopping_rounds=3),
                                               metric=metric, n_splits=3)
                predictions = trainer.final_model(X, y).predict(X)

                if metric == AccuracyMetric.Accuracy:
                    self.assertTrue(set(np.unique(predictions)) <= {3, 7})
                else:
                    self.assertTrue(((predictions > 0) & (predictions < 1)).all())

    def test_multiclass_proba_shape(self):
        X, y = make_data(classes=3)
        trainer = AccurateCrossTrainer(NumericPipeline(X), LGBMClassifierWrapper(early_stopping_rounds=3),
                                       metric=AccuracyMetric.Accuracy, n_splits=3)
        final = trainer.final_model(X, y)

        probabilities = final.predict_proba(X)

        self.assertEqual(probabilities.shape, (len(X), 3))
        np.testing.assert_array_equal(final.predict(X), np.unique(y)[np.argmax(probabilities, axis=1)])

    def test_regression_has_no_probabilities(self):
        X, y = make_data()
        with self.assertRaises(NotImplementedError):
            regression_trainer(X).final_model(X, y, params=PARAMS).predict_proba(X)

    def test_pickle_round_trip(self):
        X, y = make_data()
        final = regression_trainer(X).final_model(X, y, params=PARAMS)

        restored = pickle.loads(pickle.dumps(final))

        np.testing.assert_array_equal(restored.predict(X), final.predict(X))
        self.assertTrue(restored.takes_raw_rows)

    def test_final_model_isolated_from_trainer(self):
        X, y = make_data()
        trainer = regression_trainer(X)
        final = trainer.final_model(X, y, params=PARAMS)
        before = final.predict(X)

        trainer.validate_model(X, y, log_level=0, params={**PARAMS, 'max_depth': 1}, keep_models=True)
        trainer.final_model(X, y, params=PARAMS, strategy='refit')

        np.testing.assert_array_equal(final.predict(X), before)

    def test_fold_model_records_raw_columns(self):
        X, y = make_data()
        final = regression_trainer(X).final_model(X, y, params=PARAMS)

        self.assertEqual(final.folds[0].input_columns, list(X.columns))
        self.assertIsInstance(final.folds[0].transform(X), DataFrame)
