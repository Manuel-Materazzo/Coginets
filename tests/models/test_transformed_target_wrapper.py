import pickle
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.hyperparameter_optimizers.custom_grid_optimizer import CustomGridOptimizer
from src.hyperparameter_optimizers.default_grid_optimizer import DefaultGridOptimizer
from src.hyperparameter_optimizers.optuna_optimizer import OptunaOptimizer
from src.models.transformed_target_wrapper import TransformedTargetWrapper
from src.models.xgb_classifier import XGBClassifierWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer


class _ImputingPipeline(DTPipeline):

    def build_pipeline(self):
        return ColumnTransformer([('numbers', SimpleImputer(), self.numerical_cols)])


class TestTransformedTargetWrapper(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        X, y = make_regression(n_samples=200, n_features=5, n_informative=4, noise=5.0, random_state=0)
        cls.X = pd.DataFrame(X, columns=[f'f{i}' for i in range(5)])
        cls.y = pd.Series(np.exp(2 * y / y.std()))

    def setUp(self):
        self.inner = XGBRegressorWrapper(early_stopping_rounds=2)
        self.model = TransformedTargetWrapper(self.inner)

    def _trainer(self):
        return AccurateCrossTrainer(_ImputingPipeline(self.X), self.model, metric=AccuracyMetric.MAE, n_splits=2)

    def test_fit_and_predict_on_original_scale(self):
        self.model.fit(self.X, self.y, 30)
        predictions = self.model.predict(self.X)

        np.testing.assert_allclose(predictions, np.expm1(self.inner.predict(self.X)))
        self.assertLess(mean_absolute_error(self.y, predictions),
                        mean_absolute_error(self.y, np.full(len(self.y), self.y.median())) / 2)
        self.assertIs(self.model.model, self.inner.model)
        self.assertEqual(self.model.get_best_iteration(), 30)
        self.assertEqual(len(self.model.get_feature_importance(list(self.X.columns))), 5)

    def test_custom_functions(self):
        model = TransformedTargetWrapper(self.inner, func=np.sqrt, inverse_func=np.square)
        model.fit(self.X, self.y, 5)

        np.testing.assert_allclose(model.predict(self.X), np.square(self.inner.predict(self.X)))

    def test_one_function_only_raises(self):
        with self.assertRaises(ValueError):
            TransformedTargetWrapper(self.inner, func=np.sqrt)

    def test_target_outside_domain_raises(self):
        with self.assertRaises(ValueError):
            self.model.fit(self.X, self.y - self.y.max(), 5)

    def test_classification_model_raises(self):
        with self.assertRaises(ValueError):
            TransformedTargetWrapper(XGBClassifierWrapper())

    def test_wrapping_keeps_the_fitted_inner_model(self):
        self.inner.fit(self.X, self.y, 2)
        fitted = self.inner.model

        self.assertIs(TransformedTargetWrapper(self.inner).model, fitted)

    def test_delegation(self):
        self.assertEqual(self.model.get_objective(), Objective.REGRESSION)
        self.assertEqual(self.model.early_stopping_rounds, 2)
        self.assertEqual(self.model.get_starter_params(), self.inner.get_starter_params())
        self.assertEqual(self.model.with_learning_rate({}, 0.5), {'learning_rate': 0.5})
        with self.assertRaises(NotImplementedError):
            self.model.predict_proba(self.X)
        self.inner.with_eval_metric = Mock(return_value={'eval_metric': 'mae'})
        self.assertEqual(self.model.with_eval_metric({}, AccuracyMetric.MAE), {'eval_metric': 'mae'})
        self.inner.with_eval_metric.assert_called_once_with({}, AccuracyMetric.MAE)

    def test_cross_validation_with_early_stopping(self):
        trainer = self._trainer()

        accuracy, rounds, comparisons = trainer.validate_model(self.X, self.y, log_level=0,
                                                               output_prediction_comparison=True)

        self.assertGreaterEqual(rounds, 1)
        self.assertEqual(len(trainer.evals), 2)
        # the trainer's metric is measured on the original scale
        self.assertAlmostEqual(accuracy, mean_absolute_error(comparisons['real_values'], comparisons['predictions']),
                               delta=accuracy * 0.05)

    def test_pickle_round_trip(self):
        self.model.fit(self.X, self.y, 5)

        restored = pickle.loads(pickle.dumps(self.model))

        np.testing.assert_array_equal(restored.predict(self.X), self.model.predict(self.X))

    def test_base_model_predicts_on_original_scale(self):
        base_model = self.model.get_base_model(5, self.model.get_starter_params())
        base_model.set_params(max_depth=2)
        base_model.fit(self.X, self.y)

        self.assertEqual(base_model.regressor_.max_depth, 2)
        np.testing.assert_allclose(base_model.predict(self.X),
                                   np.expm1(base_model.regressor_.predict(self.X)), rtol=1e-5)

    def test_optimizers(self):
        self.inner.get_grid_space = lambda: [{'recalibrate_iterations': False, 'max_depth': [2, 3]}]
        for optimizer_class in (CustomGridOptimizer, DefaultGridOptimizer, OptunaOptimizer):
            with self.subTest(optimizer=optimizer_class.__name__):
                optimizer = optimizer_class(self._trainer(), self.model)
                optimizer.trials = 2

                params = optimizer.tune(self.X, self.y, 0.05)

                self.assertIn('max_depth', params)
                self.assertEqual(params['learning_rate'], 0.05)


if __name__ == '__main__':
    unittest.main()
