import functools
import unittest

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.pipelines.housing_prices_competition_dt_pipeline import HousingPricesCompetitionDTPipeline


def contract_test(test):
    """
    Runs the test only for wrappers that opted in with contract_v2; the others are reported as skipped.
    """
    @functools.wraps(test)
    def wrapper(self):
        if self.model is None:
            return
        if not self.contract_v2:
            self.skipTest("wrapper does not implement the contract yet")
        test(self)

    return wrapper


class ModelWrapperBase(unittest.TestCase):

    # enables the round-count / learning-rate / multiclass / importance contract tests
    contract_v2 = False

    @classmethod
    def setUpClass(cls):
        cls.X = None
        cls.y = None
        cls.model = None
        cls.base_model = None
        cls.objective = None

    def test_objective(self):
        if self.model is not None:
            self.assertEqual(self.model.get_objective(), self.objective)

    def test_base_model(self):
        if self.model is not None:
            self.assertIsInstance(self.model.get_base_model(10, {}), self.base_model)

    def test_starter_params(self):
        if self.model is not None:
            self.assertTrue(self.model.get_starter_params())

    def test_grid_space(self):
        if self.model is not None:
            self.assertTrue(self.model.get_grid_space())

    def test_bayesian_space(self):
        if self.model is not None:
            self.assertTrue(self.model.get_bayesian_space())

    def test_unfit_statistical_methods(self):
        if self.model is not None:
            self.model.model = None
            self.model.importances = None
            with self.assertRaises((ValueError, RuntimeError)):
                self.model.get_loss()
            with self.assertRaises((ValueError, RuntimeError)):
                self.model.get_feature_importance(self.X)

    def test_optimal_fit_and_statistical_methods(self):
        if self.model is not None:
            train_X, val_X, train_y, val_y = self._train_test_split()

            self.model.train_until_optimal(train_X, val_X, train_y, val_y)

            self.assertGreaterEqual(self.model.get_best_iteration(), 0)
            self.assertIsNotNone(self.model.get_loss())
            self.assertIsNotNone(self.model.get_feature_importance(self.X))

    def test_fit_and_predict(self):
        if self.model is not None:
            pipeline = HousingPricesCompetitionDTPipeline(self.X)
            train_X = pipeline.fit_transform(self.X)

            self.model.fit(train_X, self.y, 10)
            predictions = self.model.predict(train_X)

            self.assertIsNotNone(predictions)

    @contract_test
    def test_base_model_without_params(self):
        self.assertIsInstance(self.model.get_base_model(10, None), self.base_model)

    @contract_test
    def test_best_iteration_after_fixed_fit(self):
        X, y = self._synthetic_data()
        self.model.train_until_optimal(*train_test_split(X, y, random_state=0))

        self.model.fit(X, y, iterations=7)

        self.assertEqual(self.model.get_best_iteration(), 7)

    @contract_test
    def test_best_iteration_after_early_stopping(self):
        X, y = self._synthetic_data()
        self.model.fit(X, y, iterations=1)

        self.model.train_until_optimal(*train_test_split(X, y, random_state=0))
        best_iteration = self.model.get_best_iteration()

        self.assertGreaterEqual(best_iteration, 1)
        curve = self._validation_curve()
        if curve is not None:
            values, higher_is_better = curve
            best_index = np.argmax(values) if higher_is_better else np.argmin(values)
            self.assertEqual(best_iteration, best_index + 1)

    @contract_test
    def test_with_learning_rate(self):
        params = self.model.get_starter_params()
        original = dict(params)

        updated = self.model.with_learning_rate(params, 0.123)

        self.assertIsNot(updated, params)
        self.assertEqual(params, original)
        self.assertEqual(updated['learning_rate'], 0.123)

    @contract_test
    def test_feature_importance_is_percentage_of_all_features(self):
        X, y = self._synthetic_data(n_features=60, n_informative=60)
        self.model.fit(X, y, iterations=20)

        importance = self.model.get_feature_importance(list(X.columns))

        self.assertEqual(len(importance), 50)
        self.assertTrue(importance['importance'].is_monotonic_decreasing)
        self.assertLessEqual(importance['importance'].sum(), 100 + 1e-6)
        # equal importances: the top 50 of 60 must keep 50/60 of the total, not be rescaled to 100
        truncated = self.model._importance_frame([1] * 60, list(X.columns))
        self.assertAlmostEqual(truncated['importance'].sum(), 50 / 60 * 100)
        few_X, few_y = self._synthetic_data()
        self.model.fit(few_X, few_y, iterations=20)
        self.assertAlmostEqual(self.model.get_feature_importance(list(few_X.columns))['importance'].sum(), 100)

    @contract_test
    def test_binary_and_multiclass_predictions(self):
        if self.objective != Objective.CLASSIFICATION:
            return
        for n_classes in (2, 3):
            with self.subTest(n_classes=n_classes):
                X, y = self._synthetic_data(n_classes=n_classes)
                train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=0)
                expected_shape = (len(val_X),) if n_classes == 2 else (len(val_X), n_classes)

                for train in (lambda: self.model.train_until_optimal(train_X, val_X, train_y, val_y),
                              lambda: self.model.fit(train_X, train_y, iterations=5)):
                    train()
                    self.assertEqual(self.model.predict_proba(val_X).shape, expected_shape)
                    predictions = self.model.predict(val_X)
                    self.assertIsInstance(predictions, np.ndarray)
                    self.assertEqual(predictions.shape, (len(val_X),))

    @contract_test
    def test_user_seed_survives(self):
        X, y = self._synthetic_data()
        train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=0)
        params = {**self.model.get_starter_params(), self.seed_name: 42}
        params = self.model.with_eval_metric(params, self._default_metric())

        self.model.fit(train_X, train_y, iterations=2, params=params)
        self.assertEqual(self._seed_of(self.model.model), 42)
        self.model.train_until_optimal(train_X, val_X, train_y, val_y, params)
        self.assertEqual(self._seed_of(self.model.model), 42)
        self.assertEqual(self._seed_of(self.model.get_base_model(2, params)), 42)

        self.model.fit(train_X, train_y, iterations=2)
        self.assertEqual(self._seed_of(self.model.model), 0)

    @contract_test
    def test_early_stopping_watches_the_trainer_metric(self):
        for metric, n_classes, expected in self.eval_metric_cases:
            with self.subTest(metric=metric.value, n_classes=n_classes):
                X, y = self._synthetic_data(n_classes=n_classes)
                data = train_test_split(X, y, random_state=0)
                starter = self.model.get_starter_params()
                params = self.model.with_eval_metric(starter, metric)

                self.model.train_until_optimal(*data, params=params)

                self.assertEqual(self._watched_metric(), expected)
                self.assertNotIn('_eval_metric', starter)
                # the params stay valid for the constructors and a training without validation rows
                self.model.get_base_model(2, params).fit(data[0], data[2])
                self.model.fit(data[0], data[2], iterations=2, params=params)

    seed_name = 'random_state'
    # (trainer metric, number of classes, name of the metric early stopping is expected to watch)
    eval_metric_cases = ()

    def _default_metric(self):
        return AccuracyMetric.MAE if self.objective == Objective.REGRESSION else AccuracyMetric.AUC

    def _seed_of(self, model):
        return model.get_params()[self.seed_name]

    def _watched_metric(self):
        return next(iter(next(iter(self.model.get_loss().values()))))

    def _validation_curve(self):
        """
        Returns (validation metric per round, higher_is_better), or None when the wrapper does not expose it.
        """
        return None

    def _synthetic_data(self, n_features=10, n_informative=5, n_classes=2):
        if self.objective == Objective.CLASSIFICATION:
            X, y = make_classification(n_samples=200, n_features=n_features,
                                       n_informative=min(n_informative, n_features - 2),
                                       n_classes=n_classes, random_state=0)
        else:
            X, y = make_regression(n_samples=200, n_features=n_features, n_informative=n_informative,
                                   noise=10.0, random_state=0)
        return pd.DataFrame(X, columns=[f'f{i}' for i in range(n_features)]), pd.Series(y)

    def _train_test_split(self):
        pipeline = HousingPricesCompetitionDTPipeline(self.X)

        train_X, val_X, train_y, val_y = train_test_split(self.X, self.y, random_state=0)
        train_X = pipeline.fit_transform(train_X)
        val_X = pipeline.transform(val_X)

        return train_X, val_X, train_y, val_y
