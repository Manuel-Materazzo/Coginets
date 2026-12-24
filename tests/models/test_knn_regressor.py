import numpy as np
from sklearn.pipeline import Pipeline

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.knn_regressor import KNNRegressorWrapper
from tests.data_load import load_regression_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestKNNRegressor(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.MAE, 2, 'MAE'),
        (AccuracyMetric.RMSE, 2, 'RMSE'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_regression_data()
        cls.model = KNNRegressorWrapper(early_stopping_rounds=1, permutation_importance_repeats=2)
        cls.base_model = Pipeline
        cls.objective = Objective.REGRESSION

    def _seed_of(self, model):
        return model.steps[-1][1].get_params()[self.seed_name]

    def test_user_seed_survives(self):
        self.skipTest("kNN has no seed")

    def _validation_curve(self):
        name, values = next(iter(self.model.get_loss()['validation_0'].items()))
        return values, name in ('AUC', 'accuracy')

    def test_fewer_rows_than_neighbours(self):
        X, y = self._synthetic_data()
        small_X, small_y = X.iloc[:5], y.iloc[:5]
        params = {**self.model.get_starter_params(), 'n_neighbors': 15}

        self.model.fit(small_X, small_y, iterations=1, params=params)
        base_model = self.model.get_base_model(1, params).fit(small_X, small_y)

        self.assertEqual(len(self.model.predict(X.iloc[:3])), 3)
        np.testing.assert_allclose(base_model.predict(X.iloc[:3]), self.model.predict(X.iloc[:3]))
