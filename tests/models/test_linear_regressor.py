import numpy as np
from sklearn.pipeline import Pipeline

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.linear_regressor import LinearRegressorWrapper
from tests.data_load import load_regression_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestLinearRegressor(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.MAE, 2, 'MAE'),
        (AccuracyMetric.RMSE, 2, 'RMSE'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_regression_data()
        cls.model = LinearRegressorWrapper(early_stopping_rounds=1)
        cls.base_model = Pipeline
        cls.objective = Objective.REGRESSION

    def _seed_of(self, model):
        return model.steps[-1][1].get_params()[self.seed_name]

    def _validation_curve(self):
        name, values = next(iter(self.model.get_loss()['validation_0'].items()))
        return values, name in ('AUC', 'accuracy')

    def test_linear_scales_inputs_internally(self):
        X, y = self._synthetic_data()
        scaled = X.assign(f0=X['f0'] * 1e6)

        self.model.fit(X, y, iterations=1)
        expected = self.model.predict(X)
        self.model.fit(scaled, y, iterations=1)

        np.testing.assert_allclose(self.model.predict(scaled), expected, rtol=1e-6)
