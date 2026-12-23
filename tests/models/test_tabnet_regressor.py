import numpy as np
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.tabnet_regressor import TabNetRegressorWrapper
from tests.data_load import load_regression_data
from tests.models.tabnet_wrapper_tests import TabNetWrapperTests
from tests.models.model_wrapper_base import ModelWrapperBase


class TestTabnetRegressor(TabNetWrapperTests, ModelWrapperBase):

    eval_metric_cases = (
        (AccuracyMetric.MAE, 2, 'mae'),
        (AccuracyMetric.MSE, 2, 'mse'),
        (AccuracyMetric.RMSE, 2, 'rmse'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_regression_data()
        cls.model = TabNetRegressorWrapper(early_stopping_rounds=1)
        cls.base_model = TabNetRegressor
        cls.objective = Objective.REGRESSION

    def test_target_scale_does_not_matter(self):
        X, y = make_regression(n_samples=600, n_features=10, n_informative=5, noise=5.0, random_state=0)
        train_X, test_X, train_y, test_y = train_test_split(X, y * 1e5, random_state=0)
        train_X, val_X, train_y, val_y = train_test_split(train_X, train_y, random_state=0)
        baseline = np.abs(test_y - train_y.mean()).mean()
        model = TabNetRegressorWrapper(early_stopping_rounds=20)
        params = model.with_eval_metric(model.get_starter_params(), AccuracyMetric.MAE)

        model.train_until_optimal(train_X, val_X, train_y, val_y, params)

        self.assertLess(np.abs(test_y - model.predict(test_X)).mean(), 0.7 * baseline)
        # the history is reported in the scale of the target
        best_mae = min(model.get_loss()['0']['mae'])
        self.assertAlmostEqual(np.abs(val_y - model.predict(val_X)).mean() / best_mae, 1, places=4)

        model.fit(train_X, train_y, iterations=model.get_best_iteration(), params=params)
        self.assertLess(np.abs(test_y - model.predict(test_X)).mean(), 0.7 * baseline)

        base_model = model.get_base_model(40, params)
        base_model.fit(train_X, train_y, eval_set=[(val_X, val_y)])
        self.assertLess(np.abs(test_y - base_model.predict(test_X).ravel()).mean(), 0.7 * baseline)

    def _validation_curve(self):
        return next(iter(self.model.get_loss()['0'].values())), False
