from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.random_forest_regressor import RandomForestRegressorWrapper
from tests.data_load import load_regression_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestRandomForestRegressor(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.MAE, 2, 'MAE'),
        (AccuracyMetric.RMSE, 2, 'RMSE'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_regression_data()
        cls.model = RandomForestRegressorWrapper(early_stopping_rounds=1)
        cls.base_model = RandomForestRegressor
        cls.objective = Objective.REGRESSION

    def test_forest_rounds_are_tree_stages(self):
        X, y = self._synthetic_data()

        self.model.train_until_optimal(*train_test_split(X, y, random_state=0))

        self.assertEqual(self.model.get_best_iteration() % 25, 0)
        self.assertEqual(len(self.model.model.estimators_), self.model.get_best_iteration())
