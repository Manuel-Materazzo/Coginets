
from catboost import CatBoostRegressor

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.catboost_regressor import CatBoostRegressorWrapper
from tests.data_load import load_regression_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestCatboostRegresor(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.MAE, 2, 'MAE'),
        (AccuracyMetric.MSE, 2, 'RMSE'),
        (AccuracyMetric.RMSE, 2, 'RMSE'),
        (AccuracyMetric.R2, 2, 'R2'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_regression_data()
        cls.model = CatBoostRegressorWrapper(early_stopping_rounds=1)
        cls.base_model = CatBoostRegressor
        cls.objective = Objective.REGRESSION

    def _validation_curve(self):
        return next(iter(self.model.get_loss()['validation'].values())), False
