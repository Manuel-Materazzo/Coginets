from sklearn.ensemble import ExtraTreesRegressor

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.extra_trees_regressor import ExtraTreesRegressorWrapper
from tests.data_load import load_regression_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestExtraTreesRegressor(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.MAE, 2, 'MAE'),
        (AccuracyMetric.RMSE, 2, 'RMSE'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_regression_data()
        cls.model = ExtraTreesRegressorWrapper(early_stopping_rounds=1)
        cls.base_model = ExtraTreesRegressor
        cls.objective = Objective.REGRESSION
