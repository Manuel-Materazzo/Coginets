from lightgbm import LGBMRegressor

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.lgbm_regressor import LGBMRegressorWrapper
from tests.data_load import load_regression_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestLgmbRegresor(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.MAE, 2, 'l1'),
        (AccuracyMetric.MSE, 2, 'l2'),
        (AccuracyMetric.RMSE, 2, 'rmse'),
        (AccuracyMetric.MAPE, 2, 'mape'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_regression_data()
        cls.model = LGBMRegressorWrapper(early_stopping_rounds=1)
        cls.base_model = LGBMRegressor
        cls.objective = Objective.REGRESSION

    def _validation_curve(self):
        return next(iter(self.model.get_loss()['valid_0'].values())), False
