from xgboost import XGBRegressor

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.xgb_regressor import XGBRegressorWrapper
from tests.data_load import load_regression_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestXGBRegresor(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.MAE, 2, 'mae'),
        (AccuracyMetric.MSE, 2, 'rmse'),
        (AccuracyMetric.RMSE, 2, 'rmse'),
        (AccuracyMetric.MAPE, 2, 'mape'),
        (AccuracyMetric.R2, 2, 'rmse'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_regression_data()
        cls.model = XGBRegressorWrapper(early_stopping_rounds=1)
        cls.base_model = XGBRegressor
        cls.objective = Objective.REGRESSION

    def _validation_curve(self):
        metric, values = next(iter(self.model.get_loss()['validation_0'].items()))
        return values, metric == 'auc'
