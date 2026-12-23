from pytorch_tabnet.tab_model import TabNetRegressor
from src.enums.objective import Objective
from src.models.tabnet_regressor import TabNetRegressorWrapper
from tests.data_load import load_regression_data
from tests.models.tabnet_wrapper_tests import TabNetWrapperTests
from tests.models.model_wrapper_base import ModelWrapperBase


class TestTabnetRegressor(TabNetWrapperTests, ModelWrapperBase):

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_regression_data()
        cls.model = TabNetRegressorWrapper(early_stopping_rounds=1)
        cls.base_model = TabNetRegressor
        cls.objective = Objective.REGRESSION

    def _validation_curve(self):
        return next(iter(self.model.get_loss()['0'].values())), False
