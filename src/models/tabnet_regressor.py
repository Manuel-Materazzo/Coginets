from typing import Any

import numpy as np
from pytorch_tabnet.tab_model import TabNetRegressor

from src.enums.objective import Objective
from src.models.overrides.tabnet_regressor_override import TabNetRegressorOverride
from src.models.overrides.to_numpy import to_numpy
from src.models.tabnet_base import TabNetBaseWrapper


class TabNetRegressorWrapper(TabNetBaseWrapper):

    def _get_model_class(self):
        return TabNetRegressor

    def _get_override_class(self):
        return TabNetRegressorOverride

    def get_objective(self) -> Objective:
        return Objective.REGRESSION

    def _prepare_target(self, y: Any) -> np.ndarray:
        return to_numpy(y).reshape(-1, 1)

    def _get_eval_metric(self, y: Any) -> list[str]:
        return ["rmse"]

    def predict(self, X: Any) -> np.ndarray:
        return self.model.predict(to_numpy(X)).reshape(-1)

    def predict_proba(self, X):
        raise NotImplementedError("predict_proba is not supported on regression models")
