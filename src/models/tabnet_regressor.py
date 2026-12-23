from typing import Any

import numpy as np
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.preprocessing import StandardScaler

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.eval_metric import custom_eval_name
from src.models.overrides.tabnet_regressor_override import TabNetRegressorOverride
from src.models.overrides.to_numpy import to_numpy
from src.models.tabnet_base import TabNetBaseWrapper
from src.utils.metrics import CustomMetric


class TabNetRegressorWrapper(TabNetBaseWrapper):
    """
    Trains on the standardized target (statistics of the training rows only) and predicts in the original scale.
    """

    # class default: wrappers pickled before target scaling have no scaler
    _target_scaler: StandardScaler | None = None

    def _get_model_class(self):
        return TabNetRegressor

    def _get_override_class(self):
        return TabNetRegressorOverride

    def get_objective(self) -> Objective:
        return Objective.REGRESSION

    def _prepare_target(self, y: Any) -> np.ndarray:
        column = to_numpy(y).reshape(-1, 1)
        return column if self._target_scaler is None else self._target_scaler.transform(column)

    def _fit_target(self, y: Any) -> None:
        self._target_scaler = StandardScaler().fit(to_numpy(y).reshape(-1, 1))

    def _get_eval_metric(self, y: Any, metric: AccuracyMetric | None = None) -> list[str]:
        if isinstance(metric, CustomMetric):
            name = custom_eval_name(metric, 'tabnet')
            return [name] if name else self._get_eval_metric(y)
        # the target is standardized, so log-scale metrics can't be watched; R2 stops on the same epoch as RMSE
        return [{AccuracyMetric.MAE: 'mae', AccuracyMetric.MSE: 'mse'}.get(metric, 'rmse')]

    def predict(self, X: Any) -> np.ndarray:
        predictions = self.model.predict(self._features(X))
        if self._target_scaler is not None:
            predictions = self._target_scaler.inverse_transform(predictions)
        return predictions.reshape(-1)

    def get_loss(self) -> dict[str, dict[str, list[float]]]:
        """
        The validation history, converted from the standardized target back to the original scale.
        """
        loss = super().get_loss()
        if self._target_scaler is None:
            return loss
        scale = float(self._target_scaler.scale_[0])
        factors = {'mae': scale, 'rmse': scale, 'mse': scale ** 2}
        return {dataset: {name: [value * factors.get(name, 1.0) for value in values] for name, values in curves.items()}
                for dataset, curves in loss.items()}

    def predict_proba(self, X):
        raise NotImplementedError("predict_proba is not supported on regression models")
