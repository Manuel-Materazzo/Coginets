from typing import Any

import numpy as np
from pytorch_tabnet.tab_model import TabNetClassifier

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.eval_metric import custom_eval_name, is_multiclass
from src.models.overrides.tabnet_classifier_override import TabNetClassifierOverride
from src.models.overrides.to_numpy import to_numpy
from src.models.tabnet_base import TabNetBaseWrapper
from src.utils.metrics import CustomMetric


class TabNetClassifierWrapper(TabNetBaseWrapper):

    def _get_model_class(self):
        return TabNetClassifier

    def _get_override_class(self):
        return TabNetClassifierOverride

    def get_objective(self) -> Objective:
        return Objective.CLASSIFICATION

    def _prepare_target(self, y: Any) -> np.ndarray:
        return to_numpy(y)

    def _get_eval_metric(self, y: Any, metric: AccuracyMetric | None = None) -> list[str]:
        if isinstance(metric, CustomMetric):
            name = custom_eval_name(metric, 'tabnet')
            return [name] if name else self._get_eval_metric(y)
        if metric == AccuracyMetric.Accuracy:
            return ["accuracy"]
        if metric == AccuracyMetric.LogLoss:
            return ["logloss"]
        # pytorch-tabnet's AUC only supports binary targets
        return ["logloss"] if is_multiclass(y) else ["auc"]

    def predict_proba(self, X: Any) -> np.ndarray:
        return self._positive_class_proba(self.model.predict_proba(self._features(X)))
