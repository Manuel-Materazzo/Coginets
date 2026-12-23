from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.enums.objective import Objective
from src.models.hgb_base import HGBBaseWrapper


class HGBClassifierWrapper(HGBBaseWrapper):

    def _get_model_class(self):
        return HistGradientBoostingClassifier

    def get_objective(self) -> Objective:
        return Objective.CLASSIFICATION

    def get_starter_params(self) -> dict:
        return {
            'loss': 'log_loss',
            'random_state': 0,
            'learning_rate': 0.1,
            'max_depth': None,
            'max_leaf_nodes': 31,
            'min_samples_leaf': 20,
            'l2_regularization': 0.0,
            'max_features': 1.0,
            'max_bins': 255
        }

    def predict_proba(self, X: Any) -> np.ndarray:
        return self._positive_class_proba(self.model.predict_proba(X))
