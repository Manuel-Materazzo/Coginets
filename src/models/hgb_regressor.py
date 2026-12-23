from sklearn.ensemble import HistGradientBoostingRegressor

from src.enums.objective import Objective
from src.models.hgb_base import HGBBaseWrapper


class HGBRegressorWrapper(HGBBaseWrapper):

    def _get_model_class(self):
        return HistGradientBoostingRegressor

    def get_objective(self) -> Objective:
        return Objective.REGRESSION

    def get_starter_params(self) -> dict:
        return {
            'loss': 'squared_error',
            'random_state': 0,
            'learning_rate': 0.1,
            'max_depth': None,
            'max_leaf_nodes': 31,
            'min_samples_leaf': 20,
            'l2_regularization': 0.0,
            'max_features': 1.0,
            'max_bins': 255
        }

    def predict_proba(self, X):
        raise NotImplementedError("predict_proba is not supported on regression models")
