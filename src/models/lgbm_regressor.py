from lightgbm import LGBMRegressor

from src.enums.objective import Objective
from src.models.lgbm_base import LGBMBaseWrapper


class LGBMRegressorWrapper(LGBMBaseWrapper):

    def _get_model_class(self):
        return LGBMRegressor

    def get_objective(self) -> Objective:
        return Objective.REGRESSION

    def get_starter_params(self) -> dict:
        return {
            'boosting_type': 'gbdt',
            'force_col_wise': True,
            'num_leaves': 64,
            'max_depth': 10,
            'learning_rate': 0.1,
            'min_child_samples': 20,
            'reg_alpha': 0.2,
            'reg_lambda': 5,
            'colsample_bytree': 0.6,
            "colsample_bynode": 0.6,
            "extra_trees": True,
            "max_bin": 255,
            'subsample': 1.0,
            'subsample_freq': 1,
            'n_jobs': -1
        }

    def predict_proba(self, X):
        raise NotImplementedError("predict_proba is not supported on regression models")
