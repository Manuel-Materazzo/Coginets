import numpy as np
from hyperopt import hp
from sklearn.linear_model import Ridge

from src.enums.objective import Objective
from src.models.sklearn_base import SklearnBaseWrapper


class LinearRegressorWrapper(SklearnBaseWrapper):
    """
    Ridge regression on standardized inputs; alpha is the L2 penalty.
    """

    _scaled = True
    _importance_kind = 'coefficients'

    def _get_model_class(self):
        return Ridge

    def get_objective(self) -> Objective:
        return Objective.REGRESSION

    def get_starter_params(self) -> dict:
        return {'alpha': 1.0, 'random_state': 0}

    def get_grid_space(self) -> list[dict]:
        return [{'recalibrate_iterations': False, 'alpha': [1.0, 0.001, 0.01, 0.1, 10.0, 100.0]}]

    def get_bayesian_space(self) -> dict:
        return {'alpha': hp.loguniform('alpha', np.log(1e-3), np.log(100))}
