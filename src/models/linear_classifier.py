import numpy as np
from hyperopt import hp
from sklearn.linear_model import LogisticRegression

from src.enums.objective import Objective
from src.models.sklearn_base import SklearnBaseWrapper


class LinearClassifierWrapper(SklearnBaseWrapper):
    """
    Logistic regression on standardized inputs; C is the inverse of the L2 penalty.
    """

    _scaled = True
    _importance_kind = 'coefficients'
    _fixed_params = {'max_iter': 1000}

    def _get_model_class(self):
        return LogisticRegression

    def get_objective(self) -> Objective:
        return Objective.CLASSIFICATION

    def get_starter_params(self) -> dict:
        return {'C': 1.0, 'random_state': 0}

    def get_grid_space(self) -> list[dict]:
        return [{'recalibrate_iterations': False, 'C': [1.0, 0.001, 0.01, 0.1, 10.0, 100.0]}]

    def get_bayesian_space(self) -> dict:
        return {'C': hp.loguniform('C', np.log(1e-3), np.log(100))}
