from sklearn.neural_network import MLPRegressor

from src.enums.objective import Objective
from src.models.sklearn_base import MLPBaseWrapper


class MLPRegressorWrapper(MLPBaseWrapper):

    def _get_model_class(self):
        return MLPRegressor

    def get_objective(self) -> Objective:
        return Objective.REGRESSION
