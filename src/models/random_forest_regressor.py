from sklearn.ensemble import RandomForestRegressor

from src.enums.objective import Objective
from src.models.sklearn_base import ForestBaseWrapper


class RandomForestRegressorWrapper(ForestBaseWrapper):

    def _get_model_class(self):
        return RandomForestRegressor

    def get_objective(self) -> Objective:
        return Objective.REGRESSION
