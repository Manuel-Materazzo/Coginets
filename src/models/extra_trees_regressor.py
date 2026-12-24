from sklearn.ensemble import ExtraTreesRegressor

from src.enums.objective import Objective
from src.models.sklearn_base import ForestBaseWrapper


class ExtraTreesRegressorWrapper(ForestBaseWrapper):

    def _get_model_class(self):
        return ExtraTreesRegressor

    def get_objective(self) -> Objective:
        return Objective.REGRESSION
