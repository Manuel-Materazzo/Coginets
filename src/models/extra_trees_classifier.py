from sklearn.ensemble import ExtraTreesClassifier

from src.enums.objective import Objective
from src.models.sklearn_base import ForestBaseWrapper


class ExtraTreesClassifierWrapper(ForestBaseWrapper):

    def _get_model_class(self):
        return ExtraTreesClassifier

    def get_objective(self) -> Objective:
        return Objective.CLASSIFICATION
