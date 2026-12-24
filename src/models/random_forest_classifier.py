from sklearn.ensemble import RandomForestClassifier

from src.enums.objective import Objective
from src.models.sklearn_base import ForestBaseWrapper


class RandomForestClassifierWrapper(ForestBaseWrapper):

    def _get_model_class(self):
        return RandomForestClassifier

    def get_objective(self) -> Objective:
        return Objective.CLASSIFICATION
