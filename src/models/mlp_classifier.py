from sklearn.neural_network import MLPClassifier

from src.enums.objective import Objective
from src.models.sklearn_base import MLPBaseWrapper


class MLPClassifierWrapper(MLPBaseWrapper):

    def _get_model_class(self):
        return MLPClassifier

    def get_objective(self) -> Objective:
        return Objective.CLASSIFICATION
