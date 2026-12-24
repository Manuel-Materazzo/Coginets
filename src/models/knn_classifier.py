from hyperopt import hp

from src.enums.objective import Objective
from src.models.sklearn_base import CappedKNeighborsClassifier, SklearnBaseWrapper


class KNNClassifierWrapper(SklearnBaseWrapper):
    """
    Nearest neighbours on standardized inputs. It has no seed: seeds change nothing. More neighbours than training rows
    become as many as the rows.
    """

    _scaled = True

    def _get_model_class(self):
        return CappedKNeighborsClassifier

    def get_objective(self) -> Objective:
        return Objective.CLASSIFICATION

    def get_starter_params(self) -> dict:
        return {'n_neighbors': 15, 'weights': 'distance'}

    def get_grid_space(self) -> list[dict]:
        return [
            {'recalibrate_iterations': False, 'n_neighbors': [15, 3, 5, 10, 25, 50]},
            {'recalibrate_iterations': False, 'weights': ['distance', 'uniform']},
        ]

    def get_bayesian_space(self) -> dict:
        return {
            'n_neighbors': hp.quniform('n_neighbors', 3, 50, 1),
            'weights': hp.choice('weights', ['uniform', 'distance']),
        }
