import math
from abc import abstractmethod
from typing import Any

import numpy as np
from pandas import DataFrame

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.model_inference_wrapper import ModelInferenceWrapper


class ModelWrapper(ModelInferenceWrapper):
    """
    Interface for wrapping a Model in order to standardize methods and properties names
    """

    # learning rate the library uses when the params set none, for the round cap
    _default_learning_rate: float = 0.1
    # the library's name of the seed parameter, and other names it accepts for it
    _seed_name: str = 'random_state'
    _seed_aliases: tuple[str, ...] = ()

    def __init__(self, early_stopping_rounds: int = 100, max_rounds: int | None = None):
        """
        :param early_stopping_rounds: rounds without improvement before early stopping ends a training.
        :param max_rounds: most rounds an early-stopped training may grow. None scales it with the learning rate,
            see get_max_rounds.
        """
        self.model = None
        self.early_stopping_rounds = early_stopping_rounds
        self.max_rounds = max_rounds
        # rounds requested by the last fit(); None when the last training used early stopping
        self._fitted_iterations: int | None = None

    def get_max_rounds(self, params: dict | None) -> int:
        """
        Returns the most rounds an early-stopped training may grow: max_rounds when given, otherwise
        max(2000, ceil(200 / learning rate)), so that low learning rates have room to converge.
        """
        if self.max_rounds is not None:
            return self.max_rounds
        learning_rate = (params or {}).get('learning_rate') or self._default_learning_rate
        return max(2000, math.ceil(200 / learning_rate))

    def with_learning_rate(self, params: dict, learning_rate: float) -> dict:
        """
        Returns a copy of the parameters configured to use the given learning rate.
        :param params:
        :param learning_rate:
        :return:
        """
        return {**(params or {}), 'learning_rate': learning_rate}

    def with_seed(self, params: dict | None, seed: int) -> dict:
        """
        Returns a copy of the parameters with the given seed, under the library's name, replacing any seed already set
        (under that name or an alias).
        """
        params = {key: value for key, value in (params or {}).items()
                  if key != self._seed_name and key not in self._seed_aliases}
        return {**params, self._seed_name: seed}

    def with_eval_metric(self, params: dict | None, metric: AccuracyMetric) -> dict:
        """
        Returns a copy of the parameters configured so that early stopping watches the given metric.
        The default changes nothing.
        """
        return dict(params or {})

    @staticmethod
    def _positive_class_proba(probabilities: np.ndarray) -> np.ndarray:
        """
        Reduces an (n, 2) probability matrix to the positive-class column; multiclass matrices are kept whole.
        """
        return probabilities if probabilities.shape[1] > 2 else probabilities[:, 1]

    @staticmethod
    def _importance_frame(importances: Any, features: Any, top: int = 50) -> DataFrame:
        """
        Builds the feature importance table: percentages over ALL features, truncated to the most important ones.
        """
        importances = np.asarray(importances, dtype=float)
        total = importances.sum()
        if total > 0:
            importances = importances / total * 100
        ranked = sorted(zip(importances, features), reverse=True)[:top]
        return DataFrame({'feats': [feat for _, feat in ranked], 'importance': [value for value, _ in ranked]})

    @abstractmethod
    def get_objective(self) -> Objective:
        """
        Returns the model default objective.
        :return:
        """

    @abstractmethod
    def get_base_model(self, iterations: int, params: dict | None = None) -> Any:
        """
        Trains the model for the given number of iterations.
        :param iterations:
        :param params:
        :return:
        """

    @abstractmethod
    def get_starter_params(self) -> dict:
        """
        Gets a dictionary of parameters that are considered a "starting point" for optimization.
        :return:
        """

    @abstractmethod
    def get_grid_space(self) -> list[dict]:
        """
        Gets the parameter space for gridsearch model optimization.
        :return:
        """

    @abstractmethod
    def get_bayesian_space(self) -> dict:
        """
        Gets the parameter space for bayesian model optimization.
        :return:
        """

    @abstractmethod
    def train_until_optimal(self, train_X, validation_X, train_y, validation_y, params) -> None:
        """
        Trains the model until the loss function stops improving.
        The number of rounds to train is then available through get_best_iteration().
        :param params:
        :param train_X:
        :param validation_X:
        :param train_y:
        :param validation_y:
        :return:
        """

    @abstractmethod
    def fit(self, X, y, iterations, params):
        """
        Trains the model for the given number of iterations.
        :param params:
        :param X:
        :param y:
        :param iterations:
        :return:
        """

    @abstractmethod
    def predict(self, X):
        """
        Predicts the target for the given input data.
        :param X:
        :return:
        """

    @abstractmethod
    def predict_proba(self, X):
        """
        Predicts the target probability for the given input data.
        :param X:
        :return:
        """

    @abstractmethod
    def get_best_iteration(self) -> int:
        """
        Gets the number of rounds to train (a count, at least 1) according to the most recent training.
        After early stopping this is the number of rounds up to and including the best one;
        after fit(X, y, iterations=n) it is exactly n.
        :return:
        """

    @abstractmethod
    def get_loss(self) -> dict[str, dict[str, list[float]]]:
        """
        Returns the training loss function as a dictionary.
        :return:
        """

    @abstractmethod
    def get_feature_importance(self, features):
        """
        Returns the feature importance of the provided columns.
        :return:
        """
