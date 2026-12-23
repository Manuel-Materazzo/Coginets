from abc import ABC, abstractmethod
from typing import Any

from pandas import DataFrame, Series

from src.enums.optimization_direction import OptimizationDirection, get_metric_direction
from src.models.model_wrapper import ModelWrapper
from src.trainers.trainer import Trainer


class HyperparameterOptimizer(ABC):

    def __init__(self, trainer: Trainer, model_wrapper: ModelWrapper,
                 direction: OptimizationDirection | None = None, seed: int = 0):
        """
        :param direction: defaults to the direction of the trainer's metric.
        :param seed: seed of the random sampler, for reproducible tuning (grid searches have nothing random).
        """
        self.seed: int = seed
        self.trainer: Trainer = trainer
        self.model_wrapper: ModelWrapper = model_wrapper
        self.params: dict = model_wrapper.get_starter_params()
        self.direction: OptimizationDirection = direction or get_metric_direction(trainer.metric)

    @abstractmethod
    def tune(self, X: DataFrame, y: Series, final_lr: float) -> dict:
        """
        Does some computer magic to tune hyperparameters.
        Every call starts again from the model's starter params.
        :param X:
        :param y:
        :param final_lr: learning rate set on the returned params (not necessarily the one used while tuning).
        :return: a new dict of params.
        """

    def _reset_params(self) -> None:
        self.params = self.model_wrapper.get_starter_params()

    def get_optimal_boost_rounds(self, X: DataFrame, y: Series) -> int:
        """
        Gets the optimal boost rounds for the provided data and the current params
        :param X:
        :param y:
        :return:
        """
        _, optimal_boosting_rounds, _ = self.trainer.validate_model(X, y, log_level=0, params=self.params)
        return max(1, optimal_boosting_rounds)

    def space_to_params(self, space: dict) -> dict:
        """
        Casts the values sampled with hp.quniform to int (hyperopt returns them as floats).
        :param space: sampled values, keyed like the model's bayesian space.
        :return: a new dict.
        """
        bayesian_space = self.model_wrapper.get_bayesian_space()

        return {key: int(value) if self.__is_quniform(bayesian_space[key]) else value
                for key, value in space.items()}

    @staticmethod
    def __is_quniform(node: Any) -> bool:
        # hp.quniform builds float(hyperopt_param(label, quniform(...)))
        return node.name == 'float' and node.pos_args[0].pos_args[1].name == 'quniform'
