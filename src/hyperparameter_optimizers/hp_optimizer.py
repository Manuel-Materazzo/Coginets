import math
from abc import ABC, abstractmethod
from typing import Any

from pandas import DataFrame, Series

from src.enums.optimization_direction import OptimizationDirection, get_metric_direction
from src.models.model_wrapper import ModelWrapper
from src.trainers.trainer import Trainer


def describe_node(node: Any) -> tuple[str, str, dict]:
    """
    Describes one hyperopt space expression.
    Supports hp.uniform, hp.loguniform, hp.quniform, hp.uniformint, hp.randint and hp.choice between constants.
    :return: (label, kind, spec). kind is 'choice' (spec: options), 'uniform' or 'loguniform' (spec: low, high, in
        linear space), 'quniform' (spec: low, high, q) or 'randint' (spec: low, high, upper bound excluded).
    :raises NotImplementedError: for other expressions.
    """
    if node.name == 'switch':  # hp.choice
        choice, *options = node.pos_args
        label, distribution = choice.pos_args
        if distribution.name != 'randint':  # hp.pchoice
            raise NotImplementedError(distribution.name)
        if any(option.name != 'literal' for option in options):
            raise NotImplementedError('hp.choice between nested spaces')
        return label.obj, 'choice', {'options': [option.obj for option in options]}

    # hp.uniformint is int(float(...)), the other numeric spaces are float(...), hp.randint has no wrapper
    while node.name in ('int', 'float'):
        node = node.pos_args[0]
    if node.name != 'hyperopt_param':
        raise NotImplementedError(node.name)

    label, distribution = node.pos_args
    match distribution.name:
        case 'uniform':
            return label.obj, 'uniform', {'low': distribution.arg['low'].obj, 'high': distribution.arg['high'].obj}
        case 'loguniform':
            # hyperopt expresses loguniform bounds in log space
            return label.obj, 'loguniform', {'low': math.exp(distribution.arg['low'].obj),
                                             'high': math.exp(distribution.arg['high'].obj)}
        case 'quniform':
            return label.obj, 'quniform', {'low': distribution.arg['low'].obj, 'high': distribution.arg['high'].obj,
                                           'q': distribution.arg['q'].obj}
        case 'randint':
            # randint(upper) or randint(low, high)
            bounds = [arg.obj for arg in distribution.pos_args]
            low, high = bounds if len(bounds) == 2 else (0, bounds[0])
            return label.obj, 'randint', {'low': low, 'high': high}
        case _:
            raise NotImplementedError(distribution.name)


def _fits(kind: str, spec: dict, value: Any) -> bool:
    if kind == 'choice':
        return value in spec['options']
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if kind == 'randint':
        return spec['low'] <= value < spec['high']
    return spec['low'] <= value <= spec['high']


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

    def _starter_values(self) -> dict:
        """
        Returns the starter params that the Bayesian space can express (keys of the space, values inside its bounds or
        among its choices), keyed like the space: searches try them first.
        """
        starter = self.model_wrapper.get_starter_params()
        values = {}
        for key, node in self.model_wrapper.get_bayesian_space().items():
            if key not in starter:
                continue
            _, kind, spec = describe_node(node)
            if _fits(kind, spec, starter[key]):
                values[key] = starter[key]
        return values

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
