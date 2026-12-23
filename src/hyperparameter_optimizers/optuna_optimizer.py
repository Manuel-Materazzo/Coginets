import math
from typing import Any

import optuna
from pandas import DataFrame, Series

from src.enums.optimization_direction import OptimizationDirection
from src.hyperparameter_optimizers.hp_optimizer import HyperparameterOptimizer
from src.models.model_wrapper import ModelWrapper
from src.trainers.trainer import Trainer


class OptunaOptimizer(HyperparameterOptimizer):
    def __init__(self, trainer: Trainer, model_wrapper: ModelWrapper,
                 direction: OptimizationDirection = OptimizationDirection.MINIMIZE, seed: int = 0,
                 distributed: bool = False):
        """
        :param distributed: run the trials in parallel processes with optuna_distributed.
            Parallel trials finish in any order, so the seed no longer makes tuning reproducible.
            optuna_distributed does not support this on Windows without a Dask client.
        """
        super().__init__(trainer, model_wrapper, direction=direction, seed=seed)
        self.distributed = distributed
        self.y = None
        self.X = None
        self.study = None
        self.trials = 100
        self.domain_space = model_wrapper.get_bayesian_space()

    def show_param_importance(self):
        optuna.visualization.plot_param_importances(self.study)

    def tune(self, X: DataFrame, y: Series, final_lr: float) -> dict:
        """
        Calculates the best hyperparameters for the dataset by performing a bayesian optimization
        Trains cross-validated model for each combination of hyperparameters, and picks the best based on the
        trainer's metric.
        :param X:
        :param y:
        :param final_lr:
        :return:
        """
        self._reset_params()
        self.X = X
        self.y = y

        self.study = optuna.create_study(direction=self.direction.value.lower(),
                                         sampler=optuna.samplers.TPESampler(seed=self.seed))
        if self.distributed:
            import optuna_distributed
            self.study = optuna_distributed.from_study(self.study)
        self.study.optimize(self.__objective, n_trials=self.trials)

        best = self.study.best_trial.user_attrs['sampled_params']
        self.params = self.model_wrapper.with_learning_rate({**self.params, **best}, final_lr)

        return self.params

    def __objective(self, trial: Any) -> float:
        """
        Defines the objective function to be optimized.
        Trains a model with hyperparameters and returns the trainer's metric.
        :return:
        """
        sampled = {key: self.__suggest(trial, node) for key, node in self.domain_space.items()}
        # kept keyed like the space: study.best_params is keyed by hyperopt label instead
        trial.set_user_attr('sampled_params', sampled)

        accuracy, _, _ = self.trainer.validate_model(self.X, self.y, log_level=0,
                                                     params={**self.params, **sampled})
        return accuracy

    @staticmethod
    def __suggest(trial: Any, node: Any) -> Any:
        """
        Converts a hyperopt space expression into the matching Optuna suggestion.
        Supports hp.uniform, hp.loguniform, hp.quniform, hp.uniformint, hp.randint and hp.choice between constants.
        """
        if node.name == 'switch':  # hp.choice
            choice, *options = node.pos_args
            label, distribution = choice.pos_args
            if distribution.name != 'randint':  # hp.pchoice
                raise NotImplementedError(distribution.name)
            if any(option.name != 'literal' for option in options):
                raise NotImplementedError('hp.choice between nested spaces')
            return trial.suggest_categorical(label.obj, [option.obj for option in options])

        # hp.uniformint is int(float(...)), the other numeric spaces are float(...), hp.randint has no wrapper
        while node.name in ('int', 'float'):
            node = node.pos_args[0]
        if node.name != 'hyperopt_param':
            raise NotImplementedError(node.name)

        label, distribution = node.pos_args
        label = label.obj
        match distribution.name:
            case 'uniform':
                return trial.suggest_float(label, distribution.arg['low'].obj, distribution.arg['high'].obj)
            case 'loguniform':
                # hyperopt expresses loguniform bounds in log space, optuna in linear space
                return trial.suggest_float(label, math.exp(distribution.arg['low'].obj),
                                           math.exp(distribution.arg['high'].obj), log=True)
            case 'quniform':
                return trial.suggest_int(label, distribution.arg['low'].obj, distribution.arg['high'].obj,
                                         step=int(distribution.arg['q'].obj))
            case 'randint':
                # randint(upper) or randint(low, high), upper bound excluded
                bounds = [arg.obj for arg in distribution.pos_args]
                low, high = bounds if len(bounds) == 2 else (0, bounds[0])
                return trial.suggest_int(label, low, high - 1)
            case _:
                raise NotImplementedError(distribution.name)
