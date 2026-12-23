import numpy as np
from pandas import DataFrame, Series
from hyperopt import STATUS_OK, Trials, fmin, space_eval, tpe

from src.enums.optimization_direction import OptimizationDirection
from src.hyperparameter_optimizers.hp_optimizer import HyperparameterOptimizer
from src.models.model_wrapper import ModelWrapper
from src.trainers.trainer import Trainer


class HyperoptBayesianOptimizer(HyperparameterOptimizer):
    def __init__(self, trainer: Trainer, model_wrapper: ModelWrapper,
                 direction: OptimizationDirection = OptimizationDirection.MINIMIZE, seed: int = 0):
        super().__init__(trainer, model_wrapper, direction=direction, seed=seed)
        self.y = None
        self.X = None
        self.trials = 100
        self.domain_space = model_wrapper.get_bayesian_space()
        self.model_wrapper = model_wrapper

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

        trials = Trials()

        best_hyperparams = fmin(fn=self.__objective,
                                space=self.domain_space,
                                algo=tpe.suggest,
                                max_evals=self.trials,
                                trials=trials,
                                rstate=np.random.default_rng(self.seed))

        # fmin returns labels and hp.choice indexes: space_eval turns them back into keys and values
        best = self.space_to_params(space_eval(self.domain_space, best_hyperparams))
        self.params = self.model_wrapper.with_learning_rate({**self.params, **best}, final_lr)

        return self.params

    def __objective(self, space: dict) -> dict:
        """
        Defines the objective function to be minimized.
        Trains a model with hyperparameters and returns the loss based on the trainer's metric.
        :return:
        """
        # hyperopt minimizes a loss function, in order to maximize we need to change the accuracy sign
        if self.direction == OptimizationDirection.MAXIMIZE:
            multiplier = -1
        elif self.direction == OptimizationDirection.MINIMIZE:
            multiplier = 1
        else:
            raise ValueError("Optimization direction unknown, can't optimize")

        params = {**self.params, **self.space_to_params(space)}
        accuracy, _, _ = self.trainer.validate_model(self.X, self.y, log_level=0, params=params)
        return {'loss': multiplier * accuracy, 'status': STATUS_OK}
