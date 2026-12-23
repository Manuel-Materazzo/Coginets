from typing import Any

import optuna
from pandas import DataFrame, Series

from src.enums.optimization_direction import OptimizationDirection
from src.hyperparameter_optimizers.hp_optimizer import HyperparameterOptimizer, describe_node
from src.models.model_wrapper import ModelWrapper
from src.trainers.trainer import Trainer


class OptunaOptimizer(HyperparameterOptimizer):
    def __init__(self, trainer: Trainer, model_wrapper: ModelWrapper,
                 direction: OptimizationDirection | None = None, seed: int = 0,
                 distributed: bool = False, n_trials: int = 100, timeout: float | None = None,
                 pruning: bool = True):
        """
        :param distributed: run the trials in parallel processes with optuna_distributed.
            Parallel trials finish in any order, so the seed no longer makes tuning reproducible.
            optuna_distributed does not support this on Windows without a Dask client. Disables pruning.
        :param n_trials: most trials to run.
        :param timeout: seconds after which no new trial starts, None for no limit.
        :param pruning: stop unpromising trials after a fold, with a median pruner (10 startup trials).
        """
        super().__init__(trainer, model_wrapper, direction=direction, seed=seed)
        self.distributed = distributed
        self.y = None
        self.X = None
        self.study = None
        self.trials = n_trials
        self.timeout = timeout
        self.pruning = pruning and not distributed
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

        pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1) if self.pruning \
            else optuna.pruners.NopPruner()
        self.study = optuna.create_study(direction=self.direction.value.lower(),
                                         sampler=optuna.samplers.TPESampler(seed=self.seed), pruner=pruner)
        labels = {key: describe_node(node)[0] for key, node in self.domain_space.items()}
        starter = self._starter_values()
        if starter:
            self.study.enqueue_trial({labels[key]: value for key, value in starter.items()})
        if self.distributed:
            import optuna_distributed
            self.study = optuna_distributed.from_study(self.study)
        self.study.optimize(self.__objective, n_trials=self.trials, timeout=self.timeout)

        best = self.study.best_trial.user_attrs['sampled_params']
        self.params = self.model_wrapper.with_learning_rate({**self.params, **best}, final_lr)

        return self.params

    def __objective(self, trial: Any) -> float:
        """
        Defines the objective function to be optimized.
        Trains a model with hyperparameters and returns the trainer's metric. With pruning, the running mean score is
        reported after every fold, and an unpromising trial stops there.
        :return:
        """
        sampled = {key: self.__suggest(trial, node) for key, node in self.domain_space.items()}
        # kept keyed like the space: study.best_params is keyed by hyperopt label instead
        trial.set_user_attr('sampled_params', sampled)

        def report(fold: int, running_mean: float) -> None:
            trial.report(running_mean, fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        accuracy, _, _ = self.trainer.validate_model(self.X, self.y, log_level=0, params={**self.params, **sampled},
                                                     on_fold=report if self.pruning else None)
        return accuracy

    @staticmethod
    def __suggest(trial: Any, node: Any) -> Any:
        """
        Converts a hyperopt space expression into the matching Optuna suggestion (see describe_node).
        """
        label, kind, spec = describe_node(node)
        match kind:
            case 'choice':
                return trial.suggest_categorical(label, spec['options'])
            case 'uniform':
                return trial.suggest_float(label, spec['low'], spec['high'])
            case 'loguniform':
                return trial.suggest_float(label, spec['low'], spec['high'], log=True)
            case 'quniform':
                return trial.suggest_int(label, spec['low'], spec['high'], step=int(spec['q']))
            case 'randint':
                return trial.suggest_int(label, spec['low'], spec['high'] - 1)
