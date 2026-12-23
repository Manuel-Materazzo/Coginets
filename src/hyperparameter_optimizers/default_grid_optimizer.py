from functools import partial

from pandas import DataFrame, Series
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.enums.optimization_direction import OptimizationDirection, get_metric_direction
from src.hyperparameter_optimizers.hp_optimizer import HyperparameterOptimizer
from src.models.model_wrapper import ModelWrapper
from src.trainers.trainer import Trainer
from src.utils.logger import log
from src.utils.metrics import needs_probabilities, score


class DefaultGridOptimizer(HyperparameterOptimizer):
    def __init__(self, trainer: Trainer, model_wrapper: ModelWrapper,
                 direction: OptimizationDirection | None = None, seed: int = 0):
        super().__init__(trainer, model_wrapper, direction=direction, seed=seed)

    def __get_full_pipeline(self, optimal_boosting_rounds: int) -> Pipeline:
        """
        Gets a pipeline that includes model training
        :param optimal_boosting_rounds:
        :return:
        """
        base_model = self.trainer.model_wrapper.get_base_model(optimal_boosting_rounds, self.params.copy())
        return self.trainer.get_pipeline().get_pipeline_with_training(base_model)

    def tune(self, X: DataFrame, y: Series, final_lr: float, log_level=0) -> dict:
        """
        Calculates the best hyperparameters for the dataset by performing a grid search
        Trains a cross-validated model for each combination of hyperparameters, on the trainer's own folds, and picks
        the best based on the trainer's metric. The direction is not used: GridSearchCV knows which way is better
        for each metric.
        GridSearchCV can't early stop each combination, so the round count is estimated once before every step (the
        'recalibrate_iterations' flag of the grid space is ignored) and stays fixed within the step. Steps that change
        capacity (e.g. tree depth) are therefore biased towards the values that suit that count: prefer
        CustomGridOptimizer, which early stops every combination.
        :param log_level:
        :param X:
        :param y:
        :param final_lr:
        :return:
        """
        self._reset_params()
        index = 1

        # get a list of spaces to optimize using sequential steps
        for step_space in self.model_wrapper.get_grid_space():

            step_space = step_space.copy()

            # the previous step may have changed how many rounds are needed
            optimal_br = self.get_optimal_boost_rounds(X, y)
            # avoid to pass useless arguments to the model
            del step_space['recalibrate_iterations']

            # add 'model__' to every param, to adapt to the model training pipeline terminology
            step_space = {'model__' + key: value for key, value in step_space.items()}

            log.info("Step {}".format(index))
            # grid search for best params
            optimal_params = self.__do_grid_search(self.__get_full_pipeline(optimal_br), X, y, step_space, log_level)

            # remove 'model__' from every param in order to have clean values
            fixed_optimal_params = {key[7:]: value for key, value in optimal_params.items() if
                                    key.startswith('model__')}

            # update defaults with new optimal params
            self.params.update(fixed_optimal_params)
            index += 1

        self.params = self.model_wrapper.with_learning_rate(self.params, final_lr)

        return self.params

    def __do_grid_search(self, pipeline: Pipeline, X: DataFrame, y: Series, param_grid: dict, log_level=1) -> dict:
        """
        Trains cross-validated model for each combination of the provided hyperparameters, and picks the best based on
        the trainer's metric
        :param pipeline:
        :param X:
        :param y:
        :param param_grid:
        :return:
        """

        metric = self.trainer.metric
        minimize = get_metric_direction(metric) == OptimizationDirection.MINIMIZE
        scoring = make_scorer(partial(score, metric), greater_is_better=not minimize,
                              response_method='predict_proba' if needs_probabilities(metric) else 'predict')

        splits = list(self.trainer.get_kfold_type().split(X, y, self.trainer.get_groups(X)))
        # one combination at a time: the models already use all the cores
        grid_search = GridSearchCV(pipeline, param_grid, cv=splits, scoring=scoring, verbose=1, n_jobs=1)
        grid_search.fit(X, y)

        # sklearn negates error metrics so that greater is always better
        sign = -1 if minimize else 1

        if log_level > 0:
            log.result("Best parameters found", grid_search.best_params_)
            log.result("Best accuracy", sign * grid_search.best_score_)

        if log_level > 1:
            # Print all parameters and corresponding scores
            results = grid_search.cv_results_
            for i in range(len(results['params'])):
                log.detail(f"Parameters: {results['params'][i]}")
                log.detail(f"Accuracy: {sign * results['mean_test_score'][i]}")

        return grid_search.best_params_
