from abc import abstractmethod
from typing import Any

import numpy as np
from pandas import DataFrame
from hyperopt import hp
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, mean_absolute_error, mean_gamma_deviance, mean_pinball_loss, \
    mean_poisson_deviance, mean_squared_error

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.optimization_direction import OptimizationDirection, get_metric_direction
from src.models.eval_metric import add_eval_metric, split_eval_metric, with_default_seed
from src.models.model_wrapper import ModelWrapper
from src.utils.metrics import needs_probabilities, score



class HGBBaseWrapper(ModelWrapper):

    # validation history of the last early-stopped training, in the shape get_loss() returns
    _loss_history: dict | None = None

    _default_learning_rate = 0.1
    _seed_name = 'random_state'
    _seed_aliases = ()

    def __init__(self, early_stopping_rounds: int = 100, permutation_importance_repeats=10,
                 max_rounds: int | None = None):
        super().__init__(early_stopping_rounds=early_stopping_rounds, max_rounds=max_rounds)
        self.permutation_importance_repeats = permutation_importance_repeats
        # permutation importances are expensive: computed on demand from the stored (X, y) and then cached
        self.importances = None
        self._importance_data = None

    def __getstate__(self) -> dict:
        # keep datasets out of pickled model artifacts
        return {**self.__dict__, '_importance_data': None}

    @abstractmethod
    def _get_model_class(self):
        """Returns the sklearn model class (HistGradientBoostingRegressor or HistGradientBoostingClassifier)."""

    @staticmethod
    def _model_params(params: dict) -> dict:
        """
        Seeded, and splitting pandas category columns natively (not the default of the pinned scikit-learn).
        """
        return {'categorical_features': 'from_dtype', **with_default_seed(params)}

    def get_base_model(self, iterations: int, params: dict | None = None) -> Any:
        params, _ = split_eval_metric(params)
        params = {**self._model_params(params), 'max_iter': iterations, 'early_stopping': False}
        return self._get_model_class()(
            **params
        )

    def with_eval_metric(self, params: dict | None, metric: AccuracyMetric) -> dict:
        """
        Early stopping watches the metric (every trainer metric is supported), unless params set scoring='loss',
        which keeps the training loss.
        """
        return add_eval_metric(params, metric)

    def get_grid_space(self) -> list[dict]:
        return [
            {
                'recalibrate_iterations': False,
                'max_depth': list(range(3, 10)),
                'min_samples_leaf': list(range(20, 101, 20))
            },
            {
                'recalibrate_iterations': False,
                'max_bins': [50, 100, 150, 200, 255]
            },
            {
                'recalibrate_iterations': False,
                'l2_regularization': [0, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1]
            }
        ]

    def get_bayesian_space(self) -> dict:
        return {
            'max_leaf_nodes': hp.quniform("max_leaf_nodes", 31, 100, 1),
            'max_depth': hp.quniform("max_depth", 3, 10, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf", 20, 100, 1),
            'l2_regularization': hp.uniform("l2_regularization", 0.0, 1.0),
            'max_features': hp.uniform("max_features", 0.5, 1.0),
            'max_bins': hp.quniform("max_bins", 2, 255, 1)
        }

    def fit(self, X, y, iterations, params=None):
        self.model = self.get_base_model(iterations, params)
        self.model.fit(X, y)
        self._loss_history = None
        self._fitted_iterations = int(iterations)
        self._store_importance_data(X, y)

    def train_until_optimal(self, train_X, validation_X, train_y, validation_y, params=None):
        """
        Picks the number of rounds on the given validation rows, which never enter fit: HGB's own early stopping would
        hold out random training rows instead. Without validation rows, that internal holdout is the fallback.
        The model is then fitted on the training rows for exactly the best number of rounds.
        """
        self._fitted_iterations = None
        params, metric = split_eval_metric(params)
        if validation_X is not None and validation_y is not None:
            scoring = params.get('scoring')
            if scoring not in (None, 'loss'):
                raise ValueError(f"HGB early stopping supports the trainer's metric or scoring='loss', not {scoring!r}")
            if scoring == 'loss':
                metric = None
            history, best_iteration = self._search_iterations(train_X, validation_X, train_y, validation_y,
                                                              params, metric)
            importance_data = (validation_X, validation_y)
        else:
            history, best_iteration = self._search_internal_holdout(train_X, train_y, params)
            metric = None
            importance_data = (train_X, train_y)

        self.model = self.get_base_model(best_iteration, {**params, 'warm_start': False})
        self.model.fit(train_X, train_y)
        self._loss_history = {'validation_0': {'loss' if metric is None else metric.value: history}}
        self._store_importance_data(*importance_data)

    def _search_iterations(self, train_X, validation_X, train_y, validation_y, params: dict,
                           metric: AccuracyMetric | None) -> tuple[list[float], int]:
        """
        Grows one model in warm-started stages until the validation curve stops improving for early_stopping_rounds.
        :return: the validation curve up to the stopping round, and the best number of rounds.
        """
        higher_is_better = metric is not None and get_metric_direction(metric) == OptimizationDirection.MAXIMIZE
        patience = max(self.early_stopping_rounds, 1)
        max_rounds = self.get_max_rounds(params)
        model = self.get_base_model(0, {**params, 'warm_start': True})
        target = 0
        while True:
            target = min(max(2 * target, 100), max_rounds)
            model.set_params(max_iter=target)
            model.fit(train_X, train_y)

            history, best = [], 0
            for index, value in enumerate(self._validation_curve(model, validation_X, validation_y, metric)):
                history.append(value)
                if index == 0 or (value > history[best] if higher_is_better else value < history[best]):
                    best = index
                elif index - best >= patience:
                    return history, best + 1
            if target == max_rounds:
                return history, best + 1

    @staticmethod
    def _validation_curve(model: Any, X: Any, y: Any, metric: AccuracyMetric | None):
        """
        Yields the metric (or, without one, the training loss of the model) after each round.
        """
        classification = hasattr(model, 'predict_proba')
        uses_probabilities = classification and (metric is None or needs_probabilities(metric))
        for predictions in (model.staged_predict_proba(X) if uses_probabilities else model.staged_predict(X)):
            if metric is not None:
                if uses_probabilities and predictions.shape[1] == 2:
                    predictions = predictions[:, 1]
                yield score(metric, y, predictions)
            elif classification:
                yield log_loss(y, predictions, labels=model.classes_)
            else:
                match model.loss:
                    case 'absolute_error':
                        yield mean_absolute_error(y, predictions)
                    case 'poisson':
                        yield mean_poisson_deviance(y, predictions)
                    case 'gamma':
                        yield mean_gamma_deviance(y, predictions)
                    case 'quantile':
                        yield mean_pinball_loss(y, predictions, alpha=model.quantile)
                    case _:
                        yield mean_squared_error(y, predictions)

    def _search_internal_holdout(self, train_X, train_y, params: dict) -> tuple[list[float], int]:
        model = self._get_model_class()(**{
            **self._model_params(params),
            'max_iter': self.get_max_rounds(params),
            'early_stopping': True,
            'n_iter_no_change': self.early_stopping_rounds,
        })
        model.fit(train_X, train_y)
        # the first score is the one of the model before any round
        history = [float(-score) for score in model.validation_score_[1:]]
        return history, int(np.argmin(history)) + 1

    def _store_importance_data(self, X: Any, y: Any) -> None:
        self.importances = None
        self._importance_data = (X, y)

    def predict(self, X: Any) -> np.ndarray:
        return self.model.predict(X)

    def get_best_iteration(self) -> int:
        if self._fitted_iterations is not None:
            return self._fitted_iterations
        return int(self.model.n_iter_)

    def get_loss(self) -> dict[str, dict[str, list[float]]]:
        if self.model is None:
            raise ValueError("No model has been fitted")
        if self._loss_history is None:
            raise ValueError("No validation history: the model was fitted without early stopping")

        return self._loss_history

    def get_feature_importance(self, features) -> DataFrame:
        if self.model is None:
            raise ValueError("No model has been fitted")

        if self.importances is None:
            if self._importance_data is None:
                raise ValueError("No data to compute importances from: fit the model again")
            X, y = self._importance_data
            self.importances = permutation_importance(self.model, X, y,
                                                      n_repeats=self.permutation_importance_repeats, random_state=0)

        # a negative permutation importance means "no contribution", which has no meaningful percentage
        return self._importance_frame(np.clip(self.importances.importances_mean, 0, None), features)
