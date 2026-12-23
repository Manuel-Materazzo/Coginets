from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.compose import TransformedTargetRegressor

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.model_wrapper import ModelWrapper


class _RoutedTargetRegressor(TransformedTargetRegressor):
    """
    TransformedTargetRegressor that hands the parameters it doesn't have to its regressor, so that a grid over a
    model's parameter names (such as 'model__max_depth') works the same with and without a target transform.
    """

    def set_params(self, **params):
        own = set(self._get_param_names())
        return super().set_params(**{key if key.split('__')[0] in own else f'regressor__{key}': value
                                     for key, value in params.items()})


class TransformedTargetWrapper(ModelWrapper):
    """
    Trains another regression wrapper on a transformed target, by default log1p, and predicts on the original scale.

    The training and validation targets are transformed before they reach the inner model, and predictions are
    inverse transformed. Therefore:
    - the trainer's metric, ensembles and the saved model all work on the original scale;
    - the inner model's loss, early stopping, loss history, eval metric and feature importance work on the
      transformed scale. With log1p, an inner RMSE is the RMSLE of the original target; early stopping on it does
      not necessarily pick the best round count for a metric measured on the original scale.

    The functions are pickled with the model: use numpy ufuncs or functions of an importable module, not lambdas.
    """

    def __init__(self, inner: ModelWrapper, func: Callable | None = None, inverse_func: Callable | None = None):
        """
        :param inner: the regression wrapper to train.
        :param func: element-wise transform of the target, np.log1p by default.
        :param inverse_func: its inverse, np.expm1 by default. Give both functions or neither.
        :raises ValueError: if inner is not a regression wrapper, or only one of the functions is given.
        """
        if inner.get_objective() != Objective.REGRESSION:
            raise ValueError(f"A target transform needs a regression model, but {type(inner).__name__} is a "
                             f"{inner.get_objective().value} model")
        if (func is None) != (inverse_func is None):
            raise ValueError("Give both func and inverse_func, or neither")

        self.inner = inner
        self.func = func or np.log1p
        self.inverse_func = inverse_func or np.expm1

        # the base class initializes attributes that are delegated here: keep the ones of the inner wrapper
        model = inner.model
        super().__init__(early_stopping_rounds=inner.early_stopping_rounds)
        inner.model = model

    @property
    def model(self) -> Any:
        return self.inner.model

    @model.setter
    def model(self, value: Any) -> None:
        self.inner.model = value

    @property
    def early_stopping_rounds(self) -> int:
        return self.inner.early_stopping_rounds

    @early_stopping_rounds.setter
    def early_stopping_rounds(self, value: int) -> None:
        self.inner.early_stopping_rounds = value

    def _transform_target(self, y: Any) -> Any:
        transformed = self.func(y)
        if not np.isfinite(np.asarray(transformed, dtype=float)).all():
            raise ValueError("The target transform produced NaN or infinite values: check that the target is in "
                             "the domain of func (log1p needs values greater than -1)")
        return transformed

    def get_objective(self) -> Objective:
        return self.inner.get_objective()

    def get_base_model(self, iterations: int, params: dict | None = None) -> Any:
        return _RoutedTargetRegressor(regressor=self.inner.get_base_model(iterations, params), func=self.func,
                                      inverse_func=self.inverse_func, check_inverse=False)

    def get_starter_params(self) -> dict:
        return self.inner.get_starter_params()

    def get_grid_space(self) -> list[dict]:
        return self.inner.get_grid_space()

    def get_bayesian_space(self) -> dict:
        return self.inner.get_bayesian_space()

    def with_learning_rate(self, params: dict, learning_rate: float) -> dict:
        return self.inner.with_learning_rate(params, learning_rate)

    def with_seed(self, params: dict | None, seed: int) -> dict:
        return self.inner.with_seed(params, seed)

    def with_eval_metric(self, params: dict, metric: AccuracyMetric) -> dict:
        """
        Same as the inner wrapper's. The metric is then computed on the transformed scale.
        """
        return self.inner.with_eval_metric(params, metric)

    def train_until_optimal(self, train_X, validation_X, train_y, validation_y, params=None) -> None:
        if validation_y is not None:
            validation_y = self._transform_target(validation_y)
        self.inner.train_until_optimal(train_X, validation_X, self._transform_target(train_y), validation_y, params)

    def fit(self, X, y, iterations, params=None):
        self.inner.fit(X, self._transform_target(y), iterations, params)

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.inverse_func(self.inner.predict(X)))

    def predict_proba(self, X):
        raise NotImplementedError("predict_proba is not supported on regression models")

    def get_best_iteration(self) -> int:
        return self.inner.get_best_iteration()

    def get_loss(self) -> dict[str, dict[str, list[float]]]:
        return self.inner.get_loss()

    def get_feature_importance(self, features):
        return self.inner.get_feature_importance(features)
