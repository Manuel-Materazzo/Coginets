from abc import abstractmethod
from typing import Any

import numpy as np
import torch
from pandas import CategoricalDtype, DataFrame
from hyperopt import hp

from src.enums.accuracy_metric import AccuracyMetric
from src.models.eval_metric import EVAL_METRIC_KEY, add_eval_metric, split_eval_metric
from src.models.model_wrapper import ModelWrapper
from src.models.overrides.to_numpy import to_numpy


class TabNetBaseWrapper(ModelWrapper):
    _seed_name = 'seed'
    _seed_aliases = ()

    def __init__(self, early_stopping_rounds: int = 20, max_rounds: int | None = None):
        super().__init__(early_stopping_rounds=early_stopping_rounds, max_rounds=max_rounds)

    @abstractmethod
    def _get_model_class(self):
        """Returns the TabNet model class (TabNetRegressor or TabNetClassifier)."""

    @abstractmethod
    def _get_override_class(self):
        """Returns the pandas-compatible TabNet class, used inside sklearn pipelines."""

    @abstractmethod
    def _prepare_target(self, y: Any) -> np.ndarray:
        """Converts the target to the numpy shape expected by TabNet."""

    @abstractmethod
    def _get_eval_metric(self, y: Any, metric: AccuracyMetric | None = None) -> list[str]:
        """Returns the metric used for early stopping on the given training target."""

    def _fit_target(self, y: Any) -> None:
        """Learns from the training target whatever _prepare_target needs; by default nothing."""

    def with_eval_metric(self, params: dict | None, metric: AccuracyMetric) -> dict:
        """
        Early stopping watches the metric, unless params already set eval_metric (a list, passed on to TabNet's fit).
        Multiclass AUC is watched as log loss. QWK has no TabNet equivalent: the default metric is kept.
        """
        return add_eval_metric(params, metric)

    def with_learning_rate(self, params: dict, learning_rate: float) -> dict:
        """
        TabNet takes the learning rate as optimizer_params['lr'].
        """
        params = dict(params or {})
        params.pop('learning_rate', None)
        params['optimizer_params'] = {**params.get('optimizer_params', {}), 'lr': learning_rate}
        return params

    @staticmethod
    def _model_params(params: dict | None) -> dict:
        params, _ = split_eval_metric(params)
        # eval_metric is an argument of TabNet's fit(), not of its constructor
        params.pop('eval_metric', None)
        params = {'seed': 0, **params}
        # n_d and n_a are tuned together
        if 'n_d_n_a' in params:
            params['n_d'] = params['n_a'] = params.pop('n_d_n_a')
        return params

    def get_base_model(self, iterations: int, params: dict | None = None) -> Any:
        return self._get_override_class()(**{**self._model_params(params), 'max_epochs': iterations})

    def get_starter_params(self) -> dict:
        return {
            'n_d': 8,
            'n_a': 8,
            'n_steps': 3,
            'n_shared': 2,
            'optimizer_params': {'lr': 2e-2},
            'mask_type': 'entmax',
            'optimizer_fn': torch.optim.Adam,
            'lambda_sparse': 1e-3,
            'verbose': 0,
        }

    def get_grid_space(self) -> list[dict]:
        return [
            {
                'recalibrate_iterations': False,
                # According to the paper n_d=n_a is usually a good choice, let's group them up
                'n_d_n_a': [8, 12, 16],
                'n_steps': [3, 4, 5],
                'n_shared': [2, 3, 4, 5],
            },
            {
                'recalibrate_iterations': True,
                'mask_type': ['entmax', 'sparsemax'],
                'lambda_sparse': np.logspace(-3, -1, num=5)
            }
        ]

    def get_bayesian_space(self) -> dict:
        return {
            # According to the paper n_d=n_a is usually a good choice, let's group them up
            'n_d_n_a': hp.quniform('n_d_n_a', 8, 16, 4),
            'n_steps': hp.quniform('n_steps', 3, 5, 1),
            'n_shared': hp.quniform('n_shared', 2, 5, 1),
            'mask_type': hp.choice('mask_type', ['entmax', 'sparsemax']),
            'lambda_sparse': hp.loguniform('lambda_sparse', np.log(1e-3), np.log(3e-3)),
        }

    def fit(self, X, y, iterations, params=None):
        self.model = self._get_model_class()(**self._model_params(params))
        self._fit_target(y)
        self._train(X, y, max_epochs=iterations)
        self._fitted_iterations = int(iterations)

    def train_until_optimal(self, train_X, validation_X, train_y, validation_y, params=None):
        self._fitted_iterations = None
        self.model = self._get_model_class()(**self._model_params(params))
        self._fit_target(train_y)
        eval_metric = (params or {}).get('eval_metric') or self._get_eval_metric(train_y, (params or {}).get(EVAL_METRIC_KEY))
        self._train(train_X, train_y,
                    max_epochs=self.max_rounds or 2000,
                    eval_set=[(self._features(validation_X), self._prepare_target(validation_y))],
                    eval_name=['valid'],
                    eval_metric=[eval_metric] if isinstance(eval_metric, str) else eval_metric)

    @staticmethod
    def _features(X: Any) -> np.ndarray:
        """
        The features as a numeric array.
        :raises ValueError: for category columns, which TabNet can't take: encode them as numbers in the pipeline.
        """
        if isinstance(X, DataFrame):
            categories = [str(column) for column in X.columns if isinstance(X[column].dtype, CategoricalDtype)]
            if categories:
                raise ValueError(f"TabNet can't take category columns, encode them as numbers in the pipeline: "
                                 f"{', '.join(categories)}")
        return to_numpy(X)

    def _train(self, X: Any, y: Any, **fit_args: Any) -> None:
        batch_size = 1024
        self.model.fit(
            X_train=self._features(X),
            y_train=self._prepare_target(y),
            patience=self.early_stopping_rounds,
            batch_size=batch_size,
            virtual_batch_size=128,
            # batch normalization can't train on a last batch of a single row
            drop_last=len(X) % batch_size == 1,
            **fit_args
        )

    def predict(self, X: Any) -> np.ndarray:
        return self.model.predict(self._features(X))

    def get_best_iteration(self) -> int:
        if self._fitted_iterations is not None:
            return self._fitted_iterations
        # without early stopping (early_stopping_rounds=0) there is no best epoch: the last weights are kept
        if not hasattr(self.model, 'best_epoch'):
            return len(self.model.history.history['loss'])
        return self.model.best_epoch + 1

    def get_loss(self) -> dict[str, dict[str, list[float]]]:
        if self.model is None:
            raise ValueError("No model has been fitted")

        history = self.model.history.history
        key = next((key for key in history if key.startswith('valid_')), None)
        if key is None:
            raise ValueError("No validation history: the model was fitted without an evaluation set")

        return {'0': {key.removeprefix('valid_'): history[key]}}

    def get_feature_importance(self, features) -> DataFrame:
        if self.model is None:
            raise ValueError("No model has been fitted")

        return self._importance_frame(self.model.feature_importances_, features)
