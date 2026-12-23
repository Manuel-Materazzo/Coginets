from abc import abstractmethod
from typing import Any

import numpy as np
from pandas import DataFrame
from hyperopt import hp
from sklearn.inspection import permutation_importance

from src.models.model_wrapper import ModelWrapper


class HGBBaseWrapper(ModelWrapper):

    def __init__(self, early_stopping_rounds=10, permutation_importance_repeats=10):
        super().__init__(early_stopping_rounds=early_stopping_rounds)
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

    def get_base_model(self, iterations: int, params: dict | None = None) -> Any:
        params = dict(params or {})
        params.update({
            'random_state': 0,
            'max_iter': iterations,
            'early_stopping': False,
        })
        return self._get_model_class()(
            **params
        )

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
        self._fitted_iterations = int(iterations)
        self._store_importance_data(X, y)

    def train_until_optimal(self, train_X, validation_X, train_y, validation_y, params=None):
        self._fitted_iterations = None
        params = dict(params or {})
        params.update({
            'random_state': 0,
            'max_iter': 2000,
            'early_stopping': True,
            'n_iter_no_change': self.early_stopping_rounds
        })
        self.model = self._get_model_class()(
            **params
        )
        # HGB extracts its own validation set for early stopping.
        # Avoid merging in validation_X and validation_y, as it will cause Train data leakage when cross validating.
        self.model.fit(train_X, train_y)
        if validation_X is not None and validation_y is not None:
            self._store_importance_data(validation_X, validation_y)
        else:
            self._store_importance_data(train_X, train_y)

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
        if len(self.model.validation_score_) == 0:
            raise ValueError("No validation history: the model was fitted without early stopping")

        # validation_score_ contains negative loss values; abs() converts to positive.
        # Scores are normalized to keep the loss plot scale consistent with other model wrappers.
        return {
            'validation_0': {
                'loss': [abs(score) for score in self.model.validation_score_]
            }
        }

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
