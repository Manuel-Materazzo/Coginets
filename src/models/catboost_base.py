from abc import abstractmethod
from typing import Any

import numpy as np
from pandas import DataFrame
from hyperopt import hp

from src.models.model_wrapper import ModelWrapper


class CatBoostBaseWrapper(ModelWrapper):

    def __init__(self, early_stopping_rounds=10):
        super().__init__(early_stopping_rounds=early_stopping_rounds)

    @abstractmethod
    def _get_model_class(self):
        """Returns the CatBoost model class (CatBoostRegressor or CatBoostClassifier)."""

    def get_base_model(self, iterations: int, params: dict | None = None) -> Any:
        params = dict(params or {})
        params.update({
            'random_state': 0,
            'iterations': iterations,
        })
        return self._get_model_class()(
            **params,
            silent=True
        )

    def get_grid_space(self) -> list[dict]:
        return [
            {
                'recalibrate_iterations': False,
                'depth': [4, 6, 8, 10],
                'l2_leaf_reg': [1, 3, 5, 7, 9]
            },
            {
                'recalibrate_iterations': True,
                'bagging_temperature': [0.1, 0.5, 1, 2],
            },
            {
                'recalibrate_iterations': False,
                'random_strength': [0, 0.5, 1, 2, 5]
            }
        ]

    def get_bayesian_space(self) -> dict:
        return {
            'depth': hp.quniform('depth', 4, 10, 1),
            'l2_leaf_reg': hp.uniform('l2_leaf_reg', 0, 10),
            'bagging_temperature': hp.uniform('bagging_temperature', 0.1, 2.0),
            'colsample_bylevel': hp.uniform('colsample_bylevel', 0.5, 1.0),
            'random_strength': hp.uniform('random_strength', 0, 10),
            'min_data_in_leaf': hp.quniform('min_data_in_leaf', 1, 100, 1),
            'max_bin': hp.quniform('max_bin', 100, 500, 1)
        }

    def fit(self, X, y, iterations, params=None):
        params = params or {}
        params = params.copy()
        params.update({
            'random_state': 0,
            'iterations': iterations,
        })

        self.model = self._get_model_class()(
            **params,
            silent=True
        )

        self.model.fit(X, y, silent=True)
        self._fitted_iterations = int(iterations)

    def train_until_optimal(self, train_X, validation_X, train_y, validation_y, params=None):
        self._fitted_iterations = None
        params = params or {}
        params = params.copy()
        params.update({
            'random_state': 0,
            'iterations': 2000,
            'early_stopping_rounds': self.early_stopping_rounds,
        })
        self.model = self._get_model_class()(
            **params,
            silent=True
        )
        self.model.fit(train_X, train_y, eval_set=[(validation_X, validation_y)], silent=True)

    def predict(self, X: Any) -> np.ndarray:
        return self.model.predict(X)

    def get_best_iteration(self) -> int:
        if self._fitted_iterations is not None:
            return self._fitted_iterations
        best_index = self.model.get_best_iteration()
        return self.model.tree_count_ if best_index is None else best_index + 1

    def get_loss(self) -> dict[str, dict[str, list[float]]]:
        if self.model is None:
            raise ValueError("No model has been fitted")

        return self.model.evals_result_

    def get_feature_importance(self, features) -> DataFrame:
        if self.model is None:
            raise ValueError("No model has been fitted")

        return self._importance_frame(self.model.feature_importances_, features)
