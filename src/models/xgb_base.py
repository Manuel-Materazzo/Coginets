from abc import abstractmethod
from typing import Any

import numpy as np
from pandas import DataFrame
from hyperopt import hp

from src.enums.accuracy_metric import AccuracyMetric
from src.models.eval_metric import add_eval_metric, custom_eval_name, is_multiclass, split_eval_metric, \
    with_default_seed
from src.models.model_wrapper import ModelWrapper
from src.utils.metrics import CustomMetric


class XGBBaseWrapper(ModelWrapper):

    _default_learning_rate = 0.3
    _seed_name = 'random_state'
    _seed_aliases = ('seed',)

    def __init__(self, early_stopping_rounds: int = 100, max_rounds: int | None = None):
        super().__init__(early_stopping_rounds=early_stopping_rounds, max_rounds=max_rounds)

    @abstractmethod
    def _get_model_class(self):
        """Returns the XGBoost model class (XGBRegressor or XGBClassifier)."""

    def get_base_model(self, iterations: int, params: dict | None = None) -> Any:
        params = {**self._seeded(params), 'n_estimators': iterations}
        return self._get_model_class()(
            **params
        )

    def with_eval_metric(self, params: dict | None, metric: AccuracyMetric) -> dict:
        """
        Early stopping watches the metric, unless params already set eval_metric. MSE and R2 are watched as RMSE, which
        stops on the same round. QWK and F1 have no XGBoost equivalent: the default metric of the training loss is kept.
        """
        return add_eval_metric(params, metric)

    @staticmethod
    def _eval_metric_name(metric: AccuracyMetric, y: Any) -> str | None:
        if isinstance(metric, CustomMetric):
            return custom_eval_name(metric, 'xgboost')
        return {
            AccuracyMetric.MAE: 'mae',
            AccuracyMetric.MSE: 'rmse',
            AccuracyMetric.RMSE: 'rmse',
            AccuracyMetric.AUC: 'auc',
            AccuracyMetric.Accuracy: 'merror' if is_multiclass(y) else 'error',
            AccuracyMetric.LogLoss: 'mlogloss' if is_multiclass(y) else 'logloss',
            AccuracyMetric.RMSLE: 'rmsle',
            AccuracyMetric.MAPE: 'mape',
            AccuracyMetric.R2: 'rmse',
        }.get(metric)

    @staticmethod
    def _seeded(params: dict | None) -> dict:
        """
        The params without the trainer's metric, seeded, and taking pandas category columns natively.
        """
        params, _ = split_eval_metric(params)
        return {'enable_categorical': True, **with_default_seed(params, ('seed',))}

    def get_grid_space(self) -> list[dict]:
        return [
            {
                'recalibrate_iterations': False,
                'max_depth': list(range(3, 10)),
                'min_child_weight': list(range(1, 6))
            },
            {
                'recalibrate_iterations': False,
                'gamma': [i / 10.0 for i in range(0, 5)]
            },
            {
                'recalibrate_iterations': True,
                'subsample': [i / 100.0 for i in range(60, 100, 5)],
                'colsample_bytree': [i / 100.0 for i in range(60, 100, 5)]
            },
            {
                'recalibrate_iterations': False,
                'reg_alpha': [0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100]
            },
            {
                'recalibrate_iterations': False,
                'reg_lambda': [0, 0.01, 0.1, 1, 5, 10]
            }
        ]

    def get_bayesian_space(self) -> dict:
        return {
            'max_depth': hp.quniform("max_depth", 3, 10, 1),
            'min_child_weight': hp.quniform('min_child_weight', 1, 20, 1),
            'gamma': hp.uniform('gamma', 0, 0.5),
            'colsample_bytree': hp.uniform('colsample_bytree', 0.5, 1),
            'subsample': hp.uniform('subsample', 0.5, 1),
            'reg_alpha': hp.uniform('reg_alpha', 0, 10),
            'reg_lambda': hp.loguniform('reg_lambda', np.log(1e-3), np.log(10.0)),
        }

    def fit(self, X, y, iterations, params=None):
        params = {**self._seeded(params), 'n_estimators': iterations}

        self.model = self._get_model_class()(
            **params
        )

        self.model.fit(X, y)
        self._fitted_iterations = int(iterations)

    def train_until_optimal(self, train_X, validation_X, train_y, validation_y, params=None):
        self._fitted_iterations = None
        params, metric = split_eval_metric(params)
        params = {'enable_categorical': True, **with_default_seed(params, ('seed',)),
                  'n_estimators': self.get_max_rounds(params), 'early_stopping_rounds': self.early_stopping_rounds}
        if metric is not None and not any(key in params for key in ('eval_metric',)):
            name = self._eval_metric_name(metric, train_y)
            if name is not None:
                params['eval_metric'] = name
        self.model = self._get_model_class()(
            **params
        )
        self.model.fit(train_X, train_y, eval_set=[(validation_X, validation_y)], verbose=False)

    def predict(self, X: Any) -> np.ndarray:
        return self.model.predict(X)

    def get_best_iteration(self) -> int:
        if self._fitted_iterations is not None:
            return self._fitted_iterations
        try:
            return self.model.best_iteration + 1
        except AttributeError:
            return self.model.n_estimators

    def get_loss(self) -> dict[str, dict[str, list[float]]]:
        if self.model is None:
            raise ValueError("No model has been fitted")

        return self.model.evals_result()

    def get_feature_importance(self, features) -> DataFrame:
        if self.model is None:
            raise ValueError("No model has been fitted")

        return self._importance_frame(self.model.feature_importances_, features)
