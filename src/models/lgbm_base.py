from abc import abstractmethod
from typing import Any

import numpy as np
from pandas import DataFrame
from hyperopt import hp
from lightgbm import early_stopping

from src.enums.accuracy_metric import AccuracyMetric
from src.models.eval_metric import add_eval_metric, custom_eval_name, is_multiclass, split_eval_metric, \
    with_default_seed
from src.models.model_wrapper import ModelWrapper
from src.utils.metrics import CustomMetric


class LGBMBaseWrapper(ModelWrapper):

    _default_learning_rate = 0.1
    _seed_name = 'random_state'
    _seed_aliases = ('seed',)

    def __init__(self, early_stopping_rounds: int = 100, max_rounds: int | None = None):
        super().__init__(early_stopping_rounds=early_stopping_rounds, max_rounds=max_rounds)

    @abstractmethod
    def _get_model_class(self):
        """Returns the LightGBM model class (LGBMRegressor or LGBMClassifier)."""

    def get_base_model(self, iterations: int, params: dict | None = None) -> Any:
        params = {**self._seeded(params), 'n_estimators': iterations}
        return self._get_model_class()(
            **{'verbose': -1, **params}
        )

    def with_eval_metric(self, params: dict | None, metric: AccuracyMetric) -> dict:
        """
        Early stopping watches the metric, unless params already set one. Multiclass AUC is watched as AUC-mu, the
        only multiclass AUC of LightGBM. R2 is watched as RMSE, which stops on the same round. QWK, F1 and RMSLE have no
        LightGBM equivalent: the default metric of the training loss is kept.
        """
        return add_eval_metric(params, metric)

    @staticmethod
    def _eval_metric_name(metric: AccuracyMetric, y: Any) -> str | None:
        if isinstance(metric, CustomMetric):
            return custom_eval_name(metric, 'lightgbm')
        multiclass = is_multiclass(y)
        return {
            AccuracyMetric.MAE: 'l1',
            AccuracyMetric.MSE: 'l2',
            AccuracyMetric.RMSE: 'rmse',
            AccuracyMetric.AUC: 'auc_mu' if multiclass else 'auc',
            AccuracyMetric.Accuracy: 'multi_error' if multiclass else 'binary_error',
            AccuracyMetric.LogLoss: 'multi_logloss' if multiclass else 'binary_logloss',
            AccuracyMetric.MAPE: 'mape',
            AccuracyMetric.R2: 'rmse',
        }.get(metric)

    @staticmethod
    def _seeded(params: dict | None) -> dict:
        params, _ = split_eval_metric(params)
        return with_default_seed(params, ('seed',))

    def get_grid_space(self) -> list[dict]:
        return [
            {
                'recalibrate_iterations': False,
                'max_depth': list(range(3, 10)),
            },
            {
                'recalibrate_iterations': True,
                'subsample': [i / 100.0 for i in range(60, 100, 5)],
                'colsample_bytree': [i / 100.0 for i in range(60, 100, 5)]
            },
            {
                'recalibrate_iterations': False,
                'reg_alpha': [0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10],
                'reg_lambda': [0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1]
            }
        ]

    def get_bayesian_space(self) -> dict:
        return {
            "num_leaves": hp.quniform("num_leaves", 8, 64, 1),
            "max_depth": hp.quniform("max_depth", 3, 12, 1),
            "min_child_samples": hp.quniform("min_child_samples", 5, 100, 1),
            "min_child_weight": hp.loguniform("min_child_weight", np.log(1e-3), np.log(10.0)),
            "subsample": hp.uniform("subsample", 0.5, 1.0),
            "colsample_bytree": hp.uniform("colsample_bytree", 0.5, 1.0),
            "reg_alpha": hp.loguniform("reg_alpha", np.log(1e-3), np.log(10.0)),
            "reg_lambda": hp.loguniform("reg_lambda", np.log(1e-3), np.log(10.0)),
            "max_bin": hp.quniform("max_bin", 63, 511, 1),
        }

    def fit(self, X, y, iterations, params=None):
        params = {**self._seeded(params), 'n_estimators': iterations}

        self.model = self._get_model_class()(
            **{'verbose': -1, **params}
        )

        self.model.fit(X, y)
        self._fitted_iterations = int(iterations)

    def train_until_optimal(self, train_X, validation_X, train_y, validation_y, params=None):
        self._fitted_iterations = None
        params, metric = split_eval_metric(params)
        params = {**with_default_seed(params, ('seed',)), 'n_estimators': self.get_max_rounds(params)}
        if metric is not None and not any(key in params for key in ('metric', 'metrics', 'metric_types')):
            name = self._eval_metric_name(metric, train_y)
            if name is not None:
                params['metric'] = name
        self.model = self._get_model_class()(
            **{'verbose': -1, **params}
        )
        self.model.fit(train_X, train_y, eval_set=[(validation_X, validation_y)], callbacks=[
            early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False),
        ])

    def predict(self, X: Any) -> np.ndarray:
        return self.model.predict(X)

    def get_best_iteration(self) -> int:
        if self._fitted_iterations is not None:
            return self._fitted_iterations
        return self.model.best_iteration_ or self.model.n_estimators_

    def get_loss(self) -> dict[str, dict[str, list[float]]]:
        if self.model is None:
            raise ValueError("No model has been fitted")

        return self.model.evals_result_

    def get_feature_importance(self, features) -> DataFrame:
        if self.model is None:
            raise ValueError("No model has been fitted")

        return self._importance_frame(self.model.feature_importances_, features)
